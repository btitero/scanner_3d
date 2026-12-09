"""S2 deep learning: densidade e lacunas por funcao de distancia neural (SDF).

Entrada: o S1_Final mais recente da cadeia S1_Deep (etapa_01_s1_final).
1. Uma MLP f(x) e treinada so com a nuvem: f = 0 nos pontos medidos e
   |grad f| = 1 no espaco (equacao eikonal), o que faz de f uma distancia com sinal.
   A inicializacao geometrica comeca a rede numa esfera; nao ha normais nem rotulos.
2. A superficie f = 0 e amostrada por projecao de Newton a partir de uma grade.
3. Os pontos novos passam pela mesma regra do S2 classico (completar), inclusive
   o veto abaixo da mesa e fora do casco: a SDF sempre fecha o objeto e, sem esse
   veto, cria uma base e envolve o anel da mesa que nao foram medidos.
"""
import hashlib
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from etapa_00 import carregar_execucao
from etapa_02_s2_classico import (ALVO_MM, FORA_CASCO_MM, LACUNA_MM, MARGEM_MESA_MM,
                                  MAX_LACUNA_MM, carregar_s1, completar,
                                  entrada_recente, escala, regiao_valida, salvar)

# Parametros
LARGURA = 256         # neuronios por camada
CAMADAS = 4           # camadas escondidas
BETA = 100            # Softplus quase ReLU, mas com gradiente suave
ITERACOES = 2500
LOTE = 4096           # pontos da nuvem por iteracao
TAXA = 5e-4
PESO_EIKONAL = 0.1
PESO_VAZIO = 0.1      # penaliza f ~ 0 longe da nuvem (superficie sem dado)
ALFA_VAZIO = 100      # decaimento do termo de vazio (coordenadas normalizadas)
RAIO_INICIAL = 0.6    # esfera da inicializacao geometrica (coordenadas normalizadas)
GRADE_MM = 1.0        # passo da grade de busca da superficie
COPIAS = 4            # candidatos sorteados por celula perto de f = 0
PASSOS_NEWTON = 3
TOL_SUPERFICIE_MM = 0.05
SEMENTE = 0
BLOCO = 65_536


class SDF(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [3] + [LARGURA] * CAMADAS
        self.camadas = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.saida = nn.Linear(LARGURA, 1)
        self.ativacao = nn.Softplus(beta=BETA)
        # Inicializacao geometrica: com estes pesos a rede ja sai de f(x) ~ |x| - r,
        # uma distancia com sinal valida; o treino so deforma a esfera ate a nuvem.
        for c in self.camadas:
            nn.init.normal_(c.weight, 0.0, math.sqrt(2) / math.sqrt(c.out_features))
            nn.init.zeros_(c.bias)
        nn.init.normal_(self.saida.weight, math.sqrt(math.pi) / math.sqrt(LARGURA), 1e-5)
        nn.init.constant_(self.saida.bias, -RAIO_INICIAL)

    def forward(self, x):
        for c in self.camadas:
            x = self.ativacao(c(x))
        return self.saida(x).squeeze(-1)


def gradiente(rede, x, treino=True):
    x = x.requires_grad_(True)
    f = rede(x)
    g, = torch.autograd.grad(f.sum(), x, create_graph=treino)
    return f, g


def treinar(rede, pontos, sigma, gerador):
    """Perda = |f| nos pontos + PESO_EIKONAL * (|grad f| - 1)^2 no espaco
    + PESO_VAZIO * exp(-ALFA_VAZIO |f|) nos pontos uniformes da caixa.

    Os pontos do espaco misturam ruido gaussiano em torno da nuvem (detalhe
    perto da superficie) e pontos uniformes na caixa (forma global).
    """
    otimizador = torch.optim.Adam(rede.parameters(), lr=TAXA)
    agenda = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, ITERACOES)
    perdas = []
    for it in range(ITERACOES):
        idx = torch.randint(len(pontos), (LOTE,), generator=gerador)
        p = pontos[idx]
        perto = p + sigma * torch.randn(p.shape, generator=gerador)
        longe = 2.2 * torch.rand((LOTE // 4, 3), generator=gerador) - 1.1
        f_sup = rede(p)
        f_esp, g = gradiente(rede, torch.cat([perto, longe]))
        vazio = torch.exp(-ALFA_VAZIO * f_esp[LOTE:].abs()).mean()
        perda = (f_sup.abs().mean() + PESO_EIKONAL * ((g.norm(dim=1) - 1) ** 2).mean()
                 + PESO_VAZIO * vazio)
        otimizador.zero_grad()
        perda.backward()
        otimizador.step()
        agenda.step()
        perdas.append(perda.item())
        if it % 250 == 0 or it == ITERACOES - 1:
            print(f'  iteracao {it:5d} | perda {perdas[-1]:.5f}')
    return perdas


def avaliar(rede, x):
    with torch.no_grad():
        return torch.cat([rede(x[i:i+BLOCO]) for i in range(0, len(x), BLOCO)])


def projetar(rede, x):
    # Newton para a raiz de f: x <- x - f grad f / |grad f|^2
    for _ in range(PASSOS_NEWTON):
        saida = []
        for i in range(0, len(x), BLOCO):
            f, g = gradiente(rede, x[i:i+BLOCO].clone(), treino=False)
            passo = f / g.pow(2).sum(dim=1).clamp_min(1e-8)
            saida.append((x[i:i+BLOCO] - passo[:, None] * g).detach())
        x = torch.cat(saida)
    return x


def superficie(rede, centro, s, xyz, gerador):
    """Pontos sobre f = 0: grade -> celulas perto da superficie -> sorteio -> Newton."""
    passo = GRADE_MM / s
    mini, maxi = (xyz.min(0) - centro) / s - passo, (xyz.max(0) - centro) / s + passo
    eixos = [torch.arange(a, b, passo) for a, b in zip(mini, maxi)]
    grade = torch.stack(torch.meshgrid(*eixos, indexing='ij'), dim=-1).reshape(-1, 3).float()
    perto = grade[avaliar(rede, grade).abs() < passo]
    x = perto.repeat(COPIAS, 1) + passo * (torch.rand((len(perto) * COPIAS, 3),
                                                      generator=gerador) - 0.5)
    x = projetar(rede, x)
    ok = avaliar(rede, x).abs() * s < TOL_SUPERFICIE_MM
    return x[ok].numpy().astype(np.float64) * s + centro, len(grade)


def main():
    inicio = time.perf_counter()
    torch.manual_seed(SEMENTE)
    gerador = torch.Generator().manual_seed(SEMENTE)
    cal, cfg = carregar_execucao()
    pasta = Path(cfg['resultado'])
    arquivo = entrada_recente(pasta, 'S1_Deep')
    xyz, rgb, fonte, mesa = carregar_s1(arquivo)
    print('Entrada:', arquivo.parent.name, '|', len(xyz), 'pontos')

    # Normalizacao: objeto dentro do cubo [-1, 1]
    centro = (xyz.min(0) + xyz.max(0)) / 2
    s = float(np.abs(xyz - centro).max())
    pontos = torch.tensor((xyz - centro) / s, dtype=torch.float32)
    sigma = 2 * escala(xyz) / s

    # 1. Treino
    rede = SDF()
    perdas = treinar(rede, pontos, sigma, gerador)
    erro = avaliar(rede, pontos).abs().numpy() * s
    print(f'|f| nos pontos: mediana {np.median(erro):.3f} mm | p95 {np.percentile(erro, 95):.3f} mm')

    # 2. Superficie e 3. regra comum
    candidatos, n_grade = superficie(rede, centro, s, xyz, gerador)
    acima, casco = regiao_valida(candidatos, cal, pasta, mesa)
    novos, cor, tipo, dist, rejeitados = completar(xyz, rgb, candidatos, acima, casco)

    destino = arquivo.parent / ('S2_Deep_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    destino.mkdir(exist_ok=False)
    torch.save(dict(pesos=rede.state_dict(), centro=centro, escala=s), destino / 'rede_sdf.pt')
    info = dict(metodo='S2 deep learning: SDF neural (eikonal + inicializacao geometrica) + regra comum',
                objeto=cfg['nome'], entrada=str(arquivo),
                entrada_sha256=hashlib.sha256(arquivo.read_bytes()).hexdigest(),
                parametros=dict(largura=LARGURA, camadas=CAMADAS, beta=BETA,
                                iteracoes=ITERACOES, lote=LOTE, taxa=TAXA,
                                peso_eikonal=PESO_EIKONAL, peso_vazio=PESO_VAZIO,
                                alfa_vazio=ALFA_VAZIO, raio_inicial=RAIO_INICIAL,
                                grade_mm=GRADE_MM, copias=COPIAS, passos_newton=PASSOS_NEWTON,
                                tol_superficie_mm=TOL_SUPERFICIE_MM, alvo_mm=ALVO_MM,
                                lacuna_mm=LACUNA_MM, max_lacuna_mm=MAX_LACUNA_MM,
                                margem_mesa_mm=MARGEM_MESA_MM, fora_casco_mm=FORA_CASCO_MM,
                                semente=SEMENTE, dispositivo='cpu', torch=torch.__version__),
                perda_inicial=perdas[0], perda_final=perdas[-1],
                erro_sdf_mediano_mm=float(np.median(erro)),
                erro_sdf_p95_mm=float(np.percentile(erro, 95)),
                altura_mesa_mm=mesa, pontos_grade=n_grade, candidatos=len(candidatos),
                rejeitados=rejeitados)
    salvar(destino, xyz, rgb, fonte, novos, cor, tipo, dist, info, 'S2 deep', inicio)


if __name__ == '__main__':
    main()
