"""S1 com deep learning: rede auto-supervisionada treinada na propria nuvem.

Ideia (ponto cego): para cada ponto, a rede ve SO os vizinhos (o proprio ponto
fica de fora) e preve a altura dele sobre o plano local. Como o ruido do ponto
e independente do ruido dos vizinhos, o melhor que a rede consegue prever e a
altura da superficie, e nao o ruido. Nao ha dados externos nem pesos baixados:
a rede aprende com a propria varredura, entao nao ha diferenca de dominio.

Saidas da rede, para cada ponto:
  - posicao corrigida: o ponto e levado a altura prevista (como no MLS);
  - residuo entre a altura medida e a prevista, em relacao ao raio da
    vizinhanca: ponto mais longe da superficie prevista que LIMIAR_RESIDUO
    vezes esse raio = outlier.
Cada fonte (0 = laser, 1 = casco) tem a sua rede, como no S1 classico.
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from etapa_00 import carregar_execucao
from etapa_00 import salvar_ply

K = 32               # vizinhos vistos pela rede
EPOCAS = 60
AMOSTRAS = 16_384    # pontos sorteados por epoca
LOTE = 1024
TAXA = 1e-3          # taxa de aprendizado (Adam)
LIMIAR_RESIDUO = 0.5 # residuo / raio da vizinhanca acima disso = outlier
SEMENTE = 0
BLOCO = 20_000


class Rede(nn.Module):
    """Vizinhos (K x 3) -> descritor do entorno; descritor + (u, v) do ponto -> altura."""

    def __init__(self):
        super().__init__()
        self.vizinhos = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU())
        self.cabeca = nn.Sequential(nn.Linear(130, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                    nn.Linear(64, 1))

    def forward(self, viz, uv):
        g = self.vizinhos(viz).max(dim=1).values   # max: nao depende da ordem dos vizinhos
        return self.cabeca(torch.cat([g, uv], dim=1))[:, 0]


def quadro_local(xyz, arvore, idx):
    """Coordenadas locais normalizadas: vizinhos (sem o ponto) e o proprio ponto.

    Origem = centro dos vizinhos; eixos = PCA (e1, e2 no plano, n normal);
    escala s = raio medio dos vizinhos. Devolve tambem n e s para voltar a mm.
    """
    _, vi = arvore.query(xyz[idx], k=K + 1)
    viz = xyz[vi[:, 1:]]                      # [:, 0] e o proprio ponto: fica de fora
    q = viz.mean(axis=1)
    c = viz - q[:, None]
    _, vec = np.linalg.eigh(np.einsum('bki,bkj->bij', c, c))
    R = vec[:, :, ::-1]                       # colunas: e1, e2, n
    s = np.sqrt((c ** 2).sum(2).mean(1)) + 1e-9
    local = np.einsum('bki,bij->bkj', c, R) / s[:, None, None]
    ponto = np.einsum('bi,bij->bj', xyz[idx] - q, R) / s[:, None]
    return local.astype(np.float32), ponto.astype(np.float32), R[:, :, 2], s


def aumentar(viz, ponto, gerador):
    # Giro aleatorio no plano e troca do sentido da normal: o plano local nao
    # tem orientacao preferida, entao a rede nao pode depender dela.
    th = torch.rand(len(viz), generator=gerador) * 2 * np.pi
    cs, sn = torch.cos(th), torch.sin(th)
    sinal = torch.where(torch.rand(len(viz), generator=gerador) < 0.5, -1.0, 1.0)

    def gira(x):
        u, v, t = x[..., 0], x[..., 1], x[..., 2]
        c, s_, g = (a.view(-1, *[1] * (x.dim() - 2)) for a in (cs, sn, sinal))
        return torch.stack([c * u - s_ * v, s_ * u + c * v, g * t], dim=-1)
    return gira(viz), gira(ponto)


def treinar(xyz, dispositivo, rng, gerador):
    arvore = cKDTree(xyz)
    rede = Rede().to(dispositivo)
    otim = torch.optim.Adam(rede.parameters(), lr=TAXA)
    perdas = []
    for epoca in range(EPOCAS):
        idx = rng.choice(len(xyz), size=min(AMOSTRAS, len(xyz)), replace=False)
        local, ponto, _, _ = quadro_local(xyz, arvore, idx)
        viz, pt = aumentar(torch.from_numpy(local), torch.from_numpy(ponto), gerador)
        soma = 0.0
        for i in range(0, len(idx), LOTE):
            v, p = viz[i:i+LOTE].to(dispositivo), pt[i:i+LOTE].to(dispositivo)
            # Huber: o erro de outliers pesa menos que no erro quadratico
            perda = nn.functional.smooth_l1_loss(rede(v, p[:, :2]), p[:, 2], beta=0.5)
            otim.zero_grad()
            perda.backward()
            otim.step()
            soma += perda.item() * len(v)
        perdas.append(soma / len(idx))
        if (epoca + 1) % 10 == 0:
            print(f'  epoca {epoca + 1}/{EPOCAS} | perda {perdas[-1]:.4f}', flush=True)
    return rede, perdas


@torch.no_grad()
def aplicar(rede, xyz, dispositivo):
    arvore = cKDTree(xyz)
    novo = np.empty_like(xyz)
    residuo = np.empty(len(xyz))
    relativo = np.empty(len(xyz))
    for i in range(0, len(xyz), BLOCO):
        idx = np.arange(i, min(i + BLOCO, len(xyz)))
        local, ponto, n, s = quadro_local(xyz, arvore, idx)
        t = rede(torch.from_numpy(local).to(dispositivo),
                 torch.from_numpy(ponto[:, :2]).to(dispositivo)).cpu().numpy()
        dt = (t - ponto[:, 2]) * s              # correcao ao longo da normal, em mm
        novo[idx] = xyz[idx] + dt[:, None] * n
        residuo[idx] = np.abs(dt)
        relativo[idx] = np.abs(dt) / s
    return novo, residuo, relativo


def main():
    inicio = time.perf_counter()
    _, cfg = carregar_execucao()
    pasta = Path(cfg['resultado'])
    candidatas = sorted(pasta.glob('Nuvem_0_*/nuvem_0_dados.npz'))
    if not candidatas:
        raise FileNotFoundError('Execute a etapa_03 da nuvem bruta antes do S1.')
    arquivo = candidatas[-1]
    with np.load(arquivo) as d:
        xyz, rgb, fonte = d['xyz'], d['rgb'], d['fonte']
    dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Entrada:', arquivo.parent.name, '|', len(xyz), 'pontos | dispositivo:', dispositivo)

    rng = np.random.default_rng(SEMENTE)
    torch.manual_seed(SEMENTE)
    gerador = torch.Generator().manual_seed(SEMENTE)
    destino = arquivo.parent / ('S1_Deep_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    destino.mkdir(exist_ok=False)

    final = xyz.copy()
    residuo = np.zeros(len(xyz))
    relativo = np.zeros(len(xyz))
    resumo = {}
    for f, nome in ((0, 'laser'), (1, 'casco')):
        sel = np.flatnonzero(fonte == f)
        if len(sel) <= K:
            continue
        print(f'Fonte {nome}: {len(sel)} pontos')
        rede, perdas = treinar(xyz[sel], dispositivo, rng, gerador)
        rede.eval()
        final[sel], residuo[sel], relativo[sel] = aplicar(rede, xyz[sel], dispositivo)
        torch.save(rede.state_dict(), destino / f'rede_{nome}.pt')
        resumo[nome] = dict(pontos=len(sel), perda_inicial=perdas[0], perda_final=perdas[-1],
                            perdas=perdas, residuo_mediano_mm=float(np.median(residuo[sel])),
                            outliers=int((relativo[sel] > LIMIAR_RESIDUO).sum()))
    removido = relativo > LIMIAR_RESIDUO
    desloc = np.linalg.norm(final - xyz, axis=1)
    desloc[removido] = 0
    for f, nome in ((0, 'laser'), (1, 'casco')):
        sel = (fonte == f) & ~removido
        if nome in resumo:
            resumo[nome].update(mantidos=int(sel.sum()),
                                deslocamento_medio_mm=float(desloc[sel].mean()),
                                deslocamento_p95_mm=float(np.percentile(desloc[sel], 95)))

    mantido = ~removido
    salvar_ply(destino / 'nuvem_s1.ply', final[mantido], rgb[mantido])
    # Diagnostico: cinza/azul mantidos, vermelho = outlier pela rede
    cor = np.where(fonte[:, None] == 0, [0.6, 0.6, 0.6], [0.2, 0.4, 1.0])
    cor[removido] = [1.0, 0.0, 0.0]
    salvar_ply(destino / 's1_diagnostico.ply', xyz, cor)
    np.savez_compressed(destino / 's1_dados.npz', xyz_original=xyz, xyz_s1=final, rgb=rgb,
                        fonte=fonte, residuo_mm=residuo, residuo_relativo=relativo, removido=removido,
                        deslocamento_mm=desloc)
    relatorio = dict(metodo='S1 deep learning: rede auto-supervisionada de ponto cego',
                     objeto=cfg['nome'], entrada=str(arquivo),
                     entrada_sha256=hashlib.sha256(arquivo.read_bytes()).hexdigest(),
                     parametros=dict(k=K, epocas=EPOCAS, amostras=AMOSTRAS, lote=LOTE, taxa=TAXA,
                                     limiar_residuo=LIMIAR_RESIDUO, semente=SEMENTE,
                                     dispositivo=dispositivo,
                                     torch=torch.__version__),
                     fontes=resumo, total_entrada=len(xyz), total_removido=int(removido.sum()),
                     total_saida=int(mantido.sum()), tempo_execucao_s=time.perf_counter() - inicio)
    texto = json.dumps(relatorio, indent=4, ensure_ascii=False)
    (destino / 'relatorio_s1.json').write_text(texto, encoding='utf-8')
    print(json.dumps({k: v for k, v in relatorio.items() if k != 'fontes'}, indent=4,
                     ensure_ascii=False), '\nResultados:', destino)

    try:
        import open3d as o3d
    except ImportError:
        print('Open3D indisponivel; arquivos salvos.')
        return
    for nome in ('s1_diagnostico.ply', 'nuvem_s1.ply'):
        n = o3d.io.read_point_cloud(str(destino / nome))
        o3d.visualization.draw_geometries([n], window_name=nome)


if __name__ == '__main__':
    main()
