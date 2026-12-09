"""S3 tratamento: aplica, por decisao, a correcao sugerida pelo S3 diagnostico.

Entrada: o S3_Diagnostico mais recente de cada cadeia (etapa_03_s3_diagnostico.py).
Para cada cadeia mostra o diagnostico, a sugestao e pergunta o que aplicar:
  n - nenhum: a nuvem do S2 segue igual (padrao).
  r - rigido: aplica ao casco a transformacao do ICP casco -> laser.
  l - local: remove os pontos vermelhos (erro > LIMIAR_MM, mesma face). Entre duas
      vistas do laser sai o ponto visto de forma mais rasante pela camera (a
      triangulacao e menos precisa em incidencia rasante); entre laser e casco sai
      o casco (o laser e a medida mais precisa).
  a - ambos (rigido e depois local).
Os pontos criados no S2 acompanham o deslocamento do ponto medido mais proximo.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from etapa_00 import carregar_execucao
from etapa_00 import salvar_ply
from etapa_01_s1_final import centros_camera
from etapa_03_s3_diagnostico import CADEIAS, LIMIAR_MM, carregar, medir, visualizar

DECISAO = None  # None: pergunta no terminal; 'n', 'r', 'l' ou 'a' roda sem perguntar


def diagnostico_recente(pasta, etapa):
    # Nomes com data e hora: a ordem alfabetica e a ordem cronologica.
    candidatas = sorted(pasta.glob(
        f'Nuvem_0_*/*/S1_Final_*/{etapa}_*/S3_Diagnostico_*/relatorio_s3_diagnostico.json'))
    if not candidatas:
        raise FileNotFoundError(f'Execute o etapa_03_s3_diagnostico antes ({etapa}).')
    return candidatas[-1].parent


def decidir(nome, rel):
    d = rel['diagnostico']
    print(f"\n{nome}: {d['entre_vistas']['vermelhos']} vermelhos entre vistas, "
          f"{d['laser_x_casco']['vermelhos']} entre laser e casco; o ICP reduz o erro em "
          f"{100 * rel['teste_rigido']['ganho']:.1f}%. Sugestao: {rel['sugestao']}")
    if DECISAO is not None:
        return DECISAO
    if not sys.stdin.isatty():
        return 'n'
    resposta = input('Tratamento? [n] nenhum  [r] rigido  [l] local  [a] ambos: ').strip().lower()
    return resposta if resposta in ('n', 'r', 'l', 'a') else 'n'


def seguir(xyz, final, medido):
    # Pontos criados no S2 andam junto com o ponto medido mais proximo
    if (~medido).any():
        _, viz = cKDTree(xyz[medido]).query(xyz[~medido])
        final[~medido] = xyz[~medido] + (final[medido] - xyz[medido])[viz]
    return final


def remover_vermelhos(xyz, n, erro, par, laser, casco, foto, cal, passo):
    """Entre vistas sai o ponto visto de forma mais rasante; laser x casco sai o casco."""
    sai = np.zeros(len(xyz), bool)
    sai[casco & (erro > LIMIAR_MM)] = True
    i = np.flatnonzero(laser & (erro > LIMIAR_MM))
    if len(i):
        j = par[i]
        ij = np.r_[i, j]
        u = centros_camera(cal, passo, foto[ij]) - xyz[ij]
        incidencia = np.abs(np.sum(n[ij] * u, axis=1)) / np.linalg.norm(u, axis=1)
        pior_i = incidencia[:len(i)] < incidencia[len(i):]
        sai[i[pior_i]] = True
        sai[j[~pior_i]] = True
    return sai


def processar(diag, cal, cfg):
    inicio = time.perf_counter()
    passo = float(cfg['passo'])
    rel = json.loads((diag / 'relatorio_s3_diagnostico.json').read_text(encoding='utf-8'))
    arquivo = diag.parent / 's2_dados.npz'
    xyz, rgb, fonte, tipo, laser, casco, foto, _ = carregar(arquivo)
    medido = tipo == -1
    with np.load(diag / 's3_diagnostico_dados.npz') as d:
        T = d['transformacao_icp']
    decisao = decidir(diag.parent.name, rel)

    final, sai = xyz.copy(), np.zeros(len(xyz), bool)
    depois = rel['diagnostico']
    if decisao in ('r', 'a'):
        final[casco] = xyz[casco] @ T[:3, :3].T + T[:3, 3]
        final = seguir(xyz, final, medido)
    if decisao != 'n':
        erro, par, n, depois = medir(final, laser, casco, foto, passo)
        if decisao in ('l', 'a'):
            sai = remover_vermelhos(final, n, erro, par, laser, casco, foto, cal, passo)
            _, _, _, depois = medir(final, laser & ~sai, casco & ~sai, foto, passo)

    destino = diag / ('S3_Tratamento_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    destino.mkdir(exist_ok=False)
    fica = ~sai
    salvar_ply(destino / 'nuvem_s3.ply', final[fica], rgb[fica])
    # Diagnostico do tratamento: cinza fica, vermelho removido, laranja movido
    desloc = np.linalg.norm(final - xyz, axis=1)
    cor = np.tile([0.6, 0.6, 0.6], (len(xyz), 1))
    cor[desloc > 1e-6] = [1.0, 0.6, 0.0]
    cor[sai] = [1.0, 0.0, 0.0]
    salvar_ply(destino / 's3_tratamento_diagnostico.ply', final, cor)
    np.savez_compressed(destino / 's3_dados.npz', xyz_s2=xyz, xyz=final, rgb=rgb, fonte=fonte,
                        tipo=tipo, removido=sai, deslocamento_mm=desloc)
    relatorio = dict(metodo='S3 tratamento: rigido (ICP casco -> laser) e/ou local (pontos vermelhos)',
                     objeto=cfg['nome'], entrada=str(diag), decisao=decisao,
                     sugestao=rel['sugestao'], removidos=int(sai.sum()),
                     movidos=int((desloc > 1e-6).sum()),
                     deslocamento_medio_mm=float(desloc.mean()),
                     antes=rel['diagnostico'], depois=depois, total_saida=int(fica.sum()),
                     tempo_execucao_s=time.perf_counter() - inicio)
    texto = json.dumps(relatorio, indent=4, ensure_ascii=False)
    (destino / 'relatorio_s3.json').write_text(texto, encoding='utf-8')
    print(texto, '\nResultados:', destino)
    return destino


def main():
    cal, cfg = carregar_execucao()
    pasta = Path(cfg['resultado'])
    destinos = []
    for etapa in CADEIAS:
        try:
            destinos.append(processar(diagnostico_recente(pasta, etapa), cal, cfg))
        except FileNotFoundError as erro:
            print(erro)
    for destino in destinos:
        visualizar(destino / 's3_tratamento_diagnostico.ply', f'{destino.parent.parent.name} - tratamento')
        visualizar(destino / 'nuvem_s3.ply', f'{destino.parent.parent.name} - nuvem S3')


if __name__ == '__main__':
    main()
