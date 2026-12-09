"""S1 classico: outliers por SOR, ROR e consistencia com o casco; ruido por MLS.

Entrada: a Nuvem_0 mais recente da execucao ativa (etapa_03 da nuvem bruta).
Cada fonte (0 = laser, 1 = casco) e tratada separadamente, porque as densidades
sao muito diferentes. Nenhum ponto e apagado do registro: o arquivo de dados
guarda a posicao original, a posicao final e o motivo de cada remocao.
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from etapa_00 import carregar_execucao
from etapa_00 import salvar_ply

# Parametros (distancias em multiplos da escala local medida em cada fonte)
K_SOR = 20            # vizinhos usados no SOR
ALFA_SOR = 2.0        # limiar: media + ALFA * desvio padrao
K_ESCALA = 10         # escala local = distancia mediana ao 10o vizinho
FATOR_ROR = 1.5       # raio do ROR = FATOR_ROR * escala
MIN_ROR = 5           # vizinhos minimos dentro do raio
FORA_CASCO_MM = 2.0   # laser mais longe que isso do casco = inconsistente
USAR_CASCO = False    # True: tambem remove o laser fora do casco (senao so marca)
K_MLS = 30            # vizinhos do ajuste local
FATOR_MLS = 1.5       # largura do peso gaussiano = FATOR_MLS * escala
BLOCO = 20_000


def nuvem_recente(pasta):
    candidatas = sorted(pasta.glob('Nuvem_0_*/nuvem_0_dados.npz'))
    if not candidatas:
        raise FileNotFoundError('Execute a etapa_03 da nuvem bruta antes do S1.')
    return candidatas[-1]


def escala(xyz, k):
    # O laser e denso ao longo da linha e ralo entre fotos: o vizinho mais
    # proximo subestima a resolucao. O k-esimo vizinho cruza as linhas.
    d, _ = cKDTree(xyz).query(xyz, k=k + 1)
    return float(np.median(d[:, k]))


def sor(xyz, k, alfa):
    # Ponto cuja distancia media aos k vizinhos foge da estatistica da fonte.
    d, _ = cKDTree(xyz).query(xyz, k=k + 1)
    media = d[:, 1:].mean(axis=1)
    return media > media.mean() + alfa * media.std()


def ror(xyz, raio, minimo):
    # Ponto com poucos vizinhos numa esfera de raio fixo (pega aglomerados soltos).
    n = cKDTree(xyz).query_ball_point(xyz, raio, return_length=True) - 1
    return n < minimo


def distancia_ao_casco(xyz, volume, origem, voxel):
    # Distancia (mm) ate o voxel ocupado mais proximo; 0 = dentro do casco.
    mapa = distance_transform_edt(~volume) * voxel
    ijk = np.rint((xyz - origem) / voxel).astype(int)
    dentro = np.all((ijk >= 0) & (ijk < volume.shape), axis=1)
    dist = np.full(len(xyz), np.inf)
    dist[dentro] = mapa[tuple(ijk[dentro].T)]
    return dist


def mls(xyz, k, h):
    """Projeta cada ponto num polinomio de grau 2 ajustado aos vizinhos.

    1. Centro q e plano local por PCA ponderada (peso gaussiano exp(-(d/h)^2)).
    2. Altura dos vizinhos sobre o plano: t = a0 + a1 u + a2 v + a3 u2 + a4 uv + a5 v2
       por minimos quadrados ponderados.
    3. O ponto e levado a superficie ajustada na mesma posicao (u, v).
    """
    arvore = cKDTree(xyz)
    novo = np.empty_like(xyz)
    for i in range(0, len(xyz), BLOCO):
        p = xyz[i:i+BLOCO]
        d, idx = arvore.query(p, k=k)
        viz = xyz[idx]
        w = np.exp(-(d / h) ** 2)
        q = (w[..., None] * viz).sum(1) / w.sum(1, keepdims=True)
        c = viz - q[:, None]
        cov = np.einsum('bki,bkj,bk->bij', c, c, w)
        _, vec = np.linalg.eigh(cov)
        e1, e2, n = vec[:, :, 2], vec[:, :, 1], vec[:, :, 0]
        u = np.einsum('bki,bi->bk', c, e1)
        v = np.einsum('bki,bi->bk', c, e2)
        t = np.einsum('bki,bi->bk', c, n)
        A = np.stack([np.ones_like(u), u, v, u*u, u*v, v*v], axis=-1)
        Aw = A * w[..., None]
        M = np.einsum('bki,bkj->bij', Aw, A) + 1e-9 * np.eye(6)
        a = np.linalg.solve(M, np.einsum('bki,bk->bi', Aw, t)[..., None])[..., 0]
        r = p - q
        pu, pv = np.einsum('bi,bi->b', r, e1), np.einsum('bi,bi->b', r, e2)
        base = np.stack([np.ones_like(pu), pu, pv, pu*pu, pu*pv, pv*pv], axis=-1)
        f = np.einsum('bi,bi->b', base, a)
        novo[i:i+BLOCO] = q + pu[:, None]*e1 + pv[:, None]*e2 + f[:, None]*n
    return novo


def main():
    inicio = time.perf_counter()
    _, cfg = carregar_execucao()
    pasta = Path(cfg['resultado'])
    arquivo = nuvem_recente(pasta)
    with np.load(arquivo) as d:
        xyz, rgb, fonte = d['xyz'], d['rgb'], d['fonte']
    with np.load(pasta / 'visual_hull_volume.npz') as d:
        volume, origem, voxel = d['ocupacao'].astype(bool), d['origem'], float(d['voxel_mm'])
    print('Entrada:', arquivo.parent.name, '|', len(xyz), 'pontos')

    # 1. Outliers, por fonte
    flag_sor = np.zeros(len(xyz), bool)
    flag_ror = np.zeros(len(xyz), bool)
    flag_casco = np.zeros(len(xyz), bool)
    dist_casco = distancia_ao_casco(xyz, volume, origem, voxel)
    resumo = {}
    for f, nome in ((0, 'laser'), (1, 'casco')):
        sel = np.flatnonzero(fonte == f)
        if len(sel) < K_MLS + 1:
            continue
        esp = escala(xyz[sel], K_ESCALA)
        flag_sor[sel] = sor(xyz[sel], K_SOR, ALFA_SOR)
        flag_ror[sel] = ror(xyz[sel], FATOR_ROR * esp, MIN_ROR)
        if f == 0:
            # O casco das fotos diz onde o objeto pode estar.
            flag_casco[sel] = dist_casco[sel] > FORA_CASCO_MM
        resumo[nome] = dict(pontos=len(sel), escala_mm=esp,
                            raio_ror_mm=FATOR_ROR * esp, largura_mls_mm=FATOR_MLS * esp,
                            sor=int(flag_sor[sel].sum()), ror=int(flag_ror[sel].sum()),
                            fora_casco=int(flag_casco[sel].sum()))
    removido = flag_sor | flag_ror | (flag_casco & USAR_CASCO)

    # 2. Ruido: MLS so nos pontos mantidos, cada fonte com os seus vizinhos
    final = xyz.copy()
    for f, nome in ((0, 'laser'), (1, 'casco')):
        sel = np.flatnonzero((fonte == f) & ~removido)
        if nome in resumo and len(sel) > K_MLS:
            final[sel] = mls(xyz[sel], K_MLS, resumo[nome]['largura_mls_mm'])
    desloc = np.linalg.norm(final - xyz, axis=1)
    desloc[removido] = 0
    for f, nome in ((0, 'laser'), (1, 'casco')):
        sel = (fonte == f) & ~removido
        if nome in resumo:
            resumo[nome].update(mantidos=int(sel.sum()),
                                deslocamento_medio_mm=float(desloc[sel].mean()),
                                deslocamento_p95_mm=float(np.percentile(desloc[sel], 95)))

    # 3. Salvar
    destino = arquivo.parent / ('S1_Classico_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    destino.mkdir(exist_ok=False)
    mantido = ~removido
    salvar_ply(destino / 'nuvem_s1.ply', final[mantido], rgb[mantido])
    # Diagnostico: cinza/azul mantidos, vermelho SOR, laranja ROR, magenta fora do casco
    cor = np.where(fonte[:, None] == 0, [0.6, 0.6, 0.6], [0.2, 0.4, 1.0])
    cor[flag_ror] = [1.0, 0.5, 0.0]
    cor[flag_sor] = [1.0, 0.0, 0.0]
    cor[flag_casco] = [1.0, 0.0, 1.0]
    salvar_ply(destino / 's1_diagnostico.ply', xyz, cor)
    np.savez_compressed(destino / 's1_dados.npz', xyz_original=xyz, xyz_s1=final, rgb=rgb,
                        fonte=fonte, sor=flag_sor, ror=flag_ror, fora_casco=flag_casco,
                        removido=removido, distancia_casco_mm=dist_casco,
                        deslocamento_mm=desloc)
    relatorio = dict(metodo='S1 classico: SOR + ROR + consistencia com o casco + MLS grau 2',
                     objeto=cfg['nome'], entrada=str(arquivo),
                     entrada_sha256=hashlib.sha256(arquivo.read_bytes()).hexdigest(),
                     parametros=dict(k_sor=K_SOR, alfa_sor=ALFA_SOR, fator_ror=FATOR_ROR,
                                     k_escala=K_ESCALA, min_ror=MIN_ROR,
                                     fora_casco_mm=FORA_CASCO_MM, usar_casco=USAR_CASCO,
                                     k_mls=K_MLS, fator_mls=FATOR_MLS),
                     fontes=resumo, total_entrada=len(xyz), total_removido=int(removido.sum()),
                     total_saida=int(mantido.sum()),
                     tempo_execucao_s=time.perf_counter() - inicio)
    texto = json.dumps(relatorio, indent=4, ensure_ascii=False)
    (destino / 'relatorio_s1.json').write_text(texto, encoding='utf-8')
    print(texto, '\nResultados:', destino)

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
