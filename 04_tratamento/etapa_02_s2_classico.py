"""S2 classico: densidade e lacunas por reconstrucao de Poisson rastreada.

Entrada: o S1_Final mais recente da cadeia S1_Classico (etapa_01_s1_final),
ou seja, a nuvem ja sem mesa e sem pontos soltos.
1. Normais por PCA local, orientadas de forma consistente pela arvore geradora.
2. Superficie implicita por Poisson rastreado (screened Poisson); os vertices de
   baixa densidade de suporte sao cortados (regiao sem dado = superficie inventada).
3. A superficie e amostrada e os pontos novos passam pela regra comum ao S2 deep:
   - os pontos do S1 nao se movem;
   - um ponto novo so entra onde o ponto do S1 mais proximo esta a mais de ALVO_MM
     (falta densidade) e a no maximo MAX_LACUNA_MM (alem disso e invencao);
   - nada novo abaixo da mesa (base apoiada, nunca medida) nem fora do casco
     visual das fotos (onde o objeto nao pode estar);
   - ate LACUNA_MM e densificacao, acima e preenchimento de lacuna.
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from etapa_00 import carregar_execucao
from etapa_00 import salvar_ply
from etapa_01_s1_classico import distancia_ao_casco
from etapa_01_s1_final import eixo_vertical

# Parametros
K_NORMAL = 30          # vizinhos da PCA das normais
K_ORIENTAR = 15        # vizinhos da arvore de orientacao das normais
PROFUNDIDADE = 9       # profundidade da octree do Poisson (2^9 celulas por lado)
CORTE_DENSIDADE = 0.05 # fracao dos vertices com menor suporte que e cortada
ALVO_MM = 0.5          # espacamento desejado da nuvem final
LACUNA_MM = 2.0        # acima disso o ponto novo e preenchimento de lacuna
MAX_LACUNA_MM = 8.0    # acima disso o ponto novo e rejeitado (invencao)
K_ESCALA = 10          # escala = distancia mediana ao 10o vizinho (igual ao S1)
MARGEM_MESA_MM = 1.5   # nada novo abaixo de mesa + margem
FORA_CASCO_MM = 2.0    # nada novo mais longe que isso do casco (mesmo limite do S1)

# Cores do diagnostico
COR_ORIGINAL = [0.6, 0.6, 0.6]
COR_DENSIFICACAO = [0.0, 0.8, 0.0]
COR_LACUNA = [1.0, 0.3, 0.0]


def entrada_recente(pasta, etapa):
    # Nomes com data e hora: a ordem alfabetica e a ordem cronologica.
    candidatas = sorted(pasta.glob(f'Nuvem_0_*/{etapa}_*/S1_Final_*/s1_final_dados.npz'))
    if not candidatas:
        raise FileNotFoundError(f'Execute o {etapa} e o etapa_01_s1_final antes do S2.')
    return candidatas[-1]


def carregar_s1(arquivo):
    # Nuvem final do S1 (ja filtrada) e a altura da mesa medida no S1 final.
    with np.load(arquivo) as d:
        return d['xyz'], d['rgb'], d['fonte'], float(d['altura_mesa_mm'])


def escala(xyz, k=K_ESCALA):
    d, _ = cKDTree(xyz).query(xyz, k=k + 1)
    return float(np.median(d[:, k]))


def regiao_valida(candidatos, cal, pasta, mesa):
    """Onde um ponto novo pode existir: acima da mesa e junto ao casco visual."""
    p, d = eixo_vertical(cal)
    acima = (candidatos - p) @ d > mesa + MARGEM_MESA_MM
    with np.load(pasta / 'visual_hull_volume.npz') as v:
        volume, origem, voxel = v['ocupacao'].astype(bool), v['origem'], float(v['voxel_mm'])
    casco = distancia_ao_casco(candidatos, volume, origem, voxel) <= FORA_CASCO_MM
    return acima, casco


def completar(xyz, rgb, candidatos, acima, casco,
              alvo=ALVO_MM, lacuna=LACUNA_MM, maximo=MAX_LACUNA_MM):
    """Regra comum do S2: decide quais pontos candidatos entram na nuvem.

    Retorna os pontos novos, a cor herdada do vizinho do S1, o tipo
    (0 = densificacao, 1 = lacuna), a distancia ao S1 e quantos candidatos
    foram rejeitados por cada motivo.
    """
    dist, idx = cKDTree(xyz).query(candidatos)
    longe = dist > maximo
    falta = (dist > alvo) & ~longe
    sel = falta & acima & casco
    rejeitados = dict(longe=int(longe.sum()), mesa=int((falta & ~acima).sum()),
                      casco=int((falta & acima & ~casco).sum()))
    novos, dist, idx = candidatos[sel], dist[sel], idx[sel]
    # Um ponto novo por celula de ALVO_MM: evita amontoar candidatos.
    celula = np.floor(novos / alvo).astype(np.int64)
    _, primeiro = np.unique(celula, axis=0, return_index=True)
    primeiro = np.sort(primeiro)
    novos, dist, idx = novos[primeiro], dist[primeiro], idx[primeiro]
    tipo = (dist > lacuna).astype(np.int8)
    return novos, rgb[idx], tipo, dist, rejeitados


def normais(nuvem):
    import open3d as o3d
    nuvem.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(K_NORMAL))
    nuvem.orient_normals_consistent_tangent_plane(K_ORIENTAR)
    # A arvore so garante coerencia entre vizinhos; o sinal global e escolhido
    # para que a maioria das normais aponte para fora do centro do objeto.
    xyz, n = np.asarray(nuvem.points), np.asarray(nuvem.normals)
    if np.mean(np.sum(n * (xyz - xyz.mean(axis=0)), axis=1)) < 0:
        nuvem.normals = o3d.utility.Vector3dVector(-n)
    return nuvem


def poisson(nuvem):
    """Funcao indicadora cujo gradiente acompanha as normais (Poisson rastreado).

    O termo de rastreamento prende a superficie aos pontos; a densidade devolvida
    mede quantos pontos sustentam cada vertice. Vertices com pouco suporte estao
    onde nao houve medida (ex.: a base apoiada na mesa) e sao cortados.
    """
    import open3d as o3d
    malha, densidade = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        nuvem, depth=PROFUNDIDADE)
    densidade = np.asarray(densidade)
    corte = np.quantile(densidade, CORTE_DENSIDADE)
    malha.remove_vertices_by_mask(densidade < corte)
    malha.remove_unreferenced_vertices()
    return malha, float(corte)


def amostrar(malha, alvo=ALVO_MM):
    # Amostragem uniforme por area: ~4 candidatos por celula de ALVO_MM.
    n = int(4 * malha.get_surface_area() / alvo ** 2)
    return np.asarray(malha.sample_points_uniformly(n).points), n


def salvar(destino, xyz, rgb, fonte, novos, cor, tipo, dist, info, rotulo, inicio):
    """Grava nuvem final, diagnostico, dados e relatorio (igual nos dois S2)."""
    final = np.vstack([xyz, novos])
    salvar_ply(destino / 'nuvem_s2.ply', final, np.vstack([rgb, cor]))
    diag = np.vstack([np.tile(COR_ORIGINAL, (len(xyz), 1)),
                      np.where(tipo[:, None] == 1, COR_LACUNA, COR_DENSIFICACAO)])
    salvar_ply(destino / 's2_diagnostico.ply', final, diag)
    np.savez_compressed(destino / 's2_dados.npz', xyz=final, rgb=np.vstack([rgb, cor]),
                        fonte=np.concatenate([fonte, np.full(len(novos), 2, np.uint8)]),
                        tipo=np.concatenate([np.full(len(xyz), -1, np.int8), tipo]),
                        distancia_s1_mm=np.concatenate([np.zeros(len(xyz)), dist]))
    info.update(pontos_s1=len(xyz), pontos_novos=len(novos),
                densificacao=int((tipo == 0).sum()), lacuna=int((tipo == 1).sum()),
                total_saida=len(final), escala_s1_mm=escala(xyz), escala_s2_mm=escala(final),
                distancia_nova_mediana_mm=float(np.median(dist)) if len(dist) else 0.0,
                tempo_execucao_s=time.perf_counter() - inicio)
    texto = json.dumps(info, indent=4, ensure_ascii=False)
    (destino / 'relatorio_s2.json').write_text(texto, encoding='utf-8')
    print(texto, '\nResultados:', destino)

    try:
        import open3d as o3d
    except ImportError:
        print('Open3D indisponivel; arquivos salvos.')
        return
    for nome in ('s2_diagnostico.ply', 'nuvem_s2.ply'):
        n = o3d.io.read_point_cloud(str(destino / nome))
        o3d.visualization.draw_geometries([n], window_name=f'{rotulo} - {nome}')


def main():
    import open3d as o3d
    inicio = time.perf_counter()
    cal, cfg = carregar_execucao()
    pasta = Path(cfg['resultado'])
    arquivo = entrada_recente(pasta, 'S1_Classico')
    xyz, rgb, fonte, mesa = carregar_s1(arquivo)
    print('Entrada:', arquivo.parent.name, '|', len(xyz), 'pontos')

    # 1. Normais orientadas
    nuvem = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    nuvem = normais(nuvem)
    print('Normais prontas:', f'{time.perf_counter() - inicio:.1f} s')

    # 2. Superficie de Poisson com corte por densidade
    malha, corte = poisson(nuvem)
    print('Malha:', len(malha.vertices), 'vertices |',
          f'{malha.get_surface_area():.0f} mm2')

    # 3. Amostragem e regra comum
    candidatos, n_cand = amostrar(malha)
    acima, casco = regiao_valida(candidatos, cal, pasta, mesa)
    novos, cor, tipo, dist, rejeitados = completar(xyz, rgb, candidatos, acima, casco)

    destino = arquivo.parent / ('S2_Classico_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    destino.mkdir(exist_ok=False)
    o3d.io.write_triangle_mesh(str(destino / 'malha_poisson.ply'), malha)
    info = dict(metodo='S2 classico: Poisson rastreado + corte por densidade + regra comum',
                objeto=cfg['nome'], entrada=str(arquivo),
                entrada_sha256=hashlib.sha256(arquivo.read_bytes()).hexdigest(),
                parametros=dict(k_normal=K_NORMAL, k_orientar=K_ORIENTAR,
                                profundidade=PROFUNDIDADE, corte_densidade=CORTE_DENSIDADE,
                                alvo_mm=ALVO_MM, lacuna_mm=LACUNA_MM,
                                max_lacuna_mm=MAX_LACUNA_MM, margem_mesa_mm=MARGEM_MESA_MM,
                                fora_casco_mm=FORA_CASCO_MM),
                densidade_corte=corte, area_malha_mm2=malha.get_surface_area(),
                altura_mesa_mm=mesa, candidatos=n_cand, rejeitados=rejeitados)
    salvar(destino, xyz, rgb, fonte, novos, cor, tipo, dist, info, 'S2 classico', inicio)


if __name__ == '__main__':
    main()
