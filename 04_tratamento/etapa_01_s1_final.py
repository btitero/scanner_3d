"""S1 final: limpeza fisica comum as duas cadeias, antes do S2.

Entrada: o S1_Classico e o S1_Deep mais recentes da Nuvem_0 mais recente.
As duas nuvens recebem exatamente a mesma limpeza; assim o S2 recebe a nuvem
completamente filtrada e compara so o metodo de densificacao.
1. Mesa: sai tudo abaixo de mesa + MARGEM_MESA_MM (anel do tampo capturado pelo
   laser e fundo artificial do casco). A mesa e a faixa mais densa, ao longo do
   eixo de rotacao, entre os 10% de pontos mais baixos.
2. Laser fora do casco: o casco das fotos e sempre maior que o objeto; laser a
   mais de FORA_CASCO_MM dele contradiz as fotos e sai (na Suzanne V4: copia da
   orelha 4-5 mm para fora e faixas de laser 1-2 mm acima do casco).
3. Casco em espaco vazio: entre a camera e um ponto do laser nao ha materia, senao
   a camera nao teria visto o laser. Ponto do casco nesse trecho sai (casca que
   o casco deixa sobre regioes concavas: olhos, testa, boca).
4. Duplicados: a etapa_03 da nuvem bruta junta o casco inteiro ao laser. Ponto do casco a menos
   de COBERTURA_MM de um ponto do laser e a mesma superficie medida duas vezes;
   fica so o laser. Faces que o laser nao viu (ex.: atras da orelha) ficam.
5. Pontos soltos: pontos mais proximos que FATOR_CONEXAO * escala ficam ligados;
   grupos com menos de MIN_FRACAO do total saem.
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from etapa_00 import carregar_execucao
from etapa_00 import salvar_ply
from etapa_01_s1_classico import K_ESCALA, distancia_ao_casco, escala

# Parametros
CADEIAS = ('S1_Classico', 'S1_Deep')
MARGEM_MESA_MM = 1.0   # faixa acima da mesa que tambem sai (contato com o tampo)
FATOR_CONEXAO = 3.0    # raio de ligacao = FATOR_CONEXAO * escala local
MIN_FRACAO = 0.01      # grupos menores que 1% da nuvem sao pontos soltos
FORA_CASCO_MM = 1.0    # laser mais longe que isso do casco sai (~2 voxels do casco)
REMOVER_FORA_CASCO = True  # False: volta a so marcar
COBERTURA_MM = 1.0     # ~ diagonal do voxel do casco + meio passo entre linhas do laser
LIVRE_INICIO_MM = 1.0  # o espaco vazio comeca 1 mm a frente do laser (tolera ruido)
LIVRE_FIM_MM = 10.0    # e vai ate 10 mm em direcao a camera
LIVRE_PASSO_MM = 0.5   # amostragem do raio camera-laser (= voxel do casco)
LIVRE_RAIO_MM = 0.5    # espessura do raio: pontos do casco a menos disso saem


def s1_recente(pasta, etapa):
    # Nomes com data e hora: a ordem alfabetica e a ordem cronologica.
    candidatas = sorted(pasta.glob(f'Nuvem_0_*/{etapa}_*/s1_dados.npz'))
    if not candidatas:
        raise FileNotFoundError(f'Execute o {etapa} antes do S1 final.')
    return candidatas[-1]


def eixo_vertical(cal):
    # Ponto e direcao do eixo da mesa giratoria, com a direcao apontando para cima.
    p = np.asarray(cal['eixo']['ponto'], float)
    d = np.asarray(cal['eixo']['direcao'], float)
    d /= np.linalg.norm(d)
    if d[1] > 0:
        d = -d  # camera em pe: "para cima" e y negativo na imagem
    return p, d


def altura_mesa(h):
    # A mesa e a faixa mais densa entre os 10% de pontos mais baixos.
    baixo = h[h < np.percentile(h, 10)]
    bordas = np.arange(baixo.min(), baixo.max() + 0.25, 0.25)
    n, _ = np.histogram(baixo, bordas)
    return float(bordas[n.argmax()] + 0.125)


def centros_camera(cal, passo, indices):
    """Centro da camera, no referencial do angulo zero, para cada foto.

    A foto i foi tirada com a mesa girada i * passo graus em torno do eixo; no
    referencial do angulo zero isso equivale a camera girar no sentido oposto.
    """
    centro = np.asarray(cal['eixo']['ponto'], float)
    eixo = np.asarray(cal['eixo']['direcao'], float)
    eixo /= np.linalg.norm(eixo)
    sentido = int(cal['eixo']['sentido_mesa'])
    saida = np.empty((len(indices), 3))
    for i in np.unique(indices):
        R = Rotation.from_rotvec(np.deg2rad(i * passo * sentido) * eixo).as_matrix()
        t = centro - R @ centro
        saida[indices == i] = -t @ R  # x_camera = R x + t = 0
    return saida


def espaco_livre(laser, cameras, alvo):
    # Amostra o raio de cada ponto do laser ate a camera e marca os pontos-alvo
    # que caem a menos de LIVRE_RAIO_MM dessas amostras.
    u = cameras - laser
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    livre = np.zeros(len(alvo), bool)
    for s in np.arange(LIVRE_INICIO_MM, LIVRE_FIM_MM + 1e-9, LIVRE_PASSO_MM):
        d, _ = cKDTree(laser + s * u).query(alvo, distance_upper_bound=LIVRE_RAIO_MM)
        livre |= np.isfinite(d)
    return livre


def grupos(xyz, raio):
    # Componentes conexas do grafo "dois pontos a menos de raio".
    pares = cKDTree(xyz).query_pairs(raio, output_type='ndarray')
    grafo = coo_matrix((np.ones(len(pares)), (pares[:, 0], pares[:, 1])),
                       shape=(len(xyz), len(xyz)))
    _, rotulo = connected_components(grafo, directed=False)
    return np.bincount(rotulo)[rotulo]  # tamanho do grupo de cada ponto


def processar(arquivo, cal, casco, cfg):
    inicio = time.perf_counter()
    with np.load(arquivo) as d:
        mantido = ~d['removido']
        indice = np.flatnonzero(mantido)
        xyz, rgb, fonte = d['xyz_s1'][mantido], d['rgb'][mantido], d['fonte'][mantido]
    # Foto de origem de cada ponto do laser (o laser vem primeiro na Nuvem_0)
    with np.load(arquivo.parent.parent / 'nuvem_0_dados.npz') as d:
        foto = d['indice_laser']
    print(f'{arquivo.parent.name}: {len(xyz)} pontos')

    # 1. Mesa
    p, eixo = eixo_vertical(cal)
    h = (xyz - p) @ eixo
    mesa = altura_mesa(h)
    flag_mesa = h < mesa + MARGEM_MESA_MM

    # 2. Casco: laser fora do casco (os pontos do casco estao nele por definicao)
    dist_casco = distancia_ao_casco(xyz, *casco)
    flag_casco = (dist_casco > FORA_CASCO_MM) & ~flag_mesa

    # 3. Casco em espaco vazio (raio camera -> laser)
    laser = (fonte == 0) & ~flag_mesa & ~(flag_casco & REMOVER_FORA_CASCO)
    do_casco = np.flatnonzero((fonte == 1) & ~flag_mesa)
    flag_livre = np.zeros(len(xyz), bool)
    flag_dup = np.zeros(len(xyz), bool)
    if laser.any() and len(do_casco):
        cameras = centros_camera(cal, float(cfg['passo']), foto[indice[laser]])
        flag_livre[do_casco] = espaco_livre(xyz[laser], cameras, xyz[do_casco])

        # 4. Duplicados: casco sobre superficie que o laser ja mediu
        resto_casco = do_casco[~flag_livre[do_casco]]
        dist, _ = cKDTree(xyz[laser]).query(xyz[resto_casco])
        flag_dup[resto_casco] = dist < COBERTURA_MM

    # 5. Pontos soltos, por ultimo (a mesa ligaria tudo pela base, e os cortes
    #    anteriores podem deixar fragmentos isolados)
    flag_solto = np.zeros(len(xyz), bool)
    resto = np.flatnonzero(~flag_mesa & ~(flag_casco & REMOVER_FORA_CASCO) & ~flag_livre
                           & ~flag_dup)
    esp = escala(xyz[resto], K_ESCALA)
    tamanho = grupos(xyz[resto], FATOR_CONEXAO * esp)
    flag_solto[resto] = tamanho < MIN_FRACAO * len(resto)

    removido = (flag_mesa | flag_solto | flag_livre | flag_dup
                | (flag_casco & REMOVER_FORA_CASCO))
    final = ~removido
    destino = arquivo.parent / ('S1_Final_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    destino.mkdir(exist_ok=False)
    salvar_ply(destino / 'nuvem_s1_final.ply', xyz[final], rgb[final])
    # Diagnostico: cinza mantido, amarelo mesa, magenta fora do casco, verde casco em
    # espaco vazio, ciano duplicado, vermelho solto
    cor = np.tile([0.6, 0.6, 0.6], (len(xyz), 1))
    cor[flag_casco] = [1.0, 0.0, 1.0]
    cor[flag_livre] = [0.0, 0.7, 0.0]
    cor[flag_dup] = [0.0, 0.8, 1.0]
    cor[flag_mesa] = [1.0, 0.85, 0.0]
    cor[flag_solto] = [1.0, 0.0, 0.0]
    salvar_ply(destino / 's1_final_diagnostico.ply', xyz, cor)
    np.savez_compressed(destino / 's1_final_dados.npz', xyz=xyz[final], rgb=rgb[final],
                        fonte=fonte[final], indice_s1=indice[final],
                        fora_casco=flag_casco[final], distancia_casco_mm=dist_casco[final],
                        altura_mesa_mm=mesa, eixo_ponto=p, eixo_direcao=eixo)
    relatorio = dict(metodo='S1 final: mesa + laser fora do casco + casco em espaco vazio + duplicados + soltos',
                     objeto=cfg['nome'], entrada=str(arquivo),
                     entrada_sha256=hashlib.sha256(arquivo.read_bytes()).hexdigest(),
                     parametros=dict(margem_mesa_mm=MARGEM_MESA_MM, fator_conexao=FATOR_CONEXAO,
                                     min_fracao=MIN_FRACAO, fora_casco_mm=FORA_CASCO_MM,
                                     remover_fora_casco=REMOVER_FORA_CASCO,
                                     cobertura_mm=COBERTURA_MM, livre_inicio_mm=LIVRE_INICIO_MM,
                                     livre_fim_mm=LIVRE_FIM_MM, livre_passo_mm=LIVRE_PASSO_MM,
                                     livre_raio_mm=LIVRE_RAIO_MM),
                     altura_mesa_mm=mesa, escala_mm=esp, raio_conexao_mm=FATOR_CONEXAO * esp,
                     total_entrada=len(xyz), mesa=int(flag_mesa.sum()),
                     fora_casco=int(flag_casco.sum()), espaco_vazio=int(flag_livre.sum()),
                     duplicados=int(flag_dup.sum()),
                     soltos=int(flag_solto.sum()),
                     total_saida=int(final.sum()),
                     tempo_execucao_s=time.perf_counter() - inicio)
    texto = json.dumps(relatorio, indent=4, ensure_ascii=False)
    (destino / 'relatorio_s1_final.json').write_text(texto, encoding='utf-8')
    print(texto, '\nResultados:', destino)
    return destino


def main():
    cal, cfg = carregar_execucao()
    pasta = Path(cfg['resultado'])
    with np.load(pasta / 'visual_hull_volume.npz') as v:
        casco = (v['ocupacao'].astype(bool), v['origem'], float(v['voxel_mm']))
    destinos = []
    for etapa in CADEIAS:
        try:
            destinos.append(processar(s1_recente(pasta, etapa), cal, casco, cfg))
        except FileNotFoundError as erro:
            print(erro)

    try:
        import open3d as o3d
    except ImportError:
        print('Open3D indisponivel; arquivos salvos.')
        return
    for destino in destinos:
        for nome in ('s1_final_diagnostico.ply', 'nuvem_s1_final.ply'):
            n = o3d.io.read_point_cloud(str(destino / nome))
            o3d.visualization.draw_geometries([n], window_name=f'{destino.parent.name} - {nome}')


if __name__ == '__main__':
    main()
