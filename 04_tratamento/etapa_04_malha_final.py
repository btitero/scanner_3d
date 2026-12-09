"""Etapa final: malha fechada da nuvem tratada, exportada em STL e STEP.

Entrada: o S3_Tratamento mais recente de cada cadeia (Classico e Deep).
1. Referencial da peca: origem no eixo da mesa, na altura do tampo; Z para cima
   (eixo de rotacao); -Y voltado para a camera no angulo zero. Unidade: mm.
2. Base plana: a base apoiada nunca e medida. Os pontos mais baixos sao projetados
   no tampo (Z = 0), a pegada e preenchida e vira pontos com normal para baixo.
3. Superficie por Poisson rastreado. Partes mais finas que a celula do Poisson
   (ex.: orelha) podem sair com arestas compartilhadas por mais de duas faces, o
   que impede virar solido. Por isso a malha e refeita: ocupacao (dentro/fora) da
   superficie numa grade de GRADE_MM, suavizada, e marching cubes. O resultado e
   sempre fechado, com cada aresta em exatamente duas faces.
4. STL (Tinkercad, Fusion, fatiador) com ate MAX_TRI_STL triangulos e STEP (Fusion,
   SolidWorks) com ate MAX_TRI_STEP faces planas: o STEP e escrito aqui mesmo,
   como B-rep de faces planas (um triangulo = uma face).
"""
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter
from skimage.measure import marching_cubes

from etapa_00 import carregar_execucao

# Parametros
CADEIAS = ('S2_Classico', 'S2_Deep')
K_NORMAL = 30
K_ORIENTAR = 15
PROFUNDIDADE = 9        # Poisson: 2^9 celulas por lado
BASE_FAIXA_MM = 3.0     # pontos ate esta altura definem a pegada da base
BASE_PASSO_MM = 0.5     # espacamento dos pontos da base e da grade da pegada
GRADE_MM = 0.3          # grade da malha fechada (marching cubes)
SUAVIZAR = 0.8          # desvio do filtro gaussiano da ocupacao, em celulas
MAX_TRI_STL = 200_000
MAX_TRI_STEP = 8_000    # o Fusion fica lento acima de ~10 mil faces


def tratamento_recente(pasta, etapa):
    # Nomes com data e hora: a ordem alfabetica e a ordem cronologica.
    candidatas = sorted(pasta.glob(
        f'Nuvem_0_*/*/S1_Final_*/{etapa}_*/S3_Diagnostico_*/S3_Tratamento_*/s3_dados.npz'))
    if not candidatas:
        raise FileNotFoundError(f'Execute o etapa_03_s3_tratamento antes ({etapa}).')
    return candidatas[-1]


def referencial(arquivo):
    """Pontos finais no referencial da peca (Z para cima, base em Z = 0)."""
    with np.load(arquivo) as d:
        xyz = d['xyz'][~d['removido']]
    with np.load(arquivo.parents[3] / 's1_final_dados.npz') as d:
        p, z, mesa = d['eixo_ponto'], d['eixo_direcao'], float(d['altura_mesa_mm'])
    origem = p + mesa * z
    frente = -origem + (origem @ z) * z  # do eixo ate a camera, no plano do tampo
    y = -frente / np.linalg.norm(frente)
    x = np.cross(y, z)
    R = np.stack([x, y, z])
    return (xyz - origem) @ R.T


def base_plana(xyz):
    """Pontos no tampo (Z = 0) cobrindo a pegada da peca, com normal para baixo."""
    baixo = xyz[xyz[:, 2] < BASE_FAIXA_MM, :2]
    mini = baixo.min(axis=0) - 2 * BASE_PASSO_MM
    ij = np.floor((baixo - mini) / BASE_PASSO_MM).astype(int)
    grade = np.zeros(ij.max(axis=0) + 3, bool)
    grade[ij[:, 0], ij[:, 1]] = True
    grade = binary_fill_holes(binary_closing(grade, iterations=4))
    i, j = np.nonzero(grade)
    pts = np.c_[mini + (np.c_[i, j] + 0.5) * BASE_PASSO_MM, np.zeros(len(i))]
    return pts, np.tile([0.0, 0.0, -1.0], (len(pts), 1))


def poisson(xyz):
    import open3d as o3d
    nuvem = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    nuvem.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(K_NORMAL))
    nuvem.orient_normals_consistent_tangent_plane(K_ORIENTAR)
    n = np.asarray(nuvem.normals)
    if np.mean(np.sum(n * (xyz - xyz.mean(axis=0)), axis=1)) < 0:
        n = -n
    base, nb = base_plana(xyz)
    tudo = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([xyz, base])))
    tudo.normals = o3d.utility.Vector3dVector(np.vstack([n, nb]))
    malha, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(tudo, depth=PROFUNDIDADE)
    return malha, len(base)


def maior_pedaco(malha):
    rotulo, tamanho, _ = malha.cluster_connected_triangles()
    malha.remove_triangles_by_mask(np.asarray(rotulo) != int(np.argmax(tamanho)))
    malha.remove_unreferenced_vertices()
    return malha


def malha_fechada(xyz):
    """Poisson -> ocupacao numa grade -> marching cubes (sempre fechada)."""
    import open3d as o3d
    superficie, n_base = poisson(xyz)
    cena = o3d.t.geometry.RaycastingScene()
    cena.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(maior_pedaco(superficie)))
    caixa = superficie.get_axis_aligned_bounding_box()
    mini = np.asarray(caixa.min_bound) - 4 * GRADE_MM
    n = np.ceil((np.asarray(caixa.max_bound) + 4 * GRADE_MM - mini) / GRADE_MM).astype(int) + 1
    eixos = [mini[k] + np.arange(n[k]) * GRADE_MM for k in range(3)]
    ocupacao = np.empty(n, np.float32)
    for i in range(n[0]):  # uma fatia por vez, para caber na memoria
        g = np.stack(np.meshgrid([eixos[0][i]], eixos[1], eixos[2], indexing='ij'), -1)
        q = o3d.core.Tensor(g.reshape(-1, 3).astype(np.float32))
        ocupacao[i] = cena.compute_occupancy(q, nsamples=3).numpy().reshape(n[1], n[2])
    v, f, _, _ = marching_cubes(gaussian_filter(ocupacao, SUAVIZAR), 0.5,
                                spacing=(GRADE_MM,) * 3)
    malha = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v + mini),
                                      o3d.utility.Vector3iVector(f[:, ::-1].astype(np.int32)))
    malha = maior_pedaco(malha)  # f[:, ::-1]: normais para fora
    malha.compute_triangle_normals()
    return malha, n_base


def fechada(malha):
    # Solido valido: toda aresta em duas faces, percorrida uma vez em cada sentido
    f = np.asarray(malha.triangles)
    d = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
    _, c = np.unique(np.sort(d, axis=1), axis=0, return_counts=True)
    _, cd = np.unique(d, axis=0, return_counts=True)
    return bool((c == 2).all() and (cd == 1).all())


def volume(malha):
    v, f = np.asarray(malha.vertices), np.asarray(malha.triangles)
    return float(np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)


def reduzir(malha, maximo):
    if len(malha.triangles) <= maximo:
        return malha
    m = malha.simplify_quadric_decimation(maximo)
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    m.compute_triangle_normals()
    return m


def escrever_step(path, malha, nome):
    """STEP AP214 com B-rep de faces planas: cada triangulo vira uma face."""
    v = np.asarray(malha.vertices)
    t = np.asarray(malha.triangles)
    linhas = []

    def e(texto):
        linhas.append(f'#{len(linhas) + 1}={texto};')
        return f'#{len(linhas)}'

    def tupla(a):
        return '(' + ','.join(f'{x:.6f}' for x in a) + ')'

    def pt(a):
        return e(f"CARTESIAN_POINT('',{tupla(a)})")

    def dr(a):
        return e(f"DIRECTION('',{tupla(a)})")

    # Produto, unidades (mm) e contexto geometrico
    ctx = e("APPLICATION_CONTEXT('automotive design')")
    e(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,{ctx})")
    pctx = e(f"PRODUCT_CONTEXT('',{ctx},'mechanical')")
    prod = e(f"PRODUCT('{nome}','{nome}','',({pctx}))")
    pdf = e(f"PRODUCT_DEFINITION_FORMATION('','',{prod})")
    dctx = e(f"PRODUCT_DEFINITION_CONTEXT('part definition',{ctx},'design')")
    pdef = e(f"PRODUCT_DEFINITION('design','',{pdf},{dctx})")
    pds = e(f"PRODUCT_DEFINITION_SHAPE('','',{pdef})")
    mm = e("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
    rad = e("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    sr = e("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
    inc = e(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-03),{mm},'distance_accuracy_value','')")
    gctx = e(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT(({inc}))"
             f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({mm},{rad},{sr}))REPRESENTATION_CONTEXT('',''))")
    eixo = e(f"AXIS2_PLACEMENT_3D('',{pt([0, 0, 0])},{dr([0, 0, 1])},{dr([1, 0, 0])})")

    # Topologia: vertices, arestas compartilhadas (retas) e faces planas
    pontos = [pt(a) for a in v]
    vertices = [e(f"VERTEX_POINT('',{c})") for c in pontos]
    arestas, faces = {}, []
    for tri in t:
        laco = []
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            i, j = min(a, b), max(a, b)
            if (i, j) not in arestas:
                d = v[j] - v[i]
                comp = float(np.linalg.norm(d))
                vetor = e(f"VECTOR('',{dr(d / comp)},{comp:.6f})")
                reta = e(f"LINE('',{pontos[i]},{vetor})")
                arestas[i, j] = e(f"EDGE_CURVE('',{vertices[i]},{vertices[j]},{reta},.T.)")
            laco.append(e(f"ORIENTED_EDGE('',*,*,{arestas[i, j]},{'.T.' if a < b else '.F.'})"))
        u, w = v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]]
        normal = np.cross(u, w)
        apoio = e(f"AXIS2_PLACEMENT_3D('',{pontos[tri[0]]},{dr(normal / np.linalg.norm(normal))},"
                  f"{dr(u / np.linalg.norm(u))})")
        plano = e(f"PLANE('',{apoio})")
        contorno = e(f"EDGE_LOOP('',({','.join(laco)}))")
        borda = e(f"FACE_OUTER_BOUND('',{contorno},.T.)")
        faces.append(e(f"ADVANCED_FACE('',({borda}),{plano},.T.)"))

    lista = ','.join(faces)
    if fechada(malha):  # solido fechado
        casca = e(f"CLOSED_SHELL('',({lista}))")
        corpo = e(f"MANIFOLD_SOLID_BREP('{nome}',{casca})")
        rep = e(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{nome}',({eixo},{corpo}),{gctx})")
    else:  # superficie aberta
        casca = e(f"OPEN_SHELL('',({lista}))")
        corpo = e(f"SHELL_BASED_SURFACE_MODEL('{nome}',({casca}))")
        rep = e(f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('{nome}',({eixo},{corpo}),{gctx})")
    e(f"SHAPE_DEFINITION_REPRESENTATION({pds},{rep})")

    cabecalho = ("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Scanner 3D - malha final'),'2;1');\n"
                 f"FILE_NAME('{Path(path).name}','{datetime.now():%Y-%m-%dT%H:%M:%S}',(''),(''),'','','');\n"
                 "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n")
    Path(path).write_text(cabecalho + '\n'.join(linhas) + '\nENDSEC;\nEND-ISO-10303-21;\n',
                          encoding='ascii')


def fidelidade(malha, xyz):
    # Distancia de cada ponto final ate a superficie da malha (mm)
    import open3d as o3d
    cena = o3d.t.geometry.RaycastingScene()
    cena.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(malha))
    d = cena.compute_distance(o3d.core.Tensor(xyz.astype(np.float32))).numpy()
    return dict(mediana_mm=float(np.median(d)), p95_mm=float(np.percentile(d, 95)))


def processar(arquivo, cfg, etapa):
    import open3d as o3d
    inicio = time.perf_counter()
    xyz = referencial(arquivo)
    print(f'{etapa}: {len(xyz)} pontos')
    malha, n_base = malha_fechada(xyz)
    destino = arquivo.parent / ('Malha_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    destino.mkdir(exist_ok=False)
    nome = f"{cfg['nome']}_{etapa.split('_')[1].lower()}"
    stl = reduzir(malha, MAX_TRI_STL)
    o3d.io.write_triangle_mesh(str(destino / f'{nome}.stl'), stl)
    leve = reduzir(malha, MAX_TRI_STEP)
    escrever_step(destino / f'{nome}.step', leve, nome)
    caixa = stl.get_axis_aligned_bounding_box()
    relatorio = dict(metodo='Malha final: Poisson com base plana, refeita por marching cubes; STL + STEP',
                     objeto=cfg['nome'], entrada=str(arquivo),
                     parametros=dict(profundidade=PROFUNDIDADE, grade_mm=GRADE_MM, suavizar=SUAVIZAR,
                                     base_faixa_mm=BASE_FAIXA_MM,
                                     base_passo_mm=BASE_PASSO_MM, max_tri_stl=MAX_TRI_STL,
                                     max_tri_step=MAX_TRI_STEP),
                     pontos=len(xyz), pontos_base=n_base,
                     stl=dict(triangulos=len(stl.triangles), fechada=fechada(stl),
                              volume_mm3=volume(stl)),
                     step=dict(faces=len(leve.triangles), fechada=fechada(leve)),
                     dimensoes_mm=dict(zip(('x', 'y', 'z'), caixa.get_extent().tolist())),
                     fidelidade_stl=fidelidade(stl, xyz), fidelidade_step=fidelidade(leve, xyz),
                     tempo_execucao_s=time.perf_counter() - inicio)
    texto = json.dumps(relatorio, indent=4, ensure_ascii=False)
    (destino / 'relatorio_malha.json').write_text(texto, encoding='utf-8')
    print(texto, '\nResultados:', destino)
    return destino, stl


def main():
    _, cfg = carregar_execucao()
    pasta = Path(cfg['resultado'])
    malhas = []
    for etapa in CADEIAS:
        try:
            malhas.append(processar(tratamento_recente(pasta, etapa), cfg, etapa))
        except FileNotFoundError as erro:
            print(erro)
    try:
        import open3d as o3d
    except ImportError:
        return
    for destino, stl in malhas:
        stl.compute_vertex_normals()
        o3d.visualization.draw_geometries([stl], window_name=destino.parent.name,
                                          mesh_show_back_face=True)


if __name__ == '__main__':
    main()
