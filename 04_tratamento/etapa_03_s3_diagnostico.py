"""S3: diagnostico do desalinhamento interno e tratamento opcional, por decisao.

Entrada: o S2_Classico e o S2_Deep mais recentes (... -> S1_Final -> S2).
Sem CAD, a nuvem so pode ser comparada com ela mesma.
DIAGNOSTICO (sempre; so compara pontos da mesma face, normais concordantes):
1. Entre vistas: o laser e dividido em SETORES blocos pelo angulo da foto; mede-se
   a distancia ponto-a-plano de cada ponto ate o setor vizinho mais proximo.
2. Laser x casco: distancia com sinal do casco ate o laser (positivo = por fora).
   Um deslocamento rigido daria o mesmo sinal em toda a peca.
3. Teste rigido: ICP ponto-a-plano robusto do casco completo da Nuvem_0 para o
   laser. Se o ICP gira a peca sem baixar o erro, nao ha desalinhamento rigido.
TRATAMENTO (so se escolhido; o padrao e nao mexer):
  r - rigido: aplica a transformacao do ICP ao casco (recomendado so se o erro cair
      pelo menos GANHO_MIN).
  l - local: remove os pontos vermelhos (erro > LIMIAR_MM). Entre vistas sai o ponto
      visto de forma mais rasante pela camera; entre laser e casco sai o casco.
  a - ambos;  n - nenhum.
Os pontos criados no S2 acompanham o deslocamento do ponto medido mais proximo.
"""
import hashlib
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

# Parametros
CADEIAS = ('S2_Classico', 'S2_Deep')
DECISAO = None         # None: pergunta no terminal; 'n', 'r', 'l' ou 'a' roda sem perguntar
SETORES = 8            # blocos do laser (45 graus cada)
MIN_DELTA_GRAUS = 30   # par "distante": fotos com pelo menos esta diferenca de angulo
SOBREPOSICAO_MM = 2.0  # so conta quem tem vizinho de outro bloco ate aqui
MESMA_FACE = 0.7       # cos minimo entre normais (abaixo disso e a outra face)
LIMIAR_MM = 1.0        # erro acima disso = ponto vermelho
GANHO_MIN = 0.10       # rigido so e recomendado se o erro do ICP cair 10% ou mais
K_NORMAL = 20
K_ORIENTAR = 15
DIST_ICP_MM = 2.0


def s2_recente(pasta, etapa):
    # Nomes com data e hora: a ordem alfabetica e a ordem cronologica.
    candidatas = sorted(pasta.glob(f'Nuvem_0_*/*/S1_Final_*/{etapa}_*/s2_dados.npz'))
    if not candidatas:
        raise FileNotFoundError(f'Execute o {etapa} antes do S3.')
    return candidatas[-1]


def carregar(arquivo):
    """Nuvem do S2, mascaras de laser/casco medidos e foto de origem do laser."""
    with np.load(arquivo) as d:
        xyz, rgb, fonte, tipo = d['xyz'], d['rgb'], d['fonte'], d['tipo']
    with np.load(arquivo.parents[1] / 's1_final_dados.npz') as d:
        indice = d['indice_s1']  # posicao do ponto na Nuvem_0
    with np.load(arquivo.parents[3] / 'nuvem_0_dados.npz') as d:
        foto_n0 = d['indice_laser']
        casco_completo = d['xyz'][d['fonte'] == 1]
    medido = tipo == -1  # os pontos do S1 final vem primeiro e na mesma ordem
    laser, casco = medido & (fonte == 0), medido & (fonte == 1)
    foto = np.full(len(xyz), -1)
    foto[laser] = foto_n0[indice[fonte[medido] == 0]]
    return xyz, rgb, fonte, tipo, laser, casco, foto, casco_completo


def normais_para_fora(xyz):
    import open3d as o3d
    nuvem = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    nuvem.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(K_NORMAL))
    nuvem.orient_normals_consistent_tangent_plane(K_ORIENTAR)
    n = np.asarray(nuvem.normals)
    return -n if np.mean(np.sum(n * (xyz - xyz.mean(axis=0)), axis=1)) < 0 else n


def medir(xyz, laser, casco, foto, passo):
    """Erro por ponto (nan = sem vizinho da mesma face), par de cada ponto e resumo."""
    n = np.zeros_like(xyz)
    n[laser | casco] = normais_para_fora(xyz[laser | casco])
    erro, par = np.full(len(xyz), np.nan), np.full(len(xyz), -1)
    angulo = foto * passo
    setor = ((angulo + 180 / SETORES) % 360 // (360 / SETORES)).astype(int)
    L, H = np.flatnonzero(laser), np.flatnonzero(casco)
    distantes = []
    # 1. Entre vistas
    for k in range(SETORES):
        a, b = L[setor[L] == k], L[setor[L] != k]
        dist, viz = cKDTree(xyz[b]).query(xyz[a], distance_upper_bound=SOBREPOSICAO_MM)
        ok = np.isfinite(dist)
        a, j = a[ok], b[viz[ok]]
        face = np.sum(n[a] * n[j], axis=1) > MESMA_FACE
        a, j = a[face], j[face]
        erro[a] = np.abs(np.sum((xyz[a] - xyz[j]) * n[j], axis=1))
        par[a] = j
        delta = np.abs((angulo[j] - angulo[a] + 180) % 360 - 180)
        distantes.append(erro[a][delta >= MIN_DELTA_GRAUS])
    # 2. Laser x casco
    dist, viz = cKDTree(xyz[L]).query(xyz[H], distance_upper_bound=SOBREPOSICAO_MM)
    ok = np.isfinite(dist)
    h, j = H[ok], L[viz[ok]]
    face = np.sum(n[h] * n[j], axis=1) > MESMA_FACE
    h, j = h[face], j[face]
    sinal = np.sum((xyz[h] - xyz[j]) * n[j], axis=1)
    erro[h], par[h] = np.abs(sinal), j
    distantes = np.concatenate(distantes)
    ev, ec = erro[L][np.isfinite(erro[L])], np.abs(sinal)
    resumo = dict(
        entre_vistas=dict(comparados=len(ev), mediana_mm=float(np.median(ev)),
                          p90_mm=float(np.percentile(ev, 90)),
                          vermelhos=int((ev > LIMIAR_MM).sum()),
                          pares_distantes=len(distantes)),
        laser_x_casco=dict(comparados=len(h), mediana_com_sinal_mm=float(np.median(sinal)),
                           mediana_abs_mm=float(np.median(ec)),
                           p90_abs_mm=float(np.percentile(ec, 90)),
                           fracao_por_fora=float((sinal > 0).mean()),
                           vermelhos=int((ec > LIMIAR_MM).sum())))
    return erro, par, n, resumo


def teste_rigido(x_laser, n_laser, casco_completo):
    """ICP robusto casco -> laser: transformacao e quanto o erro cai."""
    import open3d as o3d
    reg = o3d.pipelines.registration
    alvo = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x_laser))
    alvo.normals = o3d.utility.Vector3dVector(n_laser)
    fonte = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(casco_completo))
    antes = reg.evaluate_registration(fonte, alvo, DIST_ICP_MM, np.eye(4))
    icp = reg.registration_icp(fonte, alvo, DIST_ICP_MM, np.eye(4),
                               reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=0.5)),
                               reg.ICPConvergenceCriteria(max_iteration=100))
    T = np.asarray(icp.transformation)
    cos = np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)
    ganho = 1 - icp.inlier_rmse / antes.inlier_rmse if antes.inlier_rmse > 0 else 0.0
    return T, dict(rotacao_graus=float(np.degrees(np.arccos(cos))),
                   deslocamento_medio_mm=float(np.linalg.norm(
                       casco_completo @ T[:3, :3].T + T[:3, 3] - casco_completo, axis=1).mean()),
                   rmse_antes_mm=antes.inlier_rmse, rmse_depois_mm=icp.inlier_rmse,
                   ganho=float(ganho), recomendado=bool(ganho >= GANHO_MIN))


def decidir(nome, resumo, rigido):
    v, c = resumo['entre_vistas']['vermelhos'], resumo['laser_x_casco']['vermelhos']
    sugestao = ('a' if v + c else 'r') if rigido['recomendado'] else ('l' if v + c else 'n')
    print(f'\n{nome}: {v} vermelhos entre vistas, {c} entre laser e casco; ICP reduz o erro '
          f'em {100 * rigido["ganho"]:.1f}% ({"recomendado" if rigido["recomendado"] else "nao recomendado"}).')
    print(f'Sugestao: {sugestao}')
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
        cam = centros_camera(cal, passo, foto[np.r_[i, j]])
        u = cam - xyz[np.r_[i, j]]
        incid = np.abs(np.sum(n[np.r_[i, j]] * u, axis=1)) / np.linalg.norm(u, axis=1)
        pior_i = incid[:len(i)] < incid[len(i):]
        sai[i[pior_i]] = True
        sai[j[~pior_i]] = True
    return sai


def processar(arquivo, cal, cfg):
    inicio = time.perf_counter()
    passo = float(cfg['passo'])
    xyz, rgb, fonte, tipo, laser, casco, foto, casco_completo = carregar(arquivo)
    medido = tipo == -1
    print(f'{arquivo.parent.name}: {laser.sum()} laser | {casco.sum()} casco')
    erro, par, n, antes = medir(xyz, laser, casco, foto, passo)
    T, rigido = teste_rigido(xyz[laser], n[laser], casco_completo)

    destino = arquivo.parent / ('S3_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    destino.mkdir(exist_ok=False)
    # Diagnostico: azul (0) a vermelho (>= LIMIAR_MM); cinza = sem comparacao;
    # branco = ponto criado no S2
    r = np.clip(np.nan_to_num(erro) / LIMIAR_MM, 0, 1)[:, None]
    cor = (1 - r) * [0.1, 0.3, 1.0] + r * [1.0, 0.1, 0.0]
    cor[np.isnan(erro)] = [0.6, 0.6, 0.6]
    cor[~medido] = [1.0, 1.0, 1.0]
    salvar_ply(destino / 's3_diagnostico.ply', xyz, cor)
    if DECISAO is None and sys.stdin.isatty():
        visualizar(destino / 's3_diagnostico.ply', f'{arquivo.parent.name} - diagnostico S3')
    decisao = decidir(arquivo.parent.name, antes, rigido)

    # Tratamento
    final, sai = xyz.copy(), np.zeros(len(xyz), bool)
    if decisao in ('r', 'a'):
        final[casco] = xyz[casco] @ T[:3, :3].T + T[:3, 3]
        final = seguir(xyz, final, medido)
    depois = antes
    if decisao != 'n':
        erro2, par2, n2, depois = medir(final, laser, casco, foto, passo)
        if decisao in ('l', 'a'):
            sai = remover_vermelhos(final, n2, erro2, par2, laser, casco, foto, cal, passo)
            _, _, _, depois = medir(final, laser & ~sai, casco & ~sai, foto, passo)
    fica = ~sai
    salvar_ply(destino / 'nuvem_s3.ply', final[fica], rgb[fica])
    desloc = np.linalg.norm(final - xyz, axis=1)
    np.savez_compressed(destino / 's3_dados.npz', xyz_s2=xyz, xyz=final, rgb=rgb, fonte=fonte,
                        tipo=tipo, removido=sai, erro_mm=erro, deslocamento_mm=desloc)
    relatorio = dict(metodo='S3: diagnostico de desalinhamento interno + tratamento por decisao',
                     objeto=cfg['nome'], entrada=str(arquivo),
                     entrada_sha256=hashlib.sha256(arquivo.read_bytes()).hexdigest(),
                     parametros=dict(setores=SETORES, min_delta_graus=MIN_DELTA_GRAUS,
                                     sobreposicao_mm=SOBREPOSICAO_MM, mesma_face=MESMA_FACE,
                                     limiar_mm=LIMIAR_MM, ganho_min=GANHO_MIN,
                                     k_normal=K_NORMAL, dist_icp_mm=DIST_ICP_MM),
                     diagnostico=antes, teste_rigido=rigido, decisao=decisao,
                     removidos=int(sai.sum()), deslocamento_medio_mm=float(desloc.mean()),
                     depois=depois, total_saida=int(fica.sum()),
                     tempo_execucao_s=time.perf_counter() - inicio)
    texto = json.dumps(relatorio, indent=4, ensure_ascii=False)
    (destino / 'relatorio_s3.json').write_text(texto, encoding='utf-8')
    print(texto, '\nResultados:', destino)
    return destino


def visualizar(path, titulo):
    try:
        import open3d as o3d
    except ImportError:
        return
    o3d.visualization.draw_geometries([o3d.io.read_point_cloud(str(path))], window_name=titulo)


def main():
    cal, cfg = carregar_execucao()
    pasta = Path(cfg['resultado'])
    destinos = []
    for etapa in CADEIAS:
        try:
            destinos.append(processar(s2_recente(pasta, etapa), cal, cfg))
        except FileNotFoundError as erro:
            print(erro)
    for destino in destinos:
        visualizar(destino / 'nuvem_s3.ply', f'{destino.parent.name} - nuvem S3')


if __name__ == '__main__':
    main()
