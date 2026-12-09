
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from etapa_00 import carregar_execucao, selecionar_roi


LIMIAR = 30


def extrair_laser(on, off, roi):
    # 1. Subtracao do canal vermelho
    x0, y0, w, h = roi

    diferenca = cv2.subtract(on[:, :, 2], off[:, :, 2])
    recorte = diferenca[y0:y0+h, x0:x0+w].astype(float)

    mascara = recorte > LIMIAR
    linhas = np.arange(h)
    colunas = np.arange(w)
    picos = np.argmax(recorte, axis=1)

    # 2. Identificar segmento continuo de maior pico
    esquerda = np.where(
        (~mascara) & (colunas < picos[:, None]),
        colunas, -1
    ).max(axis=1)

    direita = np.where(
        (~mascara) & (colunas > picos[:, None]),
        colunas, w
    ).min(axis=1)

    segmento = (
        mascara
        & (colunas > esquerda[:, None])
        & (colunas < direita[:, None])
    )

    # 3. Centroide ponderado subpixel
    pesos = np.where(segmento, recorte, 0.0)
    soma = pesos.sum(axis=1)
    validas = soma > 0

    x = (pesos[validas] * colunas).sum(axis=1) / soma[validas]
    y = linhas[validas]

    return np.column_stack((x + x0, y + y0))


def triangular(pixels, cal):
    if not len(pixels):
        return np.empty((0, 3)), np.empty(0, dtype=bool)

    K = np.asarray(cal["camera"]["K"], dtype=float)
    dist = np.asarray(cal["camera"]["dist"], dtype=float)
    normal = np.asarray(cal["laser"]["normal"], dtype=float)

    # Corrigir distorcao e construir raios opticos
    xy = cv2.undistortPoints(
        pixels.reshape(-1, 1, 2), K, dist
    ).reshape(-1, 2)

    raios = np.column_stack((xy, np.ones(len(xy))))

    # Interseccao do raio com o plano laser
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cal["laser"]["d_mm"] / (raios @ normal)

    validos = np.isfinite(t) & (t > 0)

    return raios[validos] * t[validos, None], validos


def compensar_rotacao(pontos, angulo, cal):
    eixo = np.array(cal["eixo"]["direcao"], dtype=float)
    eixo /= np.linalg.norm(eixo)

    centro = np.array(cal["eixo"]["ponto"], dtype=float)

    R = cv2.Rodrigues(-np.deg2rad(angulo) * eixo)[0]

    return (pontos - centro) @ R.T + centro


def main():
    # 1. Carregar configuracao compartilhada
    cal, cfg = carregar_execucao()

    pasta = Path(cfg["pasta"])
    destino = Path(cfg["resultado"])
    passo = cfg["passo"]

    saida = destino / "laser_bruto.ply"

    if saida.exists():
        raise FileExistsError(saida)

    sentido = cal["eixo"]["sentido_mesa"]
    largura, altura = cal["camera"]["imagem"]

    fotos = sorted(pasta.glob("pos_*_on.jpg"))

    if not fotos:
        raise ValueError("Nenhuma fotografia ON encontrada.")

    # 2. Selecionar regiao do laser
    primeira = cv2.imread(str(fotos[0]))
    roi = selecionar_roi(primeira, "ROI do Laser")

    nuvens, cores, indices, coordenadas = [], [], [], []

    # 3. Processar cada par ON/OFF
    for i, foto in enumerate(fotos, 1):
        par = foto.with_name(foto.name.replace("_on.", "_off."))

        on = cv2.imread(str(foto))
        off = cv2.imread(str(par))

        if on is None or off is None:
            raise ValueError(f"Par invalido: {foto.name}")

        if on.shape != off.shape or on.shape[:2] != (altura, largura):
            raise ValueError("Resolucao invalida.")

        # Extrair e triangular a linha laser
        pixels = extrair_laser(on, off, roi)
        pontos, validos = triangular(pixels, cal)

        # Extrair as cores da fotografia OFF
        x, y = np.rint(pixels[validos]).astype(int).T
        rgb = off[y, x, ::-1] / 255.0

        # Compensar a rotacao da mesa
        indice = int(foto.stem.split("_")[1])
        angulo = indice * passo * sentido

        pontos = compensar_rotacao(pontos, angulo, cal)

        nuvens.append(pontos)
        cores.append(rgb)

        # Preservar a origem dos pontos
        indices.append(np.full(len(pontos), indice))
        coordenadas.append(pixels[validos])

        print(
            f"{i}/{len(fotos)} | {foto.name}: {len(pontos)} pontos",
            flush=True
        )

    # 4. Consolidar a nuvem bruta
    xyz = np.concatenate(nuvens)
    rgb = np.concatenate(cores)

    if not len(xyz):
        raise ValueError("Nenhum ponto reconstruido.")

    nuvem = o3d.geometry.PointCloud()
    nuvem.points = o3d.utility.Vector3dVector(xyz)
    nuvem.colors = o3d.utility.Vector3dVector(rgb)

    # 5. Salvar os resultados
    if not o3d.io.write_point_cloud(str(saida), nuvem):
        raise OSError("Falha ao salvar PLY.")

    np.savez_compressed(
        destino / "laser_dados.npz",
        xyz=xyz,
        rgb=rgb,
        indice=np.concatenate(indices),
        pixels=np.concatenate(coordenadas),
        roi=np.asarray(roi),
        limiar=LIMIAR
    )

    print("\n--- RESULTADO LASER ---")
    print("Total de pontos:", len(xyz))
    print("Dimensoes XYZ (mm):", np.ptp(xyz, axis=0))
    print("Arquivo:", saida)

    # 6. Visualizar
    o3d.visualization.draw_geometries(
        [nuvem], window_name="Laser bruto"
    )


if __name__ == "__main__":
    main()
