#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calibracao.py - calibracao do scanner 3D em 3 etapas

  1. CAMERA  tabuleiro A na mao, varias posicoes e inclinacoes   -> matriz K e distorcao
  2. LASER   tabuleiro B apoiado DENTRO da linha do laser          -> plano do laser
  3. EIXO    tabuleiro B preso na mesa; o motor gira sozinho       -> eixo de rotacao da mesa

Pastas (ao lado deste arquivo)
  calibracao.json   calibracao ATIVA
  imagens/          fotos da calibracao ativa (camera/, laser/, eixo/)
  historico/        calibracoes antigas, cada uma em AAAAMMDD-HHMMSS/ (json + imagens)
  _nova/            calibracao em andamento; so vira ativa se voce aprovar no fim
Quando uma calibracao vira ativa, uma copia do calibracao.json vai sozinha para
02_escaneamento/ e 03_nuvem_bruta/ (substitui a anterior).
Tabuleiros, camera, porta serial e giro da etapa 3: ../configuracao.json

Uso
  python calibracao.py               nova calibracao (3 etapas)
  python calibracao.py --conferir    recalcula a ativa a partir das imagens dela (nao grava nada)
  python calibracao.py --distribuir  copia de novo a ativa para 02_escaneamento e 03_nuvem_bruta

Teclas na janela: ESPACO foto | ENTER termina a etapa | Q sai
Requisitos: pip install numpy opencv-python pyserial
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
ATIVA, IMAGENS = AQUI / "calibracao.json", AQUI / "imagens"
HISTORICO, NOVA = AQUI / "historico", AQUI / "_nova"
DISTRIBUIR = [AQUI.parent / "02_escaneamento", AQUI.parent / "03_nuvem_bruta"]   # recebem uma copia da ativa

# ------------------------- ajustes do equipamento (../configuracao.json) -------------------------
CFG = json.loads((AQUI.parent / "configuracao.json").read_text(encoding="utf-8"))
CAMERA = CFG["camera_indice"]                    # indice da webcam
RESOLUCAO = tuple(CFG["resolucao"])              # a calibracao so vale nesta resolucao
PORTA = CFG["porta_serial"]                      # porta serial do ESP32
TAB_A, TAB_B = CFG["tabuleiro_A"], CFG["tabuleiro_B"]   # medidos com paquimetro (etapa 1 / etapas 2 e 3)
GIRO_MAX = CFG["calibracao_giro_max_graus"]      # etapa 3: a mesa vai de -GIRO_MAX a +GIRO_MAX...
PASSO = CFG["calibracao_passo_graus"]            # ...de PASSO em PASSO graus
ESPACO, ENTER, JANELA = 32, 13, "Calibracao"


# ================================ arquivos ================================
def le_imagem(arq):                     # imdecode/tofile funcionam com acento no caminho (Windows)
    return cv2.imdecode(np.fromfile(str(arq), np.uint8), cv2.IMREAD_COLOR)


def salva_imagem(arq, img):
    cv2.imencode(".png", img)[1].tofile(str(arq))


def para_json(x):
    if isinstance(x, dict):
        return {k: para_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [para_json(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x


def id_da(calib):                       # "2026-11-26 08:10:24" -> "20261126-081024"
    return calib.get("data", "sem-data").replace("-", "").replace(":", "").replace(" ", "-")


# ================================ tabuleiro ================================
def pontos_tabuleiro(tab):              # cantos do tabuleiro em mm, no plano Z = 0 do papel
    nx, ny = tab["cantos"]
    obj = np.zeros((nx * ny, 3), np.float32)
    obj[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * tab["quadrado_mm"]
    return obj


def acha_rapido(img, tab, larguras=(960, 1600, None)):
    """Procura o tabuleiro na imagem reduzida (rapido) e, se nao achar, em resolucoes maiores."""
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    w = cinza.shape[1]
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    for larg in dict.fromkeys(min(l or w, w) for l in larguras):
        s = larg / w
        red = cv2.resize(cinza, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else cinza
        ok, c = cv2.findChessboardCorners(red, tuple(tab["cantos"]), flags)
        if ok:
            return c.reshape(-1, 2) / s
    return None


def acha_tabuleiro(img, tab):
    """Cantos com precisao subpixel, sempre na mesma ordem (canto 0 encostado num quadrado PRETO)."""
    c = acha_rapido(img, tab)
    if c is None:
        return None
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    nx, ny = tab["cantos"]
    lado_px = np.median(np.linalg.norm(np.diff(c.reshape(-1, nx, 2), axis=1), axis=2))
    jan = int(np.clip(lado_px * 0.3, 4, 25))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.005)
    c = cv2.cornerSubPix(cinza, c.reshape(-1, 1, 2).astype(np.float32), (jan, jan), (-1, -1), crit)
    c = c.reshape(-1, 2)
    # ordem: olha o tom logo fora do canto 0 e do ultimo canto; o do canto 0 tem que ser o mais escuro
    H, _ = cv2.findHomography(pontos_tabuleiro(tab)[:, :2], c)
    if H is not None:
        q = tab["quadrado_mm"]
        fora = np.float32([[-q / 2, -q / 2], [(nx - 0.5) * q, (ny - 0.5) * q]]).reshape(-1, 1, 2)
        borr = cv2.GaussianBlur(cinza, (5, 5), 0)
        tons = [float(borr[int(np.clip(y, 0, borr.shape[0] - 1)), int(np.clip(x, 0, borr.shape[1] - 1))])
                for x, y in cv2.perspectiveTransform(fora, H).reshape(-1, 2)]
        if tons[0] > tons[1]:
            c = c[::-1].copy()
    return c


def pose(obj, c, K, dist):
    """Rotacao R e translacao t do tabuleiro no referencial da camera (mm) e erro de reprojecao (px)."""
    ok, rvec, tvec = cv2.solvePnP(obj, c.astype(np.float64), K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None, np.inf
    proj = cv2.projectPoints(obj, rvec, tvec, K, dist)[0].reshape(-1, 2)
    erro = float(np.sqrt(np.mean(np.sum((proj - c) ** 2, axis=1))))
    return cv2.Rodrigues(rvec)[0], tvec.reshape(3), erro


# ============================ etapa 1: camera ============================
def calcula_camera(pasta):
    obj = pontos_tabuleiro(TAB_A)
    fotos = sorted(pasta.glob("camera_*.png"))
    cantos, tam = [], None
    for a in fotos:
        img = le_imagem(a)
        tam = (img.shape[1], img.shape[0])
        c = acha_tabuleiro(img, TAB_A)
        if c is not None:
            cantos.append(c.reshape(-1, 1, 2).astype(np.float32))
    print(f"  camera: tabuleiro achado em {len(cantos)}/{len(fotos)} fotos")
    if len(cantos) < 6:
        raise SystemExit("Fotos da camera insuficientes (minimo 6 com o tabuleiro).")
    usadas = cantos
    for rodada in range(2):             # 2a rodada: tira fotos com erro > 2x a mediana (se houver > 12)
        rms, K, dist, rv, tv = cv2.calibrateCamera([obj] * len(usadas), usadas, tam, None, None)
        erros = np.array([np.sqrt(np.mean(np.sum((cv2.projectPoints(obj, r, t, K, dist)[0] - im) ** 2, axis=2)))
                          for im, r, t in zip(usadas, rv, tv)])
        corte = max(2.0 * np.median(erros), 1.0)
        if rodada == 1 or len(usadas) <= 12 or not (erros > corte).any():
            break
        usadas = [im for im, e in zip(usadas, erros) if e <= corte]
    # inclinacao de cada foto em relacao a camera: sem fotos inclinadas a distancia focal fica mal definida
    incl = [np.degrees(np.arccos(abs(cv2.Rodrigues(r)[0][2, 2]))) for r in rv]
    return {"K": K, "dist": dist.ravel(), "rms_px": float(rms), "imagem": list(tam),
            "n_imagens": len(usadas), "descartadas": len(cantos) - len(usadas),
            "inclinacao_max_graus": float(max(incl))}


# ============================ etapa 2: laser ============================
def linha_laser(off, on, mascara, limiar=25.0, meia=6):
    """Centro da linha vermelha em cada linha da imagem (media ponderada = subpixel)."""
    d = on.astype(np.int16) - off.astype(np.int16)                     # so o que o laser acendeu
    s = d[:, :, 2].astype(np.float32) - 0.5 * np.maximum(d[:, :, 1], d[:, :, 0]).astype(np.float32)
    s = cv2.GaussianBlur(np.clip(s, 0, None), (5, 5), 0)                # "vermelho menos o resto"
    s[~mascara] = 0
    w = s.shape[1]
    linhas = np.where(mascara.any(axis=1))[0]
    if len(linhas) == 0:
        return np.zeros(0), np.zeros(0)
    S = s[linhas]
    j = S.argmax(axis=1)                                               # pixel mais forte de cada linha
    i = np.arange(len(linhas))
    pico = S[i, j]
    cols = np.clip(j[:, None] + np.arange(-meia, meia + 1)[None, :], 0, w - 1)
    pesos = np.clip(S[i[:, None], cols] - 0.5 * pico[:, None], 0, None)
    u = (cols * pesos).sum(1) / np.maximum(pesos.sum(1), 1e-6)
    us, vs = u[pico >= limiar], linhas[pico >= limiar].astype(float)
    if len(us) >= 7:                                                   # tira pontos fora da mediana local
        viz = np.lib.stride_tricks.sliding_window_view(np.pad(us, 3, mode="edge"), 7)
        bom = np.abs(us - np.median(viz, axis=1)) <= max(4.0, 10.0 * w / 2560)
        us, vs = us[bom], vs[bom]
    return us, vs


def mascara_papel(shape, R, t, K, dist):
    """Regiao do papel do tabuleiro B na imagem (quadrados + margem + faixas brancas)."""
    nx, ny = TAB_B["cantos"]
    q, m, f = TAB_B["quadrado_mm"], TAB_B["margem_mm"], TAB_B["faixa_mm"]
    x0, x1, y0, y1 = -q - m + 2, nx * q + m - 2, -q - m - f + 2, ny * q + m + f - 2
    canto = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], np.float64)
    uv = cv2.projectPoints(canto, cv2.Rodrigues(R)[0], t, K, dist)[0].reshape(-1, 2)
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(uv).astype(np.int32)], 1)
    return mask.astype(bool)


def ajusta_plano(P, tol=0.6, iters=400):
    """RANSAC (pontos a menos de tol mm) + refinamento por SVD. Plano: normal . X = d_mm."""
    rng = np.random.default_rng(0)
    amostra = P[rng.choice(len(P), min(len(P), 5000), replace=False)]
    tri = rng.integers(0, len(amostra), size=(iters, 3))
    a, b, c = amostra[tri[:, 0]], amostra[tri[:, 1]], amostra[tri[:, 2]]
    nn = np.cross(b - a, c - a)
    nr = np.linalg.norm(nn, axis=1)
    nn, a = nn[nr > 1e-6] / nr[nr > 1e-6, None], a[nr > 1e-6]
    dd = (nn * a).sum(1)
    melhor = (np.abs(amostra @ nn.T - dd[None, :]) < tol).sum(0).argmax()
    dentro = np.abs(P @ nn[melhor] - dd[melhor]) < tol
    for volta in range(3):                                             # 3 ajustes, 2 trocas de pontos
        m = P[dentro].mean(0)
        n = np.linalg.svd(P[dentro] - m)[2][2]
        d = float(n @ m)
        if volta < 2:
            dentro = np.abs(P @ n - d) < tol
    if d < 0:
        n, d = -n, -d
    res = P[dentro] @ n - d
    return n, d, float(np.sqrt(np.mean(res ** 2))), int(dentro.sum())


def calcula_laser(pasta, K, dist):
    obj = pontos_tabuleiro(TAB_B)
    pontos, normais = [], []
    offs = sorted(pasta.glob("pose_*_off.png"))
    for a in offs:
        off, on = le_imagem(a), le_imagem(a.with_name(a.name.replace("_off", "_on")))
        c = acha_tabuleiro(off, TAB_B)
        R, t, err = pose(obj, c, K, dist) if c is not None else (None, None, np.inf)
        if R is None or err > 3.0:
            print(f"  laser: {a.name} descartada (tabuleiro nao achado ou pose ruim)")
            continue
        c_on = acha_tabuleiro(on, TAB_B)          # o tabuleiro mexeu entre a foto apagada e a acesa?
        if c_on is not None and min(np.abs(c_on - c).max(), np.abs(c_on[::-1] - c).max()) > 2.0:
            print(f"  laser: {a.name} descartada (tabuleiro mexeu entre as duas fotos)")
            continue
        us, vs = linha_laser(off, on, mascara_papel(off.shape, R, t, K, dist))
        if len(us) < 20:
            print(f"  laser: {a.name} descartada (linha do laser nao apareceu no tabuleiro)")
            continue
        raio = cv2.undistortPoints(np.stack([us, vs], 1).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        raio = np.column_stack([raio, np.ones(len(raio))])              # direcao de cada pixel
        n = R[:, 2]                                                    # normal do papel
        pontos.append(raio * ((n @ t) / (raio @ n))[:, None])          # raio x plano do papel (mm)
        normais.append(n)
    print(f"  laser: {len(pontos)}/{len(offs)} poses aproveitadas")
    if len(pontos) < 2:
        raise SystemExit("Poses do laser insuficientes (minimo 2 aproveitadas).")
    n, d, rms, n_pts = ajusta_plano(np.concatenate(pontos))
    N = np.array(normais)
    variacao = float(np.degrees(np.arccos(np.clip(np.abs(N @ N.T), -1, 1))).max())
    return {"normal": n, "d_mm": d, "rms_mm": rms, "n_pontos": n_pts, "n_poses": len(pontos),
            "variacao_inclinacao_graus": variacao}


# ============================ etapa 3: eixo ============================
def calcula_eixo(pasta, K, dist):
    """Cada par de fotos da uma rotacao do tabuleiro; o eixo comum a todas e o eixo da mesa."""
    obj = pontos_tabuleiro(TAB_B)
    fotos = sorted(pasta.glob("mesa_*.png"))                           # em ordem de angulo da mesa
    poses = []
    for a in fotos:
        c = acha_tabuleiro(le_imagem(a), TAB_B)
        R, t, err = pose(obj, c, K, dist) if c is not None else (None, None, np.inf)
        if R is not None and err < 2.0:
            poses.append((R, t))
    print(f"  eixo: {len(poses)}/{len(fotos)} fotos aproveitadas")
    if len(poses) < 3:
        raise SystemExit("Fotos do eixo insuficientes (minimo 3 com o tabuleiro).")
    Rs, ts = [p[0] for p in poses], [p[1] for p in poses]
    eixos, pesos, A, b = [], [], [], []
    for i in range(len(poses)):
        for j in range(i + 1, len(poses)):
            Rr = Rs[j] @ Rs[i].T                                       # rotacao da foto i para a j
            rv = cv2.Rodrigues(Rr)[0].ravel()
            ang = np.linalg.norm(rv)
            if ang < np.radians(8):                                    # pares muito proximos: imprecisos
                continue
            ax = rv / ang
            if eixos and ax @ eixos[0] < 0:
                ax = -ax
            eixos.append(ax)
            pesos.append(np.sin(min(ang, np.pi / 2)))
            A.append(np.eye(3) - Rr)                                   # ponto c do eixo: (I - Rr) c = tj - Rr ti
            b.append(ts[j] - Rr @ ts[i])
    if len(eixos) < 3:
        raise SystemExit("Giro insuficiente para achar o eixo.")
    a = np.average(np.array(eixos), axis=0, weights=pesos)
    a /= np.linalg.norm(a)
    tm = np.mean(ts, axis=0)
    A = np.vstack(A + [10 * a[None, :]])                               # fixa o ponto na altura media
    b = np.concatenate(b + [10 * np.array([a @ tm])])
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    if a @ (-c) < 0:                                                   # eixo apontando para cima (lado da camera)
        a = -a
    nm = np.array([R[:, 2] * np.sign(R[:, 2] @ a) for R in Rs]).mean(0)
    incl = float(np.degrees(np.arccos(np.clip(abs(nm @ a) / np.linalg.norm(nm), -1, 1))))
    # residuo: cada ponto do tabuleiro deve manter raio e altura em relacao ao eixo
    rh = []
    for R, t in poses:
        P = np.array([[0, 0, 0], [60, 0, 0], [0, 40, 0], [60, 40, 0]], float) @ R.T + t - c
        h = P @ a
        rh.append(np.concatenate([np.linalg.norm(P - np.outer(h, a), axis=1), h]))
    rh = np.array(rh)
    rms = float(np.sqrt(np.mean((rh - rh.mean(0)) ** 2)))
    angs = [0.0] + [float(np.degrees(np.linalg.norm(rv)) * np.sign(rv @ a))
                    for rv in (cv2.Rodrigues(R @ Rs[0].T)[0].ravel() for R in Rs[1:])]
    passos = (np.diff(angs) + 180) % 360 - 180
    sentido = int(np.sign(np.median(passos))) if len(passos) else 1
    deitado = incl < 5.0
    if deitado:
        c = c - TAB_B["espessura_mm"] * a                              # do papel para o tampo da mesa
    return {"direcao": a, "ponto": c, "rms_mm": rms, "inclinacao_mesa_graus": incl,
            "tabuleiro_deitado": deitado, "n_imagens": len(poses),
            "varredura_graus": float(np.sum(np.abs(passos))),
            "sentido_capturas": sentido, "sentido_mesa": sentido}      # fotos em ordem de angulo


# ============================ calculo e resumo ============================
def calcula(pasta_imagens):
    print("Calculando...")
    cam = calcula_camera(pasta_imagens / "camera")
    K, dist = np.array(cam["K"]), np.array(cam["dist"])
    return para_json({"camera": cam, "imagem": cam["imagem"],
                      "laser": calcula_laser(pasta_imagens / "laser", K, dist),
                      "eixo": calcula_eixo(pasta_imagens / "eixo", K, dist),
                      "data": time.strftime("%Y-%m-%d %H:%M:%S")})


def resumo(c):
    cam, la, ei = c["camera"], c["laser"], c["eixo"]
    laser_x_eixo = float(np.degrees(np.arcsin(abs(np.dot(la["normal"], ei["direcao"])))))
    print(f"\nCAMERA  erro de reprojecao {cam['rms_px']:.3f} px | {cam['n_imagens']} fotos "
          f"({cam['descartadas']} descartadas)")
    print(f"LASER   residuo do plano {la['rms_mm']:.3f} mm | {la['n_pontos']} pontos em {la['n_poses']} poses | "
          f"inclinacoes variaram {la.get('variacao_inclinacao_graus', float('nan')):.0f} graus")
    print(f"EIXO    residuo {ei['rms_mm']:.3f} mm | {ei['n_imagens']} fotos cobrindo {ei['varredura_graus']:.0f} graus")
    print(f"LASER x EIXO  {laser_x_eixo:.1f} graus (o plano do laser deve ser quase paralelo ao eixo)")
    avisos = [(cam["rms_px"] >= 1.0, "erro da camera >= 1 px: refaca com o tabuleiro mais parado"),
              (cam.get("inclinacao_max_graus", 99) < 18, "fotos da camera sem inclinacao (> 18 graus): refaca a etapa 1"),
              (la["n_poses"] < 4, "menos de 4 poses do laser"),
              (la.get("variacao_inclinacao_graus", 99) < 15, "poses do laser com inclinacoes parecidas (< 15 graus)"),
              (la["rms_mm"] >= 1.0, "residuo do plano do laser >= 1 mm"),
              (ei["n_imagens"] < 6 or ei["varredura_graus"] < 60, "eixo com menos de 6 fotos ou 60 graus"),
              (laser_x_eixo > 5.0, "plano do laser inclinado > 5 graus em relacao ao eixo: refaca a etapa 2")]
    for ruim, txt in avisos:
        if ruim:
            print(f"  ATENCAO: {txt}")


def conferir():
    """Recalcula a calibracao ativa a partir das imagens dela e mostra a diferenca. Nao grava nada."""
    ativa, nova = json.loads(ATIVA.read_text(encoding="utf-8")), calcula(IMAGENS)
    resumo(nova)
    print("\nDiferenca para o calibracao.json ativo (maior diferenca em cada item):")
    for etapa, chave in [("camera", "K"), ("camera", "dist"), ("laser", "normal"), ("laser", "d_mm"),
                         ("eixo", "direcao"), ("eixo", "ponto")]:
        dif = np.abs(np.array(nova[etapa][chave]) - np.array(ativa[etapa][chave])).max()
        print(f"  {etapa}.{chave:<8} {dif:.6g}")
    if "correcao" in ativa:
        print("  (a ativa tem um bloco 'correcao': o plano do laser foi corrigido a mao, por isso pode diferir)")


# ============================ captura (webcam + ESP32) ============================
def abre_camera():
    cap = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUCAO[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUCAO[1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    f = None
    for _ in range(3):
        ok, f = cap.read()
        if ok:
            break
    if f is None or (f.shape[1], f.shape[0]) != RESOLUCAO:
        raise SystemExit(f"A camera {CAMERA} nao entregou {RESOLUCAO[0]}x{RESOLUCAO[1]}. "
                         "Troque CAMERA no topo do arquivo (0, 1, 2...).")
    return cap


def foto_nova(cap):                     # joga fora quadros velhos do buffer da webcam
    for _ in range(4):
        cap.grab()
    return cap.read()[1]


class Esp32:
    """Comandos do firmware_mesa: L1/L0 laser, G<graus> gira (responde 'OK G' quando parou)."""

    def __init__(self):
        import serial
        self.s = serial.Serial(PORTA, 115200, timeout=0.2)
        time.sleep(2.0)                 # o ESP32 reinicia quando a serial abre
        self.envia("?", "PRONTO", 3)

    def envia(self, cmd, resposta, limite_s):
        self.s.reset_input_buffer()
        self.s.write((cmd + "\n").encode("ascii"))
        fim = time.time() + limite_s
        while time.time() < fim:
            if self.s.readline().decode("ascii", "ignore").startswith(resposta):
                return
            cv2.waitKey(1)              # mantem a janela viva enquanto espera
        raise SystemExit(f"O ESP32 nao respondeu a '{cmd}'. Confira cabo USB, fonte 12 V e firmware_mesa.")

    def laser(self, aceso):
        self.envia("L1" if aceso else "L0", "OK L", 2)
        time.sleep(0.4)                 # o laser estabiliza

    def gira(self, graus):
        self.envia(f"G{graus:.4f}", "OK G", 60)


def mostra(img, texto, verdes=(), amarelos=()):
    """Mostra a imagem pela metade, com pontos e uma linha de texto. Devolve a tecla apertada."""
    vis = cv2.resize(img, None, fx=0.5, fy=0.5)
    for pts, cor in ((verdes, (0, 200, 0)), (amarelos, (0, 255, 255))):
        for x, y in pts:
            cv2.circle(vis, (int(x / 2), int(y / 2)), 3, cor, -1)
    linhas = texto.split("\n")
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 12 + 26 * len(linhas)), (0, 0, 0), -1)
    for i, linha in enumerate(linhas):
        cv2.putText(vis, linha, (10, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(JANELA, vis)
    return cv2.waitKey(15) & 0xFF


def captura_camera(cap, pasta):
    """Tabuleiro A na mao, a ~20-30 cm. Foto automatica quando ele fica parado num lugar novo.
    Pontos verdes = cantos ja fotografados: cubra a imagem toda, inclusive bordas, com inclinacoes."""
    fotos, anterior, parado = [], None, 0
    while True:
        f = cap.read()[1]
        c = acha_rapido(f, TAB_A, (960, 1600))
        mexeu = np.linalg.norm(c - anterior, axis=1).mean() if c is not None and anterior is not None else 99
        parado = parado + 1 if mexeu < 2 else 0                        # px por quadro
        anterior = c
        lugar_novo = c is not None and all(np.abs(c - x).mean() > 40 for x in fotos)
        k = mostra(f, f"1/3 CAMERA | fotos: {len(fotos)} (min 10) | ESPACO forca foto | ENTER termina | Q sai\n"
                      "Mude lugar E inclinacao (~30 graus) e segure parado: a foto sai sozinha",
                   [p for x in fotos for p in x], c if c is not None else ())
        if (parado >= 6 and lugar_novo) or (k == ESPACO and c is not None):
            salva_imagem(pasta / f"camera_{len(fotos):02d}.png", f)
            fotos.append(c)
            parado = 0
        if k == ENTER and len(fotos) >= 10:
            return True
        if k in (ord("q"), ord("Q"), 27):
            return False


def captura_laser(cap, esp, pasta):
    """Tabuleiro B apoiado e PARADO dentro da linha do laser. ESPACO = foto apagada + foto acesa.
    Faca 4+ poses mudando inclinacao (>15 graus) e distancia da camera."""
    esp.laser(True)
    n = 0
    while True:
        f = cap.read()[1]
        c = acha_rapido(f, TAB_B, (960, 1600))
        k = mostra(f, f"2/3 LASER | poses: {n} (min 4) | ESPACO fotografa | ENTER termina | Q sai",
                   amarelos=c if c is not None else ())
        if k == ESPACO and c is not None:
            esp.laser(False)
            off = foto_nova(cap)
            esp.laser(True)
            on = foto_nova(cap)
            salva_imagem(pasta / f"pose_{n:02d}_off.png", off)
            salva_imagem(pasta / f"pose_{n:02d}_on.png", on)
            n += 1
        if k == ENTER and n >= 4:
            return True
        if k in (ord("q"), ord("Q"), 27):
            return False


def captura_eixo(cap, esp, pasta):
    """Tabuleiro B preso FIRME na mesa, inclinado para a camera (~30-45 graus), laser apagado.
    Depois do ESPACO o motor vai de -GIRO_MAX a +GIRO_MAX e fotografa cada posicao. Nao toque na mesa."""
    esp.laser(False)
    while True:
        f = cap.read()[1]
        c = acha_rapido(f, TAB_B, (960, 1600))
        k = mostra(f, "3/3 EIXO | tabuleiro preso na mesa | ESPACO comeca o giro | Q sai",
                   amarelos=c if c is not None else ())
        if k == ESPACO and c is not None:
            break
        if k in (ord("q"), ord("Q"), 27):
            return False
    angulos, pos = list(range(-GIRO_MAX, GIRO_MAX + 1, PASSO)), 0
    for i, ang in enumerate(angulos):
        esp.gira(ang - pos)
        pos = ang
        time.sleep(0.5)                 # a mesa para de vibrar
        f = foto_nova(cap)
        salva_imagem(pasta / f"mesa_{i:02d}.png", f)
        mostra(f, f"3/3 EIXO | mesa em {ang:+d} graus | foto {i + 1}/{len(angulos)}")
    esp.gira(-pos)                      # volta para o inicio
    (pasta / "angulos.json").write_text(json.dumps(
        {"passo_graus": PASSO, "fotos": [{"arquivo": f"mesa_{i:02d}.png", "angulo_mesa_graus": a}
                                         for i, a in enumerate(angulos)]}, indent=2), encoding="utf-8")
    return True


# ============================ versoes: ativa -> historico ============================
def promove():
    """A ativa (json + imagens) vai para historico/<data dela>; a _nova vira a ativa."""
    if ATIVA.exists():
        destino = HISTORICO / id_da(json.loads(ATIVA.read_text(encoding="utf-8")))
        destino.mkdir(parents=True)
        shutil.move(str(ATIVA), str(destino / "calibracao.json"))
        if IMAGENS.exists():
            shutil.move(str(IMAGENS), str(destino / "imagens"))
        print(f"A calibracao anterior foi guardada em historico/{destino.name}")
    shutil.move(str(NOVA / "calibracao.json"), str(ATIVA))
    shutil.move(str(NOVA / "imagens"), str(IMAGENS))
    NOVA.rmdir()
    print("NOVA CALIBRACAO ATIVA: calibracao.json")
    distribui()


def distribui():
    """Copia a calibracao ativa para as pastas que a usam (substitui a copia anterior)."""
    if not ATIVA.exists():
        raise SystemExit("Ainda nao ha calibracao ativa (01_calibracao/calibracao.json).")
    for pasta in DISTRIBUIR:
        if pasta.is_dir():
            shutil.copy2(str(ATIVA), str(pasta / "calibracao.json"))
            print(f"  copia atualizada: {pasta.name}/calibracao.json")


def guarda_nova(prefixo):               # nada e apagado: a _nova vai para o historico com um rotulo
    destino = HISTORICO / f"{prefixo}_{time.strftime('%Y%m%d-%H%M%S')}"
    HISTORICO.mkdir(exist_ok=True)
    shutil.move(str(NOVA), str(destino))
    print(f"Guardada em historico/{destino.name}")


def main():
    if "--conferir" in sys.argv:
        return conferir()
    if "--distribuir" in sys.argv:
        return distribui()
    if NOVA.exists():
        print("Havia uma calibracao incompleta em _nova.")
        guarda_nova("incompleta")
    for etapa in ("camera", "laser", "eixo"):
        (NOVA / "imagens" / etapa).mkdir(parents=True)

    cap, esp = abre_camera(), Esp32()
    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
    try:
        ok = (captura_camera(cap, NOVA / "imagens" / "camera")
              and captura_laser(cap, esp, NOVA / "imagens" / "laser")
              and captura_eixo(cap, esp, NOVA / "imagens" / "eixo"))
    finally:
        esp.laser(False)
        cap.release()
        cv2.destroyAllWindows()
    if not ok:
        print("Calibracao interrompida. A calibracao ativa NAO mudou (fotos ficam em _nova).")
        return

    calib = calcula(NOVA / "imagens")
    (NOVA / "calibracao.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")
    resumo(calib)
    if input("\nUsar esta calibracao como ATIVA? [s/N] ").strip().lower().startswith("s"):
        promove()
    else:
        guarda_nova("recusada")
        print("A calibracao ativa NAO mudou.")


if __name__ == "__main__":
    main()
