#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
captura.py - captura da varredura (ESP32 + mesa giratoria + laser + webcam), ja calibrado.

Varredura
  1. pede para RETIRAR o objeto e fotografa so o fundo (fundo.jpg, laser apagado)
  2. pede para COLOCAR o objeto no centro (linha amarela = eixo da mesa)
  3. em cada posicao: apaga o laser e fotografa, acende e fotografa, gira o passo
  4. volta a mesa para o inicio e grava metadados.json

Uso (no prompt de comando, dentro desta pasta)
  python captura.py suzanne                varredura de 2 em 2 graus (180 posicoes)
  python captura.py suzanne --passo 1      de 1 em 1 grau (360 posicoes); o passo tem que dividir 360
  python captura.py --teste 360            volta completa com laser aceso e imagem ao vivo
  python captura.py --teste motor          gira 10 graus e confere quanto girou (--graus 5 muda)
  python captura.py --teste laser          foto apagada + acesa, mostra a linha achada e salva em testes/
  --exposicao -6                           fixa a exposicao da webcam (padrao: a atual)

Pastas: capturas/<nome>_<AAAAMMDD-HHMMSS>/  fundo.jpg, pos_000_off.jpg, pos_000_on.jpg, ..., metadados.json
                                            (formato que a 03_nuvem_bruta le)
        testes/                             fotos dos testes, com data e hora no nome
Precisa de calibracao.json nesta pasta: a 01_calibracao copia sozinha quando uma calibracao vira ativa.
Camera e porta serial: ../configuracao.json
Requisitos: pip install numpy opencv-python pyserial
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
ARQ_CALIB = AQUI / "calibracao.json"            # copia colocada aqui pela 01_calibracao

# ------------------------- ajustes do equipamento (../configuracao.json) -------------------------
CFG = json.loads((AQUI.parent / "configuracao.json").read_text(encoding="utf-8"))
CAMERA = CFG["camera_indice"]    # indice da webcam (o mesmo da calibracao)
PORTA = CFG["porta_serial"]      # porta serial do ESP32
QUALIDADE_JPG = 95               # .jpg com qualidade 95 (as etapas da 03_nuvem_bruta leem .jpg)
ESPERA_GIRO_S = 0.3              # a mesa para de vibrar depois de girar
CAPTURAS, TESTES = AQUI / "capturas", AQUI / "testes"
ENTER, JANELA = 13, "Escaneamento"


def salva_imagem(arq, img):             # tofile funciona com acento no caminho (Windows)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, QUALIDADE_JPG])[1].tofile(str(arq))


def agora():
    return time.strftime("%Y%m%d-%H%M%S")


# ============================ ESP32 (firmware mesa_giratoria) ============================
class Esp32:
    """Comandos: ? teste | L1/L0 laser | G <graus> gira (responde 'OK G <angulo>' quando parou)
    | A angulo atual | Z zera o angulo."""

    def __init__(self):
        import serial
        try:
            self.s = serial.Serial(PORTA, 115200, timeout=0.05)
        except Exception as e:
            raise SystemExit(f"Nao abri a {PORTA} ({e}). Feche o Monitor Serial do Arduino e confira a porta.")
        time.sleep(2.0)                 # o ESP32 reinicia quando a serial abre
        self.versao = self.comando("?", "PRONTO")
        if not self.versao:
            raise SystemExit(f"O ESP32 nao respondeu na {PORTA}. O firmware mesa_giratoria foi gravado?")
        self.laser(False)               # comeca com o laser apagado (estado conhecido)
        self.ang = self.angulo()        # angulo acumulado da mesa, segundo o ESP32
        print(f"ESP32: {self.versao}")

    def comando(self, txt, resposta, limite_s=3.0, tentativas=1, ao_esperar=None):
        for _ in range(tentativas):
            self.s.reset_input_buffer()
            self.s.write((txt + "\n").encode("ascii"))
            fim = time.time() + limite_s
            while time.time() < fim:
                ln = self.s.readline().decode("ascii", "ignore").strip()
                if ln.startswith(resposta):
                    return ln
                ao_esperar() if ao_esperar else cv2.waitKey(1)     # mantem a janela viva
        return None

    def laser(self, aceso):             # pode repetir sem problema: tenta ate 3 vezes
        if not self.comando("L1" if aceso else "L0", "OK L", tentativas=3):
            raise SystemExit("O ESP32 nao respondeu ao laser. Confira o cabo USB e a fonte.")
        self.aceso = aceso

    def angulo(self):
        r = self.comando("A", "OK A", tentativas=3)
        return float(r.split()[2]) if r else None

    def zera(self):
        if not self.comando("Z", "OK Z", tentativas=3):
            raise SystemExit("O ESP32 nao respondeu ao Z (zerar o angulo).")
        self.ang = 0.0

    def gira(self, graus, ao_esperar=None):
        """Gira e devolve o angulo acumulado que o ESP32 informa."""
        r = self.comando(f"G {graus:.4f}", "OK G", 15 + 0.15 * abs(graus), ao_esperar=ao_esperar)
        if r:
            self.ang = float(r.split()[2])
            return self.ang
        depois = self.angulo()          # a resposta pode ter se perdido: pergunta onde a mesa esta
        if self.ang is not None and depois is not None and abs(depois - self.ang - graus) < 0.5:
            print(f"AVISO: resposta do giro perdida; a mesa esta em {depois:.3f} graus (recuperado).")
            self.ang = depois
            return depois
        raise SystemExit("A mesa nao confirmou o giro. Teste com: python captura.py --teste motor "
                         "(se o ESP32 reiniciou: fonte 12 V do motor e GND comum).")


# ============================ webcam ============================
def abre_camera(resolucao, exposicao=None):
    cap = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolucao[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolucao[1])
    f = None
    for _ in range(3):
        ok, f = cap.read()
        if ok:
            break
    if f is None or (f.shape[1], f.shape[0]) != tuple(resolucao):
        raise SystemExit(f"A camera {CAMERA} nao entregou {resolucao[0]}x{resolucao[1]} (resolucao da "
                         "calibracao). Troque CAMERA no topo do arquivo.")
    try:                                # foco, cor e exposicao fixos: a foto acesa e a apagada tem que ser iguais
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        exp = exposicao if exposicao is not None else cap.get(cv2.CAP_PROP_EXPOSURE)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)                  # 0.25 = manual (DirectShow)
        if exp != 0:
            cap.set(cv2.CAP_PROP_EXPOSURE, exp)
    except cv2.error:
        pass
    return cap


def le(cap):
    ok, f = cap.read()
    if not ok:
        raise SystemExit("A webcam parou de enviar imagens.")
    return f


def foto_estavel(cap, antes=None):
    """Foto NOVA e PARADA depois de acender/apagar o laser. A webcam guarda quadros velhos e um quadro
    pode pegar o laser no meio da troca (o miolo da linha some). Espera a imagem (1) ficar diferente
    da de antes da troca e (2) ficar igual em duas fotos seguidas. Devolve (foto, estabilizou)."""
    def reduz(f):
        return cv2.resize(f, (f.shape[1] // 4, f.shape[0] // 4), interpolation=cv2.INTER_AREA).mean(axis=2)

    def diferenca(a, b):                # so os pixels que MAIS mudaram; lampada piscando nao conta
        d = a - b
        d -= np.median(d, axis=1, keepdims=True)
        return float(np.percentile(np.abs(d), 99.9))

    t0, ref, anterior = time.time(), (None if antes is None else reduz(antes)), None
    while True:
        f = le(cap)
        p, dt = reduz(f), time.time() - t0
        if dt >= 0.2 and anterior is not None and (ref is None or diferenca(p, ref) > 20) \
                and diferenca(p, anterior) < 6:
            return f, True
        if dt > 3.0:
            return f, False
        anterior = p


def par_laser(cap, esp):
    """(foto apagada, foto acesa, as duas estabilizaram?)"""
    antes = le(cap) if esp.aceso else None           # laser aceso: a foto apagada tem que ser diferente desta
    esp.laser(False)
    off, ok1 = foto_estavel(cap, antes)
    esp.laser(True)
    on, ok2 = foto_estavel(cap, off)
    return off, on, ok1 and ok2


# ============================ tela ============================
def linha_do_eixo(calib):
    """Eixo da mesa projetado na imagem (onde centralizar o objeto)."""
    if not calib:
        return None
    K, dist = np.array(calib["camera"]["K"]), np.array(calib["camera"]["dist"])
    a, c = np.array(calib["eixo"]["direcao"]), np.array(calib["eixo"]["ponto"])
    P = c + np.linspace(-130, 100, 40)[:, None] * a
    return cv2.projectPoints(P, np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)


def mostra(img, texto, eixo=None, pontos=()):
    """Imagem pela metade + eixo (amarelo) + pontos (verde) + texto. Devolve a tecla apertada."""
    vis = cv2.resize(img, None, fx=0.5, fy=0.5)
    if eixo is not None:
        cv2.polylines(vis, [np.round(eixo / 2).astype(np.int32)], False, (0, 220, 255), 2, cv2.LINE_AA)
    for x, y in pontos:
        cv2.circle(vis, (int(x / 2), int(y / 2)), 2, (0, 255, 0), -1)
    linhas = texto.split("\n")
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 12 + 26 * len(linhas)), (0, 0, 0), -1)
    for i, t in enumerate(linhas):
        cv2.putText(vis, t, (10, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(JANELA, vis)
    return cv2.waitKey(15) & 0xFF


def espera_enter(cap, texto, eixo):     # imagem ao vivo ate ENTER (True) ou Q (False)
    while True:
        k = mostra(le(cap), texto + "\nENTER continua | Q sai", eixo)
        if k == ENTER:
            return True
        if k in (ord("q"), ord("Q"), 27):
            return False


# ============================ linha do laser ============================
# MESMA deteccao do Escaneamento/processar.py (mapa_laser, centro_linhas, linha_estreita), sem a mascara
# da mesa: o teste mostra os mesmos pontos que o processamento vai achar.
def mapa_laser(off, on):
    """Quanto o laser acrescentou em cada pixel. Usa o maior entre 'vermelho subiu' e 'brilho subiu'
    (superficie vermelha fica rosada/branca), tira o nivel de cada linha e da nota maxima ao miolo
    estourado (branco), para o centro nao cair nas bordas da linha."""
    d = on.astype(np.int16) - off.astype(np.int16)
    dp = np.clip(d, 0, None).astype(np.float32)
    s = np.maximum(dp[:, :, 2] - 0.5 * np.maximum(dp[:, :, 1], dp[:, :, 0]), dp.mean(axis=2))
    s -= np.median(s, axis=1, keepdims=True)
    np.clip(s, 0, None, out=s)
    s[(on.min(axis=2) >= 240) & (d.sum(axis=2) >= 30)] = 255.0
    return cv2.GaussianBlur(s, (5, 5), 0)


def centro_linhas(S, limiar, w_img):
    """Centro do laser em cada linha: pico + centro de massa da faixa acima de metade do pico."""
    n, w = S.shape
    S = cv2.morphologyEx(np.ascontiguousarray(S, np.float32), cv2.MORPH_CLOSE,
                         np.ones((1, 2 * int(round(30 * w_img / 2560)) + 1), np.uint8))  # tapa miolo sumido
    sig = max(1.5, 6.0 * w_img / 2560)
    Sm = cv2.GaussianBlur(S, (2 * int(round(3 * sig)) + 1, 1), sig, sigmaY=0)
    j = Sm.argmax(axis=1)
    m = Sm[np.arange(n), j]
    col = np.arange(w)[None, :]
    abaixo = Sm < 0.5 * m[:, None]
    esq = np.where(abaixo & (col < j[:, None]), col, -1).max(axis=1) + 1
    dir_ = np.where(abaixo & (col > j[:, None]), col, w).min(axis=1) - 1
    pesos = np.where((col >= esq[:, None]) & (col <= dir_[:, None]), Sm - 0.5 * m[:, None], 0.0)
    u = (col * pesos).sum(1) / np.maximum(pesos.sum(1), 1e-6)
    return u, S.max(axis=1) >= limiar, (dir_ - esq + 1).astype(float)


def linha_estreita(us, vs, larg, w_img, max_px=80.0):
    """Descarta faixas largas demais (plastico translucido brilhando por dentro nao e a linha)."""
    n = len(us)
    if n < 3:
        return np.ones(n, bool)
    i = np.arange(n)
    a, b = np.clip(i - 8, 0, n - 1), np.clip(i + 8, 0, n - 1)
    inclin = (us[b] - us[a]) / np.maximum(vs[b] - vs[a], 1.0)
    return larg / np.sqrt(1.0 + inclin ** 2) <= max_px * w_img / 2560


def linha_laser(off, on, limiar=20):
    s = mapa_laser(off, on)
    u, ok, larg = centro_linhas(s, limiar, s.shape[1])
    us, vs = u[ok], np.arange(s.shape[0])[ok].astype(float)
    bom = linha_estreita(us, vs, larg[ok], s.shape[1])
    return us[bom], vs[bom]


# ============================ testes ============================
def teste_motor(esp, graus):
    a0, t0 = esp.ang or 0.0, time.time()
    a1 = esp.gira(graus)
    print(f"MOTOR OK: pedi {graus:g} graus, a mesa girou {a1 - a0:.3f} graus em {time.time() - t0:.1f} s.\n"
          "(o firmware anda de 0,225 em 0,225 grau: 200 passos x micropasso 8; a sobra entra no proximo giro)")


def teste_360(cap, esp, eixo):
    esp.laser(True)
    t0 = time.time()
    esp.gira(360, ao_esperar=lambda: mostra(le(cap), "TESTE 360: veja se a linha do laser pega o objeto em "
                                            "todas as posicoes\nObjeto no centro gira no lugar (linha amarela)", eixo))
    esp.laser(False)
    print(f"TESTE 360: volta completa em {time.time() - t0:.0f} s.")


def teste_laser(cap, esp, eixo):
    off, on, estavel = par_laser(cap, esp)
    esp.laser(False)
    us, vs = linha_laser(off, on)
    nome = f"laser_{agora()}"
    TESTES.mkdir(exist_ok=True)
    marcada = on.copy()
    for u, v in zip(us.astype(int), vs.astype(int)):
        cv2.circle(marcada, (u, v), 2, (0, 255, 0), -1)
    salva_imagem(TESTES / f"{nome}_off.jpg", off)
    salva_imagem(TESTES / f"{nome}_on.jpg", on)
    salva_imagem(TESTES / f"{nome}_linha.jpg", marcada)
    msg = f"TESTE LASER: linha achada em {len(us)} de {on.shape[0]} linhas da imagem"
    if not estavel:
        msg += " | imagem NAO estabilizou (algo mexendo ou luz piscando)"
    if len(us) and (off[vs.astype(int), np.clip(us.astype(int), 0, off.shape[1] - 1)].min(axis=1) >= 240).mean() > 0.2:
        msg += " | objeto estourado mesmo sem laser: diminua a exposicao (--exposicao)"
    print(msg + f"\nFotos em testes/{nome}_off.jpg, _on.jpg e _linha.jpg (verde = linha achada)")
    mostra(marcada, msg + "\nVerde = linha achada | qualquer tecla fecha", eixo)
    cv2.waitKey(0)


# ============================ varredura ============================
def escanear(cap, esp, nome, passo, calib, eixo):
    esp.laser(True)
    if not espera_enter(cap, "1/2 RETIRE o objeto da mesa: vou fotografar so o FUNDO", eixo):
        return
    pasta = CAPTURAS / f"{nome}_{agora()}"
    pasta.mkdir(parents=True)
    esp.laser(False)
    fundo, _ = foto_estavel(cap, le(cap))
    salva_imagem(pasta / "fundo.jpg", fundo)        # a etapa_02 (visual hull) usa este fundo sem laser
    esp.laser(True)                                 # laser aceso para ver a linha ao posicionar o objeto
    if not espera_enter(cap, "2/2 COLOQUE o objeto no centro da mesa (linha amarela = eixo)", eixo):
        print(f"Interrompido: so o fundo foi salvo em {pasta}")
        return

    n = int(round(360.0 / passo))
    esp.zera()                                       # angulo da mesa = 0 na primeira foto
    fotos, angulo, instaveis, interrompido, t0 = [], 0.0, 0, False, time.time()
    for i in range(n):
        if i > 0:
            angulo = esp.gira(passo)
            time.sleep(ESPERA_GIRO_S)
        off, on, estavel = par_laser(cap, esp)
        instaveis += not estavel
        a_off, a_on = f"pos_{i:03d}_off.jpg", f"pos_{i:03d}_on.jpg"
        salva_imagem(pasta / a_off, off)
        salva_imagem(pasta / a_on, on)
        fotos.append({"off": a_off, "on": a_on, "angulo": round(angulo, 4)})
        resta = (time.time() - t0) / (i + 1) * (n - i - 1)
        k = mostra(on, f"ESCANEANDO {i + 1}/{n} | mesa em {angulo:.2f} graus | falta ~{resta / 60:.1f} min\n"
                       "Nao mexa em nada | Q interrompe (o que ja foi capturado fica salvo)", eixo)
        if k in (ord("q"), ord("Q"), 27):
            interrompido = True
            break
    esp.laser(False)
    if not interrompido:
        esp.gira(360.0 - angulo)                    # completa a volta: mesa no ponto de partida

    info = {"nome": nome, "passo_graus": passo, "n_posicoes": n, "sentido": 1,
            "data": time.strftime("%Y-%m-%d %H:%M:%S"), "firmware": esp.versao,
            "camera": {"indice": CAMERA, "exposicao": cap.get(cv2.CAP_PROP_EXPOSURE)},
            "calibracao": {"arquivo": str(ARQ_CALIB), "data": calib.get("data")} if calib else None,
            "fundo": "fundo.jpg",
            "fotos": fotos, "fotos_instaveis": instaveis, "interrompido": interrompido}
    (pasta / "metadados.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nCaptura {'INTERROMPIDA' if interrompido else 'concluida'}: {len(fotos)} posicoes em {pasta} "
          f"({(time.time() - t0) / 60:.1f} min)")
    if instaveis:
        print(f"AVISO: em {instaveis} posicoes a imagem nao estabilizou (algo mexendo ou luz piscando).")


def main():
    ap = argparse.ArgumentParser(description="Captura da varredura 3D (ja calibrado).")
    ap.add_argument("nome", nargs="?", help="nome do objeto (vira o nome da pasta)")
    ap.add_argument("--passo", type=float, default=2.0, help="graus entre fotos (padrao 2 = 180 posicoes)")
    ap.add_argument("--teste", choices=["360", "motor", "laser"])
    ap.add_argument("--graus", type=float, default=10.0, help="giro do --teste motor (padrao 10)")
    ap.add_argument("--exposicao", type=float, help="exposicao fixa da webcam (ex.: -6)")
    args = ap.parse_args()
    if not args.nome and not args.teste:
        ap.error("diga o nome do objeto (python captura.py caneca) ou um --teste")
    n = 360.0 / args.passo if args.passo > 0 else 0
    if not (1 <= n <= 3600 and abs(n - round(n)) < 1e-6):
        ap.error("--passo tem que dividir 360 graus (ex.: 0.5, 1, 2, 3, 4, 5, 10): a 03_nuvem_bruta exige a volta completa")

    esp = Esp32()
    if args.teste == "motor":
        return teste_motor(esp, args.graus)
    calib = json.loads(ARQ_CALIB.read_text(encoding="utf-8")) if ARQ_CALIB.exists() else None
    if not calib:
        print(f"AVISO: sem {ARQ_CALIB.name} nesta pasta (rode a 01_calibracao): sem linha do eixo e sem conferir a resolucao.")
    cap = abre_camera(calib["camera"]["imagem"] if calib else (2560, 1440), args.exposicao)
    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
    eixo = linha_do_eixo(calib)
    try:
        if args.teste == "360":
            teste_360(cap, esp, eixo)
        elif args.teste == "laser":
            teste_laser(cap, esp, eixo)
        else:
            escanear(cap, esp, args.nome, args.passo, calib, eixo)
    finally:
        try:
            esp.laser(False)
        except SystemExit:
            pass
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
