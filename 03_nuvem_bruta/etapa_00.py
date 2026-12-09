"""Configuração central da aquisição e da fusão bruta."""
import hashlib
import json
import math
import re
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
EXECUCAO = BASE / 'execucao.json'
RESULTADOS = BASE / 'Resultados'


def ler_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gravar_json(path, dados):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(dados, indent=4, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def validar_calibracao(cal):
    K = np.asarray(cal['camera']['K'], float)
    dist = np.asarray(cal['camera']['dist'], float)
    imagem = np.asarray(cal['camera']['imagem'], int)
    eixo = np.asarray(cal['eixo']['direcao'], float)
    centro = np.asarray(cal['eixo']['ponto'], float)
    normal = np.asarray(cal['laser']['normal'], float)
    if K.shape != (3, 3) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError('Matriz da camera invalida.')
    if imagem.shape != (2,) or np.any(imagem <= 0) or dist.size not in (4, 5, 8, 12, 14):
        raise ValueError('Parametros da imagem invalidos.')
    for a in (eixo, centro, normal):
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError('Geometria da calibracao invalida.')
    if not np.isfinite(K).all() or not np.isfinite(dist).all():
        raise ValueError('Calibracao nao finita.')
    if np.linalg.norm(eixo) == 0 or np.linalg.norm(normal) == 0:
        raise ValueError('Eixo ou normal nulos.')
    if cal['eixo']['sentido_mesa'] not in (-1, 1):
        raise ValueError('Sentido da mesa invalido.')
    if not math.isfinite(float(cal['laser']['d_mm'])):
        raise ValueError('Plano laser invalido.')


def carregar_execucao():
    cfg = ler_json(EXECUCAO)
    path = Path(cfg['resultado']) / 'calibracao.json'
    if not path.is_file():
        raise FileNotFoundError(f'Calibracao arquivada ausente: {path}')
    if sha256(path) != cfg['calibracao_sha256']:
        raise ValueError('Calibracao diferente da configuracao original.')
    cal = ler_json(path)
    validar_calibracao(cal)
    return cal, cfg


def selecionar_roi(imagem, titulo='ROI'):
    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(titulo, 1280, 720)
    try:
        roi = cv2.selectROI(titulo, imagem, True, False)
    finally:
        cv2.destroyAllWindows()
    if min(roi[2:]) <= 0:
        raise ValueError('ROI vazia.')
    return tuple(map(int, roi))


def numero(texto, opcional=False, padrao=None):
    while True:
        s = input(texto).strip().replace(',', '.')
        if not s and opcional:
            return padrao
        try:
            v = float(s)
            if math.isfinite(v) and v > 0:
                return v
        except ValueError:
            pass
        print('Informe um numero positivo em milimetros ou graus.')


def dimensoes():
    D = numero('Maior dimensao aproximada do objeto (mm): ')
    medidas = {}
    for nome in ('altura', 'largura', 'profundidade'):
        medidas[nome] = numero(f'{nome.capitalize()} (mm, Enter se desconhecida): ', True)
    if any(v is not None and v > D for v in medidas.values()):
        D = max([D] + [v for v in medidas.values() if v is not None])
        print('Dimensao caracteristica atualizada para', D, 'mm.')
    return {'dimensao_caracteristica_mm': D, 'dimensoes_objeto_mm': medidas}


def nome_seguro(texto):
    s = input(texto).strip()
    if not s or s in ('.', '..') or re.search(r'[<>:"/\\|?*\x00-\x1f]', s) or s.endswith(('.', ' ')):
        raise ValueError('Nome de pasta invalido.')
    return s


def validar_pares(pasta, passo, cal):
    pares = {'on': {}, 'off': {}}
    for f in pasta.iterdir():
        m = re.fullmatch(r'pos_(\d+)_(on|off)\.jpg', f.name, re.I)
        if m and f.is_file():
            i, tipo = int(m[1]), m[2].lower()
            if i in pares[tipo]:
                raise ValueError('Indice duplicado na captura.')
            pares[tipo][i] = f
    if not pares['on'] or pares['on'].keys() != pares['off'].keys():
        raise ValueError('Pares ON/OFF ausentes ou incompletos.')
    ids = sorted(pares['on'])
    if ids != list(range(len(ids))):
        raise ValueError('Indices devem ser consecutivos a partir de zero.')
    if not math.isclose(len(ids) * passo, 360, abs_tol=1e-5):
        raise ValueError('Quantidade de pares e passo nao completam 360 graus.')
    for tipo in pares:
        for i in ids:
            f = pares[tipo][i]
            # As etapas 01 e 02 esperam este padrao de nome.
            if f.name != f'pos_{i:03d}_{tipo}.jpg':
                raise ValueError(f'Nome de captura incompativel: {f.name}')
    for tipo in pares:
        img = cv2.imread(str(pares[tipo][ids[0]]))
        if img is None or img.shape[1::-1] != tuple(cal['camera']['imagem']):
            raise ValueError('Resolucao de captura incompativel com calibracao.')
    return len(ids)


def ativar(cfg):
    p = Path(cfg['resultado']) / 'execucao.json'
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if p.exists():
        shutil.copy2(p, p.with_name(f'execucao_backup_{stamp}.json'))
    gravar_json(p, cfg)
    gravar_json(EXECUCAO, cfg)
    print('Configuracao ativa:', cfg['resultado'])


def main():
    print('1 - Novo objeto/versao\n2 - Atualizar dimensoes da execucao ativa\n3 - Selecionar resultado existente')
    opcao = input('Opcao: ').strip()
    if opcao in ('2', '3'):
        if opcao == '2':
            _, cfg = carregar_execucao()
        else:
            nome = nome_seguro('Nome do objeto: ')
            versao = nome_seguro('Versao: ')
            pasta = RESULTADOS / nome / versao
            cfg = ler_json(pasta / 'execucao.json')
            cfg['resultado'] = str(pasta)
            path = pasta / 'calibracao.json'
            if sha256(path) != cfg['calibracao_sha256']:
                raise ValueError('Calibracao arquivada divergente.')
            validar_calibracao(ler_json(path))
        cfg.update(dimensoes())
        ativar(cfg)
        return
    if opcao != '1':
        raise ValueError('Opcao invalida.')
    pasta = Path(input('Pasta das capturas: ').strip().lstrip('& ').strip('"\'')).expanduser().resolve()
    if not pasta.is_dir():
        raise FileNotFoundError(pasta)
    nome = nome_seguro('Nome do objeto: ')
    versao = nome_seguro('Versao: ')
    passo = numero('Passo angular (graus): ')
    medidas = dimensoes()
    candidatos = [BASE / 'calibracao.json', BASE.parent / 'calibracao.json']
    origem = next((p for p in candidatos if p.is_file()), None)
    if origem is None:
        origem = Path(input('Caminho da calibracao.json: ').strip().strip('"\''))
    cal = ler_json(origem)
    validar_calibracao(cal)
    n = validar_pares(pasta, passo, cal)
    destino = RESULTADOS / nome / versao
    destino.mkdir(parents=True, exist_ok=False)
    shutil.copy2(origem, destino / 'calibracao.json')
    cfg = dict(pasta=str(pasta), nome=nome, versao=versao, passo=passo,
               resultado=str(destino), calibracao_sha256=sha256(destino / 'calibracao.json'),
               pares=n, **medidas)
    ativar(cfg)
    print('Pares ON/OFF:', n)


if __name__ == '__main__':
    main()
