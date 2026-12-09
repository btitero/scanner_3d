"""Etapa 00 do tratamento: escolhe QUAL nuvem bruta vai ser tratada.

Uso (dentro desta pasta):
  python etapa_00.py "..\\03_nuvem_bruta\\Resultados\\Suzanne\\V1"
  python etapa_00.py                 (pergunta o caminho; vale caminho completo ou relativo)

O caminho e a pasta de UMA versao criada pela 03_nuvem_bruta (etapas 00 a 03). Ela precisa ter:
  execucao.json, calibracao.json, visual_hull_volume.npz e Nuvem_0_*/nuvem_0_dados.npz
A escolha fica gravada no execucao.json DESTA pasta; as etapas 01 a 04 leem daqui.
Os resultados continuam sendo gravados como antes, dentro da Nuvem_0 da versao escolhida:
  Nuvem_0_.../S1_Classico_.../S1_Final_.../S2_Classico_.../S3_.../S3_Tratamento_.../Malha_...
Esta etapa nao altera nada na pasta da nuvem bruta.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
EXECUCAO = BASE / 'execucao.json'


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
    # Igual a validar_calibracao da etapa_00 da nuvem bruta.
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
    """Mesma interface da etapa_00 da nuvem bruta: devolve (calibracao, configuracao)."""
    if not EXECUCAO.is_file():
        raise FileNotFoundError('Escolha a nuvem antes:  python etapa_00.py "<pasta da versao>"')
    cfg = ler_json(EXECUCAO)
    path = Path(cfg['resultado']) / 'calibracao.json'
    if not path.is_file():
        raise FileNotFoundError(f'Calibracao arquivada ausente: {path}')
    if sha256(path) != cfg['calibracao_sha256']:
        raise ValueError('Calibracao diferente da configuracao original.')
    cal = ler_json(path)
    validar_calibracao(cal)
    return cal, cfg


def salvar_ply(path, xyz, rgb):
    # Igual a salvar_ply da etapa_03 da nuvem bruta (PLY binario: xyz double + cor uchar).
    arr = np.empty(len(xyz), dtype=[('xyz', '<f8', (3,)), ('rgb', 'u1', (3,))])
    arr['xyz'] = xyz
    arr['rgb'] = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    with Path(path).open('wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty double x\n'
                 'property double y\nproperty double z\nproperty uchar red\nproperty uchar green\n'
                 'property uchar blue\nend_header\n').encode('ascii'))
        arr.tofile(f)


def escolher(texto):
    pasta = Path(texto.strip().lstrip('& ').strip('"\'')).expanduser().resolve()
    if not pasta.is_dir():
        raise FileNotFoundError(f'Pasta nao encontrada: {pasta}')
    faltam = [n for n in ('execucao.json', 'calibracao.json', 'visual_hull_volume.npz') if not (pasta / n).is_file()]
    if faltam:
        raise FileNotFoundError(f'Esta pasta nao e uma versao da nuvem bruta (faltam: {", ".join(faltam)}).')
    nuvens = sorted(pasta.glob('Nuvem_0_*/nuvem_0_dados.npz'))
    if not nuvens:
        raise FileNotFoundError('Nenhuma Nuvem_0 nesta versao: rode a etapa_03 da nuvem bruta antes.')
    cfg = ler_json(pasta / 'execucao.json')
    faltam = [k for k in ('nome', 'passo', 'calibracao_sha256') if k not in cfg]
    if faltam:
        raise ValueError(f'execucao.json da versao sem: {", ".join(faltam)}')
    if sha256(pasta / 'calibracao.json') != cfg['calibracao_sha256']:
        raise ValueError('calibracao.json da versao difere da registrada no execucao.json dela.')
    validar_calibracao(ler_json(pasta / 'calibracao.json'))
    cfg['resultado'] = str(pasta)      # o execucao.json da versao pode guardar um caminho antigo
    gravar_json(EXECUCAO, cfg)

    nuvem = nuvens[-1].parent          # as etapas 01-04 sempre usam a Nuvem_0 mais recente
    print('Nuvem escolhida para o tratamento')
    print(f'  objeto: {cfg["nome"]} | versao: {cfg.get("versao", pasta.name)} | passo: {cfg["passo"]} graus')
    print(f'  pasta : {pasta}')
    print(f'  Nuvem_0 usada: {nuvem.name}' + (f'  (a mais recente de {len(nuvens)})' if len(nuvens) > 1 else ''))
    for cadeia in ('S1_Classico', 'S1_Deep'):
        n = len(list(nuvem.glob(f'{cadeia}_*')))
        print(f'  {cadeia}: {n} resultado(s) anterior(es)' if n else f'  {cadeia}: nenhum ainda')
    print(f'Gravado em {EXECUCAO.name}. Proximo passo: python etapa_01_s1_classico.py')


if __name__ == '__main__':
    escolher(sys.argv[1] if len(sys.argv) > 1 else input('Caminho da versao (...\\Resultados\\<objeto>\\<versao>): '))
