"""Etapa 02: Visual Hull bruto, independente da nuvem do laser.

Entrada: fotos pos_*_off.jpg, fundo.jpg e calibracao da etapa_00.
Saida: ocupacao, nuvem de fronteira (compatibilidade) e nuvem subvoxel.
Nenhum ponto 3D e filtrado, suavizado, preenchido ou fundido apos a geracao.
Unidades: mm. Referencial: camera na posicao angular zero (convencao da etapa antiga).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion

BLOCO = 30_000
MAX_VOXELS = 12_000_000
DISTANTE = 50.0


@dataclass(frozen=True)
class Calibracao:
    K: np.ndarray
    dist: np.ndarray
    centro: np.ndarray
    eixo: np.ndarray
    sentido: int
    imagem: tuple[int, int]

    @classmethod
    def carregar(cls, cal: dict) -> Calibracao:
        camera, eixo = cal['camera'], cal['eixo']
        k = np.asarray(camera['K'], dtype=np.float64)
        d = np.asarray(camera['dist'], dtype=np.float64)
        c = np.asarray(eixo['ponto'], dtype=np.float64).reshape(3)
        a = np.asarray(eixo['direcao'], dtype=np.float64).reshape(3)
        if not all(np.isfinite(x).all() for x in (k, d, c, a)):
            raise ValueError('Calibracao nao finita.')
        if k.shape != (3, 3) or min(k[0, 0], k[1, 1]) <= 0 or np.linalg.norm(a) == 0:
            raise ValueError('Calibracao invalida.')
        sentido = int(eixo['sentido_mesa'])
        if sentido not in (-1, 1):
            raise ValueError('Sentido da mesa deve ser -1 ou +1.')
        imagem = tuple(int(v) for v in camera['imagem'])
        if len(imagem) != 2 or min(imagem) < 2:
            raise ValueError('Dimensoes de imagem invalidas.')
        return cls(k, d, c, a / np.linalg.norm(a), sentido, imagem)

    def transformacao(self, angulo: float) -> tuple[np.ndarray, np.ndarray]:
        r = np.deg2rad(angulo * self.sentido) * self.eixo
        R = cv2.Rodrigues(r)[0]
        return r, self.centro - R @ self.centro


@dataclass(frozen=True)
class Vista:
    nome: str
    angulo: float
    mapa: np.ndarray
    mascara: np.ndarray
    r: np.ndarray
    t: np.ndarray


@dataclass(frozen=True)
class Grade:
    origem: np.ndarray
    h: float
    dim: tuple[int, int, int]

    @classmethod
    def dos_limites(cls, lo: np.ndarray, hi: np.ndarray, h: float) -> Grade:
        origem = np.floor(lo / h) * h
        dim = tuple(int(x) for x in np.ceil((hi - origem) / h).astype(int) + 1)
        if math.prod(dim) > MAX_VOXELS:
            raise ValueError(f'Grade {dim}: {math.prod(dim):,} voxels. Aumente --voxel ou reduza volume de busca.')
        return cls(origem, h, dim)

    @property
    def total(self) -> int:
        return math.prod(self.dim)

    def pontos(self, ids: np.ndarray) -> np.ndarray:
        return self.origem + np.column_stack(np.unravel_index(ids, self.dim)) * self.h


def ler_imagem(p: Path, tamanho: tuple[int, int]) -> np.ndarray:
    img = cv2.imread(str(p))
    if img is None or img.shape[1::-1] != tamanho:
        raise ValueError(f'Imagem ausente/incompativel: {p}; esperado {tamanho}.')
    return img


def salvar_imagem(p: Path, img: np.ndarray) -> None:
    if not cv2.imwrite(str(p), img):
        raise OSError(f'Falha ao salvar {p}')


def textura_fundo(fundo: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(fundo, cv2.COLOR_BGR2GRAY).astype(np.float32)
    media = cv2.blur(g, (9, 9))
    desvio = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - media**2, 0))
    return cv2.dilate(desvio, np.ones((9, 9), np.uint8))


def segmentar(img: np.ndarray, fundo: np.ndarray, roi: np.ndarray, textura: np.ndarray,
              limiar: float, remover_sombra: bool, fechar_px: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Histerese cromatica e limiar espacial. Sem preencher buracos da silhueta."""
    a = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    b = cv2.GaussianBlur(fundo, (3, 3), 0).astype(np.float32)
    delta = a - b
    estavel = (~roi) & (np.abs(delta).max(2) < 20)
    if estavel.sum() < 100:
        estavel = roi & (np.abs(delta).max(2) < 20)
    ajuste = np.median(delta[estavel], axis=0) if estavel.sum() >= 100 else np.zeros(3)
    d = np.abs(delta - ajuste).max(2)
    fraco = (d > limiar + 2 * textura) & roi
    forte = (d > limiar + 12 + 4 * textura) & roi
    sombra = np.zeros_like(roi)
    if remover_sombra:
        sa, sb = a.sum(2) + 3, b.sum(2) + 3
        razao = sa / sb
        croma = np.abs(a / sa[..., None] - b / sb[..., None]).max(2)
        sombra = (razao > .30) & (razao < .82) & (croma < .02) & fraco
        fraco &= ~sombra
        forte &= ~sombra
    n, rotulos = cv2.connectedComponents(fraco.astype(np.uint8), connectivity=8)
    manter = np.zeros(n, bool)
    manter[np.unique(rotulos[forte])] = True
    manter[0] = False
    original = manter[rotulos]
    mascara = original.copy()
    if fechar_px:
        lado = 2 * fechar_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lado, lado))
        mascara = cv2.morphologyEx(mascara.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool) & roi
    return original, mascara, {'ajuste_bgr': ajuste.tolist(), 'pixels_sombra': int(sombra.sum())}


def distancia_sinal(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    dentro = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    fora = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return np.where(mask, dentro - .5, .5 - fora).astype(np.float32)


def projecao_distancia(pontos: np.ndarray, vista: Vista, cal: Calibracao) -> np.ndarray:
    """Distancia de imagem com sinal, aproximadamente em mm (nao SDF 3D exata)."""
    uv = cv2.projectPoints(np.ascontiguousarray(pontos, dtype=np.float64), vista.r, vista.t, cal.K, cal.dist)[0].reshape(-1, 2)
    R = cv2.Rodrigues(vista.r)[0]
    z = pontos @ R[2] + vista.t[2]
    u, v = uv.T
    h, w = vista.mapa.shape
    ok = np.isfinite(uv).all(1) & (z > 1) & (u >= 0) & (v >= 0) & (u <= w-1) & (v <= h-1)
    out = np.full(len(pontos), np.nan, np.float32)
    if ok.any():
        x, y = np.minimum(u[ok], w-1.000001), np.minimum(v[ok], h-1.000001)
        i, j = x.astype(int), y.astype(int)
        dx, dy = x-i, y-j
        m = vista.mapa
        d = ((1-dx)*(1-dy)*m[j, i] + dx*(1-dy)*m[j, i+1]
             + (1-dx)*dy*m[j+1, i] + dx*dy*m[j+1, i+1])
        out[ok] = d * z[ok] / ((cal.K[0, 0] + cal.K[1, 1]) / 2)
    return out


def campo(pontos: np.ndarray, vistas: list[Vista], cal: Calibracao, max_erros: int,
          min_vistas: int, faixa: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """k-esima menor distancia; descarta cedo apenas pontos longe do contorno.

    Fora da imagem = sem evidencia. Exige cobertura minima. Contagens dos pontos
    eliminados cedo sao parciais; para a superficie ocupada sao completas.
    """
    n, k = len(pontos), max_erros + 1
    melhores = np.full((n, k), np.inf, np.float32)
    vistos = np.zeros(n, np.uint16)
    erros = np.zeros(n, np.uint16)
    ativos = np.arange(n)
    resultado = np.full(n, -faixa, np.float32)
    for inicio in range(0, len(vistas), 8):
        if not len(ativos):
            break
        lote = vistas[inicio:inicio+8]
        ds = np.column_stack([projecao_distancia(pontos[ativos], v, cal) for v in lote])
        validos = np.isfinite(ds)
        vistos[ativos] += validos.sum(1).astype(np.uint16)
        erros[ativos] += (validos & (ds < 0)).sum(1).astype(np.uint16)
        ds[~validos] = np.inf
        todos = np.concatenate((melhores[ativos], ds), axis=1)
        menores = np.partition(todos, k-1, axis=1)[:, :k]
        melhores[ativos] = menores
        ativos = ativos[np.max(menores, axis=1) >= -faixa]
    if len(ativos):
        d = np.max(melhores[ativos], axis=1)
        d = np.where(vistos[ativos] >= min_vistas, d, -faixa)
        resultado[ativos] = np.clip(d, -faixa, DISTANTE)
    return resultado, erros, vistos


def calcular_grade(grade: Grade, vistas: list[Vista], cal: Calibracao, max_erros: int,
                   min_vistas: int, altura_dir: np.ndarray, raio: float, z_min: float,
                   z_max: float, faixa: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = np.full(grade.total, -faixa, np.float32)
    e = np.zeros(grade.total, np.uint16)
    v = np.zeros(grade.total, np.uint16)
    bloco = min(BLOCO, max(128, 1_000_000 // (max_erros + 1)))
    for inicio in range(0, grade.total, bloco):
        ids = np.arange(inicio, min(inicio + bloco, grade.total))
        X = grade.pontos(ids)
        D = X-cal.centro
        z = D @ altura_dir
        rad = np.linalg.norm(D-z[:, None]*altura_dir, axis=1)
        sel = (rad <= raio+faixa) & (z >= z_min-faixa) & (z <= z_max+faixa)
        if sel.any():
            ff, ee, vv = campo(X[sel], vistas, cal, max_erros, min_vistas, faixa)
            f[ids[sel]] = np.minimum(ff, np.minimum(raio-rad[sel], np.minimum(z[sel]-z_min, z_max-z[sel])))
            e[ids[sel]], v[ids[sel]] = ee, vv
        print(f'\r  grade {grade.h:g} mm: {min(inicio+bloco, grade.total):,}/{grade.total:,}', end='', flush=True)
    print()
    return f.reshape(grade.dim), e, v


def limites_cilindro(cal: Calibracao, eixo: np.ndarray, raio: float, z_min: float, z_max: float) -> tuple[np.ndarray, np.ndarray]:
    a, b = cal.centro + z_min*eixo, cal.centro + z_max*eixo
    margem = raio*np.sqrt(np.maximum(1-eixo**2, 0))
    return np.minimum(a,b)-margem, np.maximum(a,b)+margem


def estimar_tampo(pontos: np.ndarray, eixo: np.ndarray, centro: np.ndarray, h: float) -> float:
    """Heuristica de area por fatias (somente fotos). Nao e medicao metrologica."""
    z = (pontos-centro) @ eixo
    bordas = np.arange(np.floor(z.min()/h)*h, z.max()+2*h, h)
    hist = np.histogram(z, bordas)[0]
    if not len(hist) or hist.max() == 0:
        raise ValueError('Nao foi possivel estimar o tampo.')
    candidatos = np.flatnonzero(hist >= max(1, .05*hist.max()))
    i = int(candidatos[0])
    janela = hist[i:min(i+max(2, math.ceil(20/h)), len(hist))]
    j = int(np.flatnonzero(janela >= .92*janela.max())[0]) + i
    return float(bordas[j])


def superficie_subvoxel(grade: Grade, f: np.ndarray) -> np.ndarray:
    """Surface Nets: um ponto por cubo com troca de sinal, sem gerar/tratar malha."""
    cantos = np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)])
    s = f > 0
    dim = np.array(f.shape)-1
    cont = np.zeros(tuple(dim), np.uint8)
    for c in cantos:
        cont += s[tuple(slice(c[a], c[a]+dim[a]) for a in range(3))]
    I = np.argwhere((cont > 0) & (cont < 8))
    saida = []
    for inicio in range(0, len(I), BLOCO):
        q = I[inicio:inicio+BLOCO]
        val = np.column_stack([f[tuple((q+c).T)] for c in cantos])
        soma = np.zeros((len(q),3))
        num = np.zeros(len(q))
        for a in range(8):
            for b in range(a+1,8):
                if np.abs(cantos[a]-cantos[b]).sum() != 1:
                    continue
                va, vb = val[:,a], val[:,b]
                m = (va > 0) != (vb > 0)
                t = va[m]/(va[m]-vb[m])
                soma[m] += cantos[a]+t[:,None]*(cantos[b]-cantos[a])
                num[m] += 1
        saida.append(grade.origem+grade.h*(q+soma/np.maximum(num,1)[:,None]))
    return np.vstack(saida) if saida else np.empty((0,3))


def salvar_conferencia(
    destino: Path, pasta: Path, vistas: list[Vista], cal: Calibracao,
    pontos: np.ndarray, quantidade: int = 5,
) -> list[dict]:
    """Sobrepoe a silhueta e projecoes da nuvem; nunca altera coordenadas 3D."""
    destino.mkdir()
    indices = np.linspace(0, len(vistas) - 1, min(quantidade, len(vistas))).round().astype(int)
    diagnosticos = []
    for i in indices:
        vista = vistas[i]
        img = ler_imagem(pasta / vista.nome, cal.imagem)
        contornos, _ = cv2.findContours(
            vista.mascara.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(img, contornos, -1, (0, 255, 0), 1)
        marcados = np.zeros(vista.mascara.shape, dtype=bool)
        total_validos = total_fora = 0
        for inicio in range(0, len(pontos), BLOCO):
            X = pontos[inicio:inicio + BLOCO]
            uv = cv2.projectPoints(X, vista.r, vista.t, cal.K, cal.dist)[0].reshape(-1, 2)
            R = cv2.Rodrigues(vista.r)[0]
            z = X @ R[2] + vista.t[2]
            h, w = marcados.shape
            ok = (np.isfinite(uv).all(1) & (z > 1)
                  & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1)
                  & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1))
            u, v = np.rint(uv[ok]).astype(int).T
            marcados[v, u] = True
            total_validos += int(ok.sum())
            total_fora += int((~vista.mascara[v, u]).sum())
        # Pontos projetados sobre a foto: azul = dentro, vermelho = fora.
        dentro = marcados & vista.mascara
        fora = marcados & ~vista.mascara
        img[dentro] = (0.6 * img[dentro] + 0.4 * np.array([255, 120, 0])).astype(np.uint8)
        img[fora] = (0, 0, 255)
        salvar_imagem(destino / f'{Path(vista.nome).stem}_conferencia.png', img)
        diagnosticos.append(dict(
            foto=vista.nome,
            pontos_projetados=total_validos,
            pontos_fora=total_fora,
            percentual_fora=100 * total_fora / max(total_validos, 1),
        ))
    return diagnosticos


def salvar_ply(p: Path, xyz: np.ndarray) -> None:
    """PLY binario XYZ, sem dependencia de Open3D para gerar os arquivos."""
    with p.open('wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n'
                 'property float x\nproperty float y\nproperty float z\nend_header\n').encode('ascii'))
        np.asarray(xyz, dtype='<f4').tofile(f)


def angulo_foto(p: Path, passo: float) -> float:
    m = re.fullmatch(r'pos_(\d+)_off\.jpg', p.name, re.IGNORECASE)
    if not m:
        raise ValueError(f'Nome de foto invalido: {p.name}')
    return int(m.group(1))*passo


def selecionar_roi(img: np.ndarray, entrada: list[int] | None) -> tuple[tuple[int,int,int,int], np.ndarray]:
    h,w = img.shape[:2]
    if entrada is None:
        cv2.namedWindow('ROI - inclua o objeto em TODOS os angulos', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('ROI - inclua o objeto em TODOS os angulos', 1100, 700)
        entrada = cv2.selectROI('ROI - inclua o objeto em TODOS os angulos', img, False, False)
        cv2.destroyAllWindows()
    x,y,larg,alt = (int(i) for i in entrada)
    if min(x,y) < 0 or min(larg,alt) <= 0 or x+larg > w or y+alt > h:
        raise ValueError('ROI invalida.')
    area = np.zeros((h,w), bool)
    area[y:y+alt,x:x+larg] = True
    return (x,y,larg,alt), area


def preparar_vistas(fotos: list[Path], fundo: np.ndarray, area: np.ndarray, roi: tuple[int,int,int,int],
                    cal: Calibracao, passo: float, args: argparse.Namespace, destino: Path) -> tuple[list[Vista], list[dict], float | None]:
    textura = textura_fundo(fundo)
    fixas = (~area) & (textura > 4)
    amostra = np.linspace(0,len(fotos)-1,min(4,len(fotos))).round().astype(int)
    divergencia = None
    if fixas.sum() >= 500:
        d = [np.abs(ler_imagem(fotos[i],cal.imagem).astype(np.float32)-fundo).max(2) for i in amostra]
        divergencia = float((np.median(d,axis=0)[fixas] > 25).mean())
        if divergencia > .20 and not args.aceitar_fundo:
            raise ValueError(f'Fundo diferente da cena ({divergencia:.1%}); confira montagem ou --aceitar-fundo.')
    vistas, historico = [], []
    x,y,w,h = roi
    for i,p in enumerate(fotos,1):
        img = ler_imagem(p,cal.imagem)
        original, mask, stats = segmentar(img,fundo,area,textura,args.limiar_fundo,not args.manter_sombra,args.fechar_px)
        salvar_imagem(destino/'mascaras_originais'/f'{p.stem}.png', original.astype(np.uint8)*255)
        salvar_imagem(destino/'mascaras'/f'{p.stem}.png', mask.astype(np.uint8)*255)
        rec = mask[y:y+h,x:x+w]
        toca = bool(rec[0].any() or rec[-1].any() or rec[:,0].any() or rec[:,-1].any())
        stats.update(foto=p.name, area_original_px=int(original.sum()),area_tolerante_px=int(mask.sum()),toca_roi=toca)
        historico.append(stats)
        if mask.sum() < 50:
            raise ValueError(f'Mascara vazia/insuficiente em {p.name}. Veja as mascaras e revise fundo/limiar.')
        ang = angulo_foto(p,passo)
        r,t = cal.transformacao(ang)
        vistas.append(Vista(p.name,ang,distancia_sinal(mask),mask,r,t))
        print(f'\r  silhuetas: {i}/{len(fotos)}',end='',flush=True)
    print()
    return vistas,historico,divergencia


def vistas_recalibradas(vistas: list[Vista], cal: Calibracao) -> list[Vista]:
    novas = []
    for vista in vistas:
        r, t = cal.transformacao(vista.angulo)
        novas.append(replace(vista, r=r, t=t))
    return novas


def ajustar_eixo_lateral(vistas: list[Vista], cal: Calibracao, args: argparse.Namespace
                        ) -> tuple[Calibracao, list[Vista], dict]:
    """Busca lateral por IoU em vistas separadas, sem laser e sem alterar a escala.

    O casco grosseiro e construido com um subconjunto; outro mede a coerencia.
    A verificacao final usa um terceiro subconjunto, nao usado na busca.
    A rasterizacao dos voxels e aproximada: e uma heuristica, nao metrologia.
    """
    if len(vistas) < 12:
        raise ValueError('Ajuste de eixo requer pelo menos 12 fotos.')
    lateral = np.cross(cal.eixo, [0., 0., 1.])
    norma = np.linalg.norm(lateral)
    if norma < 1e-6:
        raise ValueError('Eixo quase paralelo ao eixo optico; ajuste lateral indefinido.')
    lateral /= norma
    amostra = np.linspace(0, len(vistas)-1, min(24, len(vistas))).round().astype(int)
    treino = amostra[::3]
    busca = amostra[1::3]
    validacao = amostra[2::3]
    h = max(8., args.grosso)
    eixo_altura = cal.eixo*args.altura_sentido
    lo, hi = limites_cilindro(cal, eixo_altura, args.raio_mm+15, args.z_min, args.z_max)
    grade = Grade.dos_limites(lo, hi, h)
    X = grade.pontos(np.arange(grade.total))
    cache = {}

    def nota(delta: float, indices: np.ndarray) -> float:
        chave = (delta, tuple(indices))
        if chave in cache:
            return cache[chave]
        candidato = replace(cal, centro=cal.centro+delta*lateral)
        vv = vistas_recalibradas(vistas, candidato)
        D = X-candidato.centro
        z = D@eixo_altura
        rad = np.linalg.norm(D-z[:,None]*eixo_altura, axis=1)
        P = X[(rad<=args.raio_mm)&(z>=args.z_min)&(z<=args.z_max)]
        conjunto = [vv[i] for i in treino]
        aceitos = []
        for i in range(0,len(P),BLOCO):
            bloco = P[i:i+BLOCO]
            f, _, _ = campo(bloco, conjunto, candidato, 0, len(conjunto), 2*h)
            aceitos.append(bloco[f>0])
        casco = np.vstack(aceitos) if aceitos else np.empty((0, 3))
        ious = []
        if len(casco):
            for i in indices:
                v = vv[i]
                uv = cv2.projectPoints(casco, v.r, v.t, candidato.K, candidato.dist)[0].reshape(-1,2)
                R = cv2.Rodrigues(v.r)[0]
                prof = casco@R[2]+v.t[2]
                hh, ww = v.mascara.shape
                ok = np.isfinite(uv).all(1)&(prof>1)&(uv[:,0]>=0)&(uv[:,0]<ww-.5)&(uv[:,1]>=0)&(uv[:,1]<hh-.5)
                m = np.zeros((hh,ww),np.uint8)
                if ok.any():
                    u = np.rint(uv[ok]).astype(int)
                    m[u[:,1],u[:,0]] = 1
                    raio = max(1,int(round(.5*h*np.mean([candidato.K[0,0],candidato.K[1,1]])/np.median(prof[ok]))))
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*raio+1,2*raio+1))
                    m = cv2.dilate(m,kernel)
                m = m.astype(bool)
                ious.append(float((m&v.mascara).sum()/max(1,(m|v.mascara).sum())))
        score = float(np.mean(ious)) if ious else 0.
        cache[chave] = score
        return score

    inicial = nota(0., busca)
    melhor_delta = 0.
    melhor = inicial
    for passo in (8.,4.,2.,1.,.5):
        for d in (melhor_delta-passo,melhor_delta+passo):
            if abs(d)>15:
                continue
            score = nota(d,busca)
            print(f'  eixo lateral {d:+.1f} mm | IoU busca {score:.4f}',flush=True)
            if score>melhor+0.001:
                melhor,melhor_delta = score,d
    v0 = nota(0.,validacao)
    v1 = nota(melhor_delta,validacao)
    aplicar = melhor_delta != 0 and melhor-inicial > .005 and v1-v0 > .005
    novo = replace(cal,centro=cal.centro+melhor_delta*lateral) if aplicar else cal
    stats = dict(aplicado=bool(aplicar),deslocamento_candidato_mm=melhor_delta,
                 deslocamento_camera_mm=(novo.centro-cal.centro).tolist(),
                 iou_busca_antes=inicial,iou_busca_depois=melhor,
                 iou_validacao_antes=v0,iou_validacao_depois=v1,
                 fotos_treino=[vistas[i].nome for i in treino],
                 fotos_busca=[vistas[i].nome for i in busca],
                 fotos_validacao=[vistas[i].nome for i in validacao])
    return novo,vistas_recalibradas(vistas,novo),stats


def ativar(temporario: Path, destino: Path, identificador: str) -> None:
    backup = destino/f'Hull_Backup_{identificador}'
    backup.mkdir(exist_ok=False)
    nomes = [p.name for p in temporario.iterdir()]
    antigos, novos = [], []
    try:
        for nome in nomes:
            if (destino/nome).exists():
                shutil.move(str(destino/nome),str(backup/nome))
                antigos.append(nome)
        for nome in nomes:
            shutil.move(str(temporario/nome),str(destino/nome))
            novos.append(nome)
    except Exception:
        for nome in reversed(novos):
            shutil.move(str(destino/nome),str(temporario/nome))
        for nome in reversed(antigos):
            shutil.move(str(backup/nome),str(destino/nome))
        raise
    temporario.rmdir()
    print('Ativado. Backup:',backup)


def raio_da_mesa_mm() -> float:
    """Raio de busca padrao: metade do diametro da mesa informado em ../configuracao.json (125 se faltar)."""
    try:
        cfg = json.loads((Path(__file__).resolve().parent.parent / 'configuracao.json').read_text(encoding='utf-8'))
        return float(cfg['mesa_diametro_mm']) / 2
    except (OSError, KeyError, TypeError, ValueError):
        return 125.0


def argumentos() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--voxel',type=float,default=.5)
    p.add_argument('--grosso',type=float,default=4.)
    p.add_argument('--salto',type=int,default=1)
    p.add_argument('--limiar-fundo',type=float,default=14.)
    p.add_argument('--consenso',type=float,default=98.)
    p.add_argument('--visibilidade',type=float,default=90.)
    p.add_argument('--raio-mm',type=float,default=raio_da_mesa_mm(),help='Raio de busca (mm); padrao = metade de mesa_diametro_mm do ../configuracao.json.')
    p.add_argument('--z-min',type=float,default=-160.)
    p.add_argument('--z-max',type=float,default=300.)
    p.add_argument('--altura-sentido',type=int,choices=(-1,1),default=1,help='Sinal do eixo de altura, independente do sentido da mesa.')
    p.add_argument('--tampo-mm',type=float,help='Posicao axial do tampo relativa ao ponto do eixo; omitir = sem corte inferior adicional.')
    p.add_argument('--tampo-auto',action='store_true',help='Habilita estimativa heuristica do tampo pelas silhuetas.')
    p.add_argument('--fundo',type=Path)
    p.add_argument('--roi',type=int,nargs=4,metavar=('X','Y','L','A'))
    p.add_argument('--manter-sombra',action='store_true')
    p.add_argument('--fechar-px',type=int,default=0,help='Fechamento opcional apenas da mascara 2D; 0 preserva detalhes.')
    p.add_argument('--aceitar-fundo',action='store_true')
    p.add_argument('--ajustar-eixo',action='store_true',help='Ajuste lateral experimental por silhuetas; exige recalibracao coerente na fusao.')
    p.add_argument('--conferencia', type=int, default=5, help='Numero de sobreposicoes 2D salvas; 0 desativa.')
    p.add_argument('--ver-voxel', action='store_true', help='Mostra a fronteira legada em vez da nuvem subvoxel.')
    p.add_argument('--nao-mostrar',action='store_true')
    p.add_argument('--sem-ativar',action='store_true',help='Preserva experimento sem pedir aprovacao.')
    return p


def validar(args: argparse.Namespace) -> None:
    valores = [args.voxel,args.grosso,args.limiar_fundo,args.consenso,args.visibilidade,args.raio_mm,args.z_min,args.z_max]
    if not np.isfinite(valores).all() or not (0 < args.voxel <= args.grosso and args.raio_mm > 0 and args.z_min < args.z_max):
        raise ValueError('Resolucao ou volume de busca invalido.')
    if not (0 < args.consenso <= 100 and 0 < args.visibilidade <= 100 and 0 < args.limiar_fundo < 255 and args.salto > 0 and args.fechar_px >= 0 and args.conferencia >= 0):
        raise ValueError('Parametros de imagem/consenso invalidos.')
    if args.tampo_mm is not None and (not np.isfinite(args.tampo_mm) or not args.z_min <= args.tampo_mm < args.z_max or args.tampo_auto):
        raise ValueError('Tampo invalido ou modos de tampo conflitantes.')


def main() -> None:
    inicio = time.perf_counter()
    args = argumentos().parse_args()
    from etapa_00 import carregar_execucao  # mesma interface da etapa antiga
    validar(args)
    original, cfg = carregar_execucao()
    if original.get('eixo', {}).get('ajustado_pelo_laser_e_silhuetas'):
        raise ValueError('Calibracao ajustada pelo laser detectada. Use a calibracao geometrica original na etapa_00.')
    cal = Calibracao.carregar(original)
    pasta, destino, passo = Path(cfg['pasta']), Path(cfg['resultado']), float(cfg['passo'])
    if not np.isfinite(passo) or passo <= 0:
        raise ValueError('Passo angular invalido.')
    fotos = sorted(pasta.glob('pos_*_off.jpg'),key=lambda p: angulo_foto(p,passo))[::args.salto]
    if not 3 <= len(fotos) <= 65535:
        raise ValueError('Sao necessarias pelo menos 3 fotos e no maximo 65535.')
    fundo_path = args.fundo or pasta/'fundo.jpg'
    fundo = ler_imagem(fundo_path,cal.imagem)
    roi, area = selecionar_roi(ler_imagem(fotos[0],cal.imagem),args.roi)
    destino.mkdir(parents=True,exist_ok=True)
    identificador = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    tmp = destino/f'Hull_Consenso_{identificador}'
    tmp.mkdir()
    (tmp / 'mascaras').mkdir()
    (tmp / 'mascaras_originais').mkdir()
    print('\n1. SEGMENTACAO 2D (sem laser)')
    vistas,historico,divergencia = preparar_vistas(fotos,fundo,area,roi,cal,passo,args,tmp)
    ajuste_eixo = {'aplicado': False, 'solicitado': args.ajustar_eixo}
    if args.ajustar_eixo:
        print('\n1B. AJUSTE LATERAL PELAS SILHUETAS (experimental)')
        cal,vistas,ajuste_eixo = ajustar_eixo_lateral(vistas,cal,args)
        ajuste_eixo['solicitado'] = True
        print('  ajuste:',ajuste_eixo)
    cal_usada = dict(original)
    cal_usada['eixo'] = dict(original['eixo'],ponto=cal.centro.tolist())
    (tmp/'calibracao_hull.json').write_text(json.dumps(cal_usada,indent=2,default=lambda x: x.tolist() if isinstance(x,np.ndarray) else str(x)),encoding='utf-8')
    n = len(vistas)
    max_erros = n-math.ceil(n*args.consenso/100-1e-10)
    min_vistas = max(3,math.ceil(n*args.visibilidade/100-1e-10),max_erros+1)
    eixo_altura = cal.eixo*args.altura_sentido
    print(f'\n2. VOLUME GROSSO | {n} fotos | ate {max_erros} discordancias | minimo {min_vistas} projecoes validas')
    lo,hi = limites_cilindro(cal,eixo_altura,args.raio_mm,args.z_min,args.z_max)
    grossa = Grade.dos_limites(lo-args.grosso,hi+args.grosso,args.grosso)
    fg,_,_ = calcular_grade(grossa,vistas,cal,max_erros,min_vistas,eixo_altura,args.raio_mm,args.z_min,args.z_max,3*args.grosso)
    positivos = np.flatnonzero(fg.ravel()>0)
    if not len(positivos):
        raise ValueError('Volume grosso vazio. Revise calibracao, ROI, limiar ou --grosso (detalhes finos).')
    pontos = grossa.pontos(positivos)
    tampo = args.tampo_mm
    if args.tampo_auto:
        tampo = estimar_tampo(pontos,eixo_altura,cal.centro,args.grosso)
    z_min = args.z_min if tampo is None else float(tampo)
    # Faixa conservadora: inclui vizinhanca externa do casco grosso.
    # Nao garante descobrir estruturas menores que a grade grossa.
    candidatos = grossa.pontos(np.flatnonzero(fg.ravel() >= -2*args.grosso))
    margem = 2*args.grosso
    fina = Grade.dos_limites(candidatos.min(0)-margem,candidatos.max(0)+margem,args.voxel)
    print(f'\n3. VOLUME FINO | grade {fina.dim} | tampo {tampo} | eixo ajustado: {ajuste_eixo["aplicado"]}')
    f,erros,vistos = calcular_grade(fina,vistas,cal,max_erros,min_vistas,eixo_altura,args.raio_mm,z_min,args.z_max,3*fina.h)
    volume = f>0
    if not volume.any():
        raise ValueError('Volume fino vazio. Confira os parametros.')
    print('\n4. EXTRACAO BRUTA DA FRONTEIRA')
    ids = np.flatnonzero((volume & ~binary_erosion(volume)).ravel())
    xyz = fina.pontos(ids)
    sub = superficie_subvoxel(fina,f)
    suporte = ((vistos[ids]-erros[ids])/n).astype(np.float32)  # fracao de todas as fotos com suporte confirmado
    suporte_valido = ((vistos[ids]-erros[ids])/np.maximum(vistos[ids],1)).astype(np.float32)
    borda = any(np.take(volume,i,axis=a).any() for a in range(3) for i in (0,-1))
    D = xyz-cal.centro
    alturas = D@eixo_altura
    radial = np.linalg.norm(D-alturas[:,None]*eixo_altura,axis=1)
    toca_busca = bool(np.any(radial >= args.raio_mm-2*fina.h) or np.any(alturas >= args.z_max-2*fina.h) or (tampo is None and np.any(alturas <= args.z_min+2*fina.h)))
    salvar_ply(tmp/'visual_hull.ply',xyz)
    salvar_ply(tmp/'visual_hull_subvoxel.ply',sub)
    conferencias = salvar_conferencia(tmp / 'conferencia_fotos', pasta, vistas, cal, sub, args.conferencia) if args.conferencia else []
    np.savez_compressed(tmp/'visual_hull_volume.npz',ocupacao=volume,origem=fina.origem,voxel_mm=fina.h,
                        dimensoes_busca_mm=(np.array(fina.dim)-1)*fina.h,margem_mm=margem,roi=roi,salto=args.salto,
                        limiar=args.limiar_fundo,consenso_pct=args.consenso,tolerancia_px=0,max_discordancias=max_erros,
                        fotos=np.array([v.nome for v in vistas]),erros_superficie=erros[ids],suporte_superficie=suporte,
                        vistas_validas_superficie=vistos[ids],suporte_superficie_valido=suporte_valido,
                        ids_superficie=ids,referencial='camera_angulo_zero',campo_sinal_mm=f)
    rel = dict(metodo='Visual Hull bruto por consenso de silhuetas e campo com sinal',referencial='camera_angulo_zero',
               voxel_mm=fina.h,fotografias=n,salto=args.salto,limiar=args.limiar_fundo,margem_mm=margem,
               consenso_pct=args.consenso,tolerancia_px=0,discordancias_permitidas=max_erros,roi=list(roi),
               dimensoes_grade=list(fina.dim),voxels_iniciais=fina.total,voxels_ocupados=int(volume.sum()),
               pontos_superficiais=len(xyz),pontos_subvoxel=len(sub),suporte_medio_pct=float(suporte.mean()*100),
               suporte_minimo_pct=float(suporte.min()*100),dimensoes_xyz_mm=np.ptp(xyz,axis=0).tolist(),
               toca_borda=borda,toca_limites_busca=toca_busca,mascaras_tocam_roi=sum(x['toca_roi'] for x in historico),
               tempo_execucao_s=time.perf_counter()-inicio,historico=historico,fundo=str(fundo_path),
               divergencia_fundo=divergencia,calibracao=cal_usada,ajuste_eixo=ajuste_eixo,tampo_mm=tampo,
               altura_sentido=args.altura_sentido,visibilidade_minima=min_vistas,raio_mm=args.raio_mm,
               z_min=args.z_min,z_max=args.z_max,grosso_mm=args.grosso,tratamento_3d=False,fusao=False,
               conferencia_projecao=conferencias,
               fonte_geometrica='silhuetas de fotos OFF e calibracao fornecida',
               consenso_definicao='limite absoluto de discordancias nas vistas validas; cobertura minima separada',
               fechamento_mascara_px=args.fechar_px, remover_sombra=not args.manter_sombra)
    (tmp/'relatorio_hull.json').write_text(json.dumps(rel,indent=2,default=lambda x: x.tolist() if isinstance(x,np.ndarray) else str(x)),encoding='utf-8')
    print(f'\nPontos brutos: {len(xyz):,} | subvoxel: {len(sub):,} | dimensoes XYZ: {np.ptp(xyz,axis=0)} mm')
    print(f'Arquivos em {tmp}')
    if rel['mascaras_tocam_roi']:
        print('ATENCAO: mascaras tocam a ROI; confira se o objeto foi cortado.')
    if borda or toca_busca:
        print('ATENCAO: volume toca limites de busca; ativacao bloqueada.')
    if not args.nao_mostrar:
        try:
            import open3d as o3d
        except ImportError:
            print('Open3D ausente. Arquivos PLY salvos normalmente.')
        else:
            if args.ver_voxel:
                nuvem = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
                cores = np.tile([0., .8, 0.], (len(xyz), 1))
                cores[(erros[ids] > 0) | (vistos[ids] < n)] = [1., .5, 0.]
                nuvem.colors = o3d.utility.Vector3dVector(cores)
                titulo = 'Visual Hull bruto - verde integral, laranja evidencia parcial'
            else:
                nuvem = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sub))
                nuvem.paint_uniform_color([.2, .65, .9])
                titulo = 'Visual Hull bruto - extracao subvoxel sem suavizacao'
            o3d.visualization.draw_geometries([nuvem], window_name=titulo)
    if ajuste_eixo['aplicado']:
        print('ATENCAO: ajuste experimental do eixo aplicado. Reprojete o laser com calibracao_hull.json antes de fundir.')
    if not args.sem_ativar and not (borda or toca_busca or ajuste_eixo['aplicado']) and input('Ativar este Visual Hull? (s/n): ').strip().lower() == 's':
        ativar(tmp,destino,identificador)
    else:
        print('Resultado experimental preservado:',tmp)


if __name__ == '__main__':
    main()
