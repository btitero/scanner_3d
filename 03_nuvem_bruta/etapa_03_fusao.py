"""Etapa 03: fusao bruta, rastreavel, em referencial comum.
Nenhuma medida de entrada e descartada. Diagnosticos nao selecionam a saida.
A correcao conjunta opcional altera o modelo de aquisicao, nao aplica ICP/filtros.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, map_coordinates
from scipy.spatial import cKDTree
from scipy.optimize import minimize


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    dist: np.ndarray
    centro: np.ndarray
    eixo: np.ndarray
    sentido: int
    imagem: tuple[int, int]

    @classmethod
    def de_json(cls, cal):
        c, e = cal['camera'], cal['eixo']
        K, d = np.asarray(c['K'], float), np.asarray(c['dist'], float)
        centro, eixo = np.asarray(e['ponto'], float), np.asarray(e['direcao'], float)
        if K.shape != (3, 3) or centro.shape != (3,) or eixo.shape != (3,) or not all(np.isfinite(v).all() for v in (K,d,centro,eixo)) or min(K[0,0],K[1,1],np.linalg.norm(eixo)) <= 0:
            raise ValueError('Calibracao geometrica invalida.')
        sentido = int(e['sentido_mesa'])
        imagem = tuple(map(int,c['imagem']))
        if sentido not in (-1,1) or len(imagem)!=2 or min(imagem)<2:
            raise ValueError('Sentido ou tamanho de imagem invalido.')
        return cls(K,d,centro,eixo/np.linalg.norm(eixo),sentido,imagem)

    def pose(self, angulo):
        r = np.deg2rad(angulo*self.sentido)*self.eixo
        R = cv2.Rodrigues(r)[0]
        return R, self.centro-R@self.centro

    def projetar(self, pontos):
        return cv2.projectPoints(np.ascontiguousarray(pontos,float),np.zeros(3),np.zeros(3),self.K,self.dist)[0].reshape(-1,2)


@dataclass(frozen=True)
class Laser:
    xyz: np.ndarray
    rgb: np.ndarray
    indices: np.ndarray
    pixels: np.ndarray


@dataclass(frozen=True)
class Hull:
    xyz: np.ndarray
    legado: np.ndarray
    suporte: np.ndarray
    origem: np.ndarray
    voxel: float
    volume: np.ndarray
    campo: np.ndarray | None
    consenso: float
    fotos: tuple[str,...]
    metodo: str


def ler_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def escrever_json(path, dados):
    Path(path).write_text(json.dumps(dados,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for bloco in iter(lambda:f.read(1024*1024),b''):
            h.update(bloco)
    return h.hexdigest()


def ler_laser(path):
    with np.load(path,allow_pickle=False) as d:
        x,r,i,p = (np.asarray(d[k]) for k in ('xyz','rgb','indice','pixels'))
        if 'referencial' in d and str(d['referencial'].item()) != 'camera_angulo_zero':
            raise ValueError('Referencial do laser nao suportado.')
    i=i.reshape(-1)
    if x.ndim!=2 or x.shape[1]!=3 or not len(x) or r.shape!=x.shape or p.shape!=(len(x),2) or i.shape!=(len(x),) or not all(np.isfinite(v).all() for v in (x,r,i,p)) or np.any(i<0) or np.any(i!=np.rint(i)) or np.any(r<0) or np.any(r>255):
        raise ValueError('Dados de laser invalidos; nenhuma exclusao automatica realizada.')
    rgb=r.astype(float)
    if np.issubdtype(r.dtype,np.integer) or rgb.max()>1:
        rgb/=255
    return Laser(x.astype(float),rgb,i.astype(np.int64),p.astype(float))


def ler_ply_xyz(path):
    # PLY binario da Etapa 02, apenas vertices escalares.
    tipos={'float':'<f4','float32':'<f4','double':'<f8','float64':'<f8','uchar':'u1','uint8':'u1'}
    with Path(path).open('rb') as f:
        if f.readline().strip()!=b'ply' or f.readline().strip()!=b'format binary_little_endian 1.0':
            raise ValueError('PLY subvoxel deve ser binario little endian.')
        n=None; campos=[]; elemento=None
        for linha in f:
            p=linha.decode('ascii').split()
            if not p: continue
            if p[0]=='end_header': break
            if p[0]=='element':
                elemento=p[1]
                if elemento=='vertex': n=int(p[2])
            elif p[0]=='property' and elemento=='vertex':
                campos.append((p[2],tipos[p[1]]))
        if n is None: raise ValueError('PLY sem vertices.')
        a=np.fromfile(f,dtype=np.dtype(campos),count=n)
    xyz=np.column_stack([a[k] for k in ('x','y','z')]).astype(float)
    if len(xyz)!=n or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('PLY vazio ou invalido.')
    return xyz


def extrair_subvoxel(origem, h, campo):
    """Surface Nets: extracao do nivel zero, nao suavizacao de pontos."""
    cantos=np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)])
    dim=np.array(campo.shape)-1
    cont=np.zeros(tuple(dim),np.uint8)
    for c in cantos:
        cont+=(campo[tuple(slice(c[a],c[a]+dim[a]) for a in range(3))]>0)
    ids=np.argwhere((cont>0)&(cont<8)); partes=[]
    for inicio in range(0,len(ids),50000):
        q=ids[inicio:inicio+50000]; v=np.column_stack([campo[tuple((q+c).T)] for c in cantos]); soma=np.zeros((len(q),3)); num=np.zeros(len(q))
        for a in range(8):
            for b in range(a+1,8):
                if np.abs(cantos[a]-cantos[b]).sum()!=1: continue
                m=(v[:,a]>0)!=(v[:,b]>0)
                t=v[m,a]/(v[m,a]-v[m,b]); soma[m]+=cantos[a]+t[:,None]*(cantos[b]-cantos[a]); num[m]+=1
        partes.append(origem+h*(q+soma/num[:,None]))
    return np.vstack(partes) if partes else np.empty((0,3))


def ler_hull(pasta):
    with np.load(pasta/'visual_hull_volume.npz',allow_pickle=False) as d:
        vol=d['ocupacao'].astype(bool); origem=np.asarray(d['origem'],float); h=float(d['voxel_mm']); consenso=float(d['consenso_pct']); suporte=d['suporte_superficie'].reshape(-1)
        f=np.asarray(d['campo_sinal_mm'],np.float32) if 'campo_sinal_mm' in d else None
        fotos=tuple(map(str,d['fotos'])) if 'fotos' in d else ()
        if 'referencial' in d and str(d['referencial'].item())!='camera_angulo_zero': raise ValueError('Referencial do Hull nao suportado.')
        ids=np.flatnonzero((vol & ~binary_erosion(vol)).ravel())
        if 'ids_superficie' in d and not np.array_equal(d['ids_superficie'],ids): raise ValueError('Ordem de superficie divergente.')
    if vol.ndim!=3 or origem.shape!=(3,) or not np.isfinite(origem).all() or not np.isfinite(h) or h<=0 or not 0<consenso<=100 or not len(ids) or len(ids)!=len(suporte) or not np.isfinite(suporte).all() or np.any((suporte<0)|(suporte>1)):
        raise ValueError('Volume ou suporte invalido.')
    legado=origem+np.column_stack(np.unravel_index(ids,vol.shape))*h
    if f is not None:
        if f.shape!=vol.shape or not np.isfinite(f).all() or not np.array_equal(f>0,vol): raise ValueError('Campo e ocupacao divergentes.')
        x=extrair_subvoxel(origem,h,f); metodo='subvoxel_campo_etapa02'
        p=pasta/'visual_hull_subvoxel.ply'
        if p.exists():
            salvo=ler_ply_xyz(p)
            if x.shape!=salvo.shape or not np.allclose(x,salvo,rtol=0,atol=1e-4): raise ValueError('PLY subvoxel nao corresponde ao NPZ ativo.')
            x=salvo
        if not len(x): raise ValueError('Campo sem superficie subvoxel.')
    else:
        x=legado.copy(); metodo='fronteira_voxel_legada'
    return Hull(x,legado,suporte,origem,h,vol,f,consenso,fotos,metodo)


def para_camera(x, indices, passo, cal):
    out=np.empty_like(x)
    for i in np.unique(indices):
        m=indices==i; R,t=cal.pose(i*passo); out[m]=x[m]@R.T+t
    return out


def para_zero(x, indices, passo, cal):
    out=np.empty_like(x)
    for i in np.unique(indices):
        m=indices==i; R,t=cal.pose(i*passo); out[m]=(x[m]-t)@R
    return out


def resumo(v):
    v=np.asarray(v); v=v[np.isfinite(v)]
    if not len(v): return {'n':0}
    q=np.percentile(v,[0,50,90,95,99,100])
    return dict(zip(('min','mediana','p90','p95','p99','max'),map(float,q)),n=int(len(v)))


def reprojecao(laser, camera_xyz, cal):
    z=camera_xyz[:,2]; valido=z>0
    err=np.full(len(z),np.nan)
    err[valido]=np.linalg.norm(cal.projetar(camera_xyz[valido])-laser.pixels[valido],axis=1)
    return err


def campo_nos_pontos(hull, x):
    if hull.campo is None: return np.full(len(x),np.nan)
    q=(x-hull.origem)/hull.voxel
    return map_coordinates(hull.campo,q.T,order=1,mode='constant',cval=np.nan,prefilter=False).astype(float)


def diagnosticar(laser,hull,cfg):
    # Vizinhos e campo exclusivamente para diagnostico; nunca selecionam saida.
    dl,il=cKDTree(hull.xyz).query(laser.xyz); dh,ih=cKDTree(laser.xyz).query(hull.xyz)
    viz_l=cKDTree(laser.xyz).query(laser.xyz,k=2)[0][:,1] if len(laser.xyz)>1 else np.full(len(laser.xyz),np.nan)
    viz_h=cKDTree(hull.xyz).query(hull.xyz,k=2)[0][:,1] if len(hull.xyz)>1 else np.full(len(hull.xyz),np.nan)
    suporte=hull.suporte[cKDTree(hull.legado).query(hull.xyz)[1]]
    m=cfg.get('dimensoes_objeto_mm',{}); D=float(cfg.get('dimensao_caracteristica_mm',np.ptp(hull.xyz,axis=0).max()))
    L=float(m.get('largura') or D); P=float(m.get('profundidade') or D); passo=float(cfg['passo'])
    if not np.isfinite([D,L,P,passo]).all() or min(D,L,P,passo)<=0:
        raise ValueError('Dimensoes ou passo invalidos.')
    R=np.hypot(L,P)/2
    s=2*R*np.sin(np.deg2rad(passo)/2)
    e=np.sqrt(3)*hull.voxel/2
    cobertura=float(np.hypot(e,s/2))
    F=campo_nos_pontos(hull,laser.xyz)
    return dict(dist_laser_hull=dl,dist_hull_laser=dh,nn_laser=viz_l,nn_hull=viz_h,suporte=suporte,coberto=dh<=cobertura,dist_casco=F,cobertura_mm=cobertura)


def calibracoes_compativeis(a,b):
    return a.imagem==b.imagem and a.sentido==b.sentido and a.dist.shape==b.dist.shape and all(np.allclose(x,y,rtol=0,atol=1e-8) for x,y in ((a.K,b.K),(a.dist,b.dist),(a.eixo,b.eixo),(a.centro,b.centro)))


def ler_vistas(pasta,hull,cal,passo):
    import etapa_02_visual_hull as e2
    if not hasattr(e2,'Vista'): raise ValueError('Use a nova Etapa 02 para ajuste conjunto.')
    c=e2.Calibracao.carregar(cal); vistas=[]
    for nome in hull.fotos:
        match=re.fullmatch(r'pos_(\d+)_off\.jpg',nome,re.I)
        if not match: raise ValueError('Nome de foto invalido: '+nome)
        m=cv2.imread(str(pasta/'mascaras'/(Path(nome).stem+'.png')),cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape[::-1]!=c.imagem: raise ValueError('Mascara ausente/invalida: '+nome)
        ang=int(match[1])*passo; r,t=c.transformacao(ang); mask=m>0
        vistas.append(e2.Vista(nome,ang,e2.distancia_sinal(mask),mask,r,t))
    if len(vistas)<8: raise ValueError('Ajuste conjunto exige ao menos oito vistas.')
    return e2,c,vistas


def ajustar_conjunto(pasta,hull,laser,cam_xyz,cal_json,passo,limite):
    """Opcional: otimiza centro no plano normal ao eixo; refaz AMBAS as fontes.
    Custo robusto de incompatibilidade projetiva, sem selecionar pontos de saida.
    Validacao com vistas e pontos separados. Sem ICP, sem escala ou deformacao.
    """
    e2,cal,vistas=ler_vistas(pasta,hull,cal_json,passo); cam=Camera.de_json(cal_json)
    rng=np.random.default_rng(42); ids=rng.permutation(len(laser.xyz)); treino=ids[:min(1500,len(ids)//2)]; teste=ids[len(ids)//2:len(ids)//2+1500]
    if min(len(treino),len(teste))<30: raise ValueError('Laser insuficiente para ajuste conjunto.')
    sel=np.unique(np.linspace(0,len(vistas)-1,min(24,len(vistas)),dtype=int)); vt=[vistas[i] for i in sel[::2]]; vv=[vistas[i] for i in sel[1::2]]
    # Base ortonormal perpendicular ao eixo; componente ao longo do eixo nao e identificavel.
    _,_,vh=np.linalg.svd(cam.eixo[None,:],full_matrices=True); base=vh[1:]
    def custo(p,ids,vs):
        nova=replace(cam,centro=cam.centro+p@base)
        cc=replace(cal,centro=nova.centro); xx=para_zero(cam_xyz[ids],laser.indices[ids],passo,nova)
        vr=e2.vistas_recalibradas(vs,cc); d=np.column_stack([e2.projecao_distancia(xx,v,cc) for v in vr]);
        # Penaliza tambem pontos fora do campo de visao, evitando melhoria ficticia.
        penal=np.where(np.isfinite(d),np.clip(-d,0,5),5)
        return float(penal.mean()+.002*np.sum(p*p))
    zero=np.zeros(2); a=custo(zero,treino,vt); av=custo(zero,teste,vv)
    opt=minimize(lambda p:custo(p,treino,vt),zero,method='Powell',bounds=[(-limite,limite)]*2,options={'maxfev':100,'xtol':.15,'ftol':.002})
    p=opt.x; b=custo(p,treino,vt); bv=custo(p,teste,vv)
    info={'aplicado':False,'treino_antes':a,'treino_depois':b,'validacao_antes':av,'validacao_depois':bv,'deslocamento_candidato_mm':(p@base).tolist(),'avaliacoes':int(opt.nfev)}
    if not (a-b>.02 and av-bv>.02 and av-bv>.03*av):
        return laser,hull,cal_json,info
    rel=ler_json(pasta/'relatorio_hull.json')
    if hull.campo is None or not all(k in rel for k in ('raio_mm','z_min','z_max','altura_sentido','visibilidade_minima')): raise ValueError('Ajuste conjunto exige NPZ e relatorio da nova Etapa 02.')
    nova=replace(cam,centro=cam.centro+p@base); cc=replace(cal,centro=nova.centro)
    vr=e2.vistas_recalibradas(vistas,cc); margem=int(np.ceil(2*np.linalg.norm(p)/hull.voxel))+3
    grade=e2.Grade(hull.origem-margem*hull.voxel,hull.voxel,tuple(np.array(hull.volume.shape)+2*margem))
    if grade.total>e2.MAX_VOXELS: raise ValueError('Grade recalibrada excede limite; use voxel maior ou limite de ajuste menor.')
    maxerr=int(rel['discordancias_permitidas']); zmin=rel['z_min'] if rel.get('tampo_mm') is None else rel['tampo_mm']
    f,er,vi=e2.calcular_grade(grade,vr,cc,maxerr,int(rel['visibilidade_minima']),cc.eixo*rel['altura_sentido'],rel['raio_mm'],zmin,rel['z_max'],3*grade.h)
    vol=f>0
    if not vol.any() or any(np.take(vol,i,axis=a).any() for a in range(3) for i in (0,-1)): raise ValueError('Hull recalibrado vazio/truncado. Nenhum resultado ativo alterado.')
    ids=np.flatnonzero((vol & ~binary_erosion(vol)).ravel()); leg=grade.pontos(ids); x=extrair_subvoxel(grade.origem,grade.h,f)
    sup=((vi[ids]-er[ids])/len(vr)).astype(np.float32)
    novo_h=Hull(x,leg,sup,grade.origem,grade.h,vol,f,hull.consenso,hull.fotos,'subvoxel_reconstrucao_conjunta')
    novo_l=replace(laser,xyz=para_zero(cam_xyz,laser.indices,passo,nova)); novo_cal=dict(cal_json,eixo=dict(cal_json['eixo'],ponto=nova.centro.tolist()))
    info['aplicado']=True; info['deslocamento_mm']=(p@base).tolist()
    return novo_l,novo_h,novo_cal,info


def salvar_ply(path,xyz,rgb):
    arr=np.empty(len(xyz),dtype=[('xyz','<f8',(3,)),('rgb','u1',(3,))]); arr['xyz']=xyz; arr['rgb']=np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)
    with Path(path).open('wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode('ascii')); arr.tofile(f)


def executar(cal_json,cfg,args):
    inicio=time.perf_counter(); pasta=Path(cfg['resultado']); hp=Path(args.hull_dir) if args.hull_dir else pasta
    lp=pasta/'laser_dados.npz'; vp=hp/'visual_hull_volume.npz'; laser=ler_laser(lp); hull=ler_hull(hp)
    orig_l,orig_h=laser,hull; cal=Camera.de_json(cal_json); passo=float(cfg['passo'])
    if not np.isfinite(passo) or passo<=0: raise ValueError('Passo angular invalido.')
    ch=hp/'calibracao_hull.json'; avisos=[]
    if ch.exists() and not calibracoes_compativeis(cal,Camera.de_json(ler_json(ch))): raise ValueError('Calibracao Hull difere da Etapa 00. Reexecute Etapa 02 com a calibracao original antes da fusao.')
    if not ch.exists(): avisos.append('Hull legado sem calibracao propria; equivalencia nao confirmada.')
    if hull.campo is None:
        avisos.append('Hull legado: execute a nova Etapa 02 e ative para obter subvoxel.')
        if args.ajustar_eixo_conjunto:
            raise ValueError('Ajuste conjunto exige a nova Etapa 02.')
    rh=hp/'relatorio_hull.json'
    if rh.exists():
        relh=ler_json(rh)
        if relh.get('toca_borda') or relh.get('toca_limites_busca'): raise ValueError('Hull truncado; revise Etapa 02.')
    cam_xyz=para_camera(laser.xyz,laser.indices,passo,cal); erro=reprojecao(laser,cam_xyz,cal); re=resumo(erro)
    print('1. Calibracao/reprojecao:',re,flush=True)
    if re['n']!=len(laser.xyz) or re.get('mediana',np.inf)>args.erro_pixel or re.get('p95',np.inf)>3*args.erro_pixel:
        avisos.append('Reprojecao inconsistente: confira referencial, indice, pixels e calibracao da Etapa 01. Nenhuma correcao por ICP foi aplicada.')
        if not args.aceitar_reprojecao: raise ValueError(avisos[-1]+' Para diagnostico apenas: --aceitar-reprojecao.')
        if args.ajustar_eixo_conjunto: raise ValueError('Nao ajuste eixo com reprojecao inconsistente.')
    ajuste={'aplicado':False,'solicitado':args.ajustar_eixo_conjunto}
    if args.ajustar_eixo_conjunto:
        print('2. Ajuste conjunto experimental por silhuetas',flush=True)
        laser,hull,cal_json,ajuste=ajustar_conjunto(hp,hull,laser,cam_xyz,cal_json,passo,args.limite_eixo_mm); ajuste['solicitado']=True
        if not ajuste['aplicado']: avisos.append('Ajuste conjunto nao melhorou suficientemente a validacao; calibração mantida.')
    print('3. Diagnostico geometrico; nenhuma selecao de pontos',flush=True)
    d=diagnosticar(laser,hull,cfg)
    nl,nh=len(laser.xyz),len(hull.xyz)
    if nl != len(orig_l.xyz):
        raise AssertionError('A fusao nao pode excluir medidas do laser.')
    if not ajuste['aplicado'] and not np.array_equal(hull.xyz,orig_h.xyz):
        raise AssertionError('A fusao nao pode modificar a superficie da Etapa 02 sem recalibracao.')
    xyz=np.vstack((laser.xyz,hull.xyz)); rgb=np.vstack((laser.rgb,np.tile([.65,.65,.65],(nh,1))))
    fonte=np.r_[np.zeros(nl,np.uint8),np.ones(nh,np.uint8)]; diag=np.where(fonte[:,None]==0,[0,.4,1],[1,.5,0]); ids=np.arange(nh)
    destino=pasta/('Nuvem_0_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); destino.mkdir(parents=True)
    salvar_ply(destino/'nuvem_0_bruta.ply',xyz,rgb); salvar_ply(destino/'fusao_diagnostico.ply',xyz,diag)
    salvar_ply(destino/'laser_fusao.ply',laser.xyz,laser.rgb); salvar_ply(destino/'hull_fusao.ply',hull.xyz,rgb[nl:])
    # Legado: complemento agora significa a fonte fotografica INTEGRAL; ids cobertos sao diagnosticos e podem sobrepor aceitos.
    np.savez_compressed(destino/'nuvem_0_dados.npz',xyz=xyz,rgb=rgb,fonte=fonte,complemento=hull.xyz,suporte_complemento=d['suporte'],distancia_complemento_mm=d['dist_hull_laser'],ids_hull_aceitos=ids,ids_hull_cobertos=np.flatnonzero(d['coberto']),ids_hull_rejeitados=np.empty(0,np.int64),rejeitados_visibilidade=np.empty((0,3)),distancia_outra_fonte_mm=np.r_[d['dist_laser_hull'],d['dist_hull_laser']],vizinho_mesma_fonte_mm=np.r_[d['nn_laser'],d['nn_hull']],dist_casco_mm=np.r_[d['dist_casco'],np.zeros(nh)],dist_casco_disponivel=np.r_[np.isfinite(d['dist_casco']),np.zeros(nh,bool)],coberto_hull=d['coberto'],erro_reprojecao_laser_px=erro,cor_medida=fonte==0,indice_laser=laser.indices,pixels_laser=laser.pixels,xyz_laser_original=orig_l.xyz,xyz_hull_original=orig_h.xyz,referencial='camera_angulo_zero',modo_fusao='integral_sem_selecao')
    escrever_json(destino/'calibracao_fusao.json',cal_json); escrever_json(destino/'execucao.json',cfg)
    rel={'metodo':'Fusao bruta integral com geometria subvoxel e diagnosticos','objeto':cfg.get('nome'),'voxel_mm':hull.voxel,'consenso_hull_pct':hull.consenso,'referencial':'camera_angulo_zero','metodo_hull':hull.metodo,'laser_original':len(orig_l.xyz),'laser_preservado':nl,'visual_hull_original':len(orig_h.xyz),'hull_adicionado':nh,'pontos_cobertos':int(d['coberto'].sum()),'rejeitados_visibilidade':0,'total_fusao':len(xyz),'pontos_excluidos':0,'suavizacao':False,'filtro_3d':False,'parametros':{'cobertura_mm':d['cobertura_mm']},'ajuste_eixo':ajuste,'reprojecao_original_px':re,'laser_para_hull_mm':resumo(d['dist_laser_hull']),'hull_para_laser_mm':resumo(d['dist_hull_laser']),'vizinho_laser_mm':resumo(d['nn_laser']),'vizinho_hull_mm':resumo(d['nn_hull']),'campo_laser_mm':resumo(d['dist_casco']),'suporte_subvoxel':'aproximado por vizinho da fronteira voxel (diagnostico)','cores_hull':'neutras, nao medidas','calibracao_sha256':cfg.get('calibracao_sha256'),'laser_sha256':sha256(lp),'hull_sha256':sha256(vp),'tempo_execucao_s':time.perf_counter()-inicio,'avisos':avisos}
    escrever_json(destino/'relatorio_fusao.json',rel)
    print(json.dumps(rel,indent=2,ensure_ascii=False))
    print('Resultados:',destino)
    if not args.nao_mostrar: visualizar(destino)
    return destino


def visualizar(pasta):
    try: import open3d as o3d
    except ImportError: print('Open3D ausente; PLY salvos.'); return
    with np.load(pasta/'nuvem_0_dados.npz') as d:
        xyz=d['xyz']; rgb=d['rgb']; fonte=d['fonte']; dist=d['distancia_outra_fonte_mm']; nn=d['vizinho_mesma_fonte_mm']
    n=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz)); vis=o3d.visualization.VisualizerWithKeyCallback(); vis.create_window(window_name='Fusao bruta | 1 ambas 2 laser 3 fotos 4 distancia 5 cores 6 isolamento')
    def modo(m):
        def cb(v):
            sel=fonte==0 if m==2 else fonte==1 if m==3 else np.ones(len(xyz),bool)
            c=np.where(fonte[:,None]==0,[0,.4,1],[1,.5,0])
            if m in (4,6):
                t=np.clip(np.nan_to_num(dist if m==4 else nn,nan=0)/3,0,1); c=np.column_stack((t,1-t,np.zeros(len(t))))
            if m==5: c=rgb
            n.points=o3d.utility.Vector3dVector(xyz[sel]); n.colors=o3d.utility.Vector3dVector(c[sel]); v.update_geometry(n); return False
        return cb
    modo(1)(vis); vis.add_geometry(n)
    for m in range(1,7): vis.register_key_callback(ord(str(m)),modo(m))
    vis.run(); vis.destroy_window()


def argumentos():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--hull-dir',type=Path); p.add_argument('--nao-mostrar',action='store_true'); p.add_argument('--ajustar-eixo-conjunto',action='store_true'); p.add_argument('--limite-eixo-mm',type=float,default=4.0); p.add_argument('--erro-pixel',type=float,default=2.0); p.add_argument('--aceitar-reprojecao',action='store_true'); return p


def main():
    args=argumentos().parse_args()
    if not np.isfinite([args.limite_eixo_mm,args.erro_pixel]).all() or min(args.limite_eixo_mm,args.erro_pixel)<=0: raise ValueError('Limites invalidos.')
    from etapa_00 import carregar_execucao
    cal,cfg=carregar_execucao(); executar(cal,cfg,args)


if __name__=='__main__': main()
