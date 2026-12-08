"""ArchCAD (gated, CC BY-NC 4.0, data/archcad): how well do the vector labels match the rasters? CPU, reads the zips. -> runs/archcad_check/summary.csv"""
import zipfile,json,io,sys,csv
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/"runs/archcad_check"
Z={k:zipfile.ZipFile(ROOT/f"data/archcad/{k}.zip") for k in("json","svg","png")}
import re
import xml.etree.ElementTree as ET
from svgpathtools import parse_path
def svg_pts(b,step=.5):
    out=[]
    for e in ET.fromstring(b).iter():
        t=e.tag.split('}')[-1]
        if t=='path':
            try:p=parse_path(e.get('d'))
            except Exception: out.append(('bad',None));continue
            L=p.length(error=1e-3) if len(p) else 0
            z=np.array([p.point(u) for u in np.linspace(0,1,max(2,int(L/step)+1))]) if len(p) and L>0 else np.zeros(0,complex)
            out.append(('path:'+''.join(sorted({type(q).__name__[0] for q in p})),np.c_[z.real,z.imag]))
        elif t in('circle','ellipse'):
            rx=float(e.get('r') or e.get('rx'));ry=float(e.get('r') or e.get('ry'));a=np.linspace(0,2*np.pi,max(8,int(2*np.pi*max(rx,ry)/step)))
            out.append((t,np.c_[float(e.get('cx'))+rx*np.cos(a),float(e.get('cy'))+ry*np.sin(a)]))
        elif t=='line':
            a=np.array([float(e.get(k)) for k in('x1','y1','x2','y2')]).reshape(2,2);n=max(2,int(np.linalg.norm(a[1]-a[0])/step)+1);out.append(('line',a[0]+(a[1]-a[0])*np.linspace(0,1,n)[:,None]))
        elif t not in('svg','g'): out.append(('other:'+t,None))
    return out
rows=[];kinds={}
for i in json.load(open(R/"sample.json")):
    J=json.loads(Z["json"].read(f"json/{i}.json"));J=J["entities"]
    im=np.asarray(Image.open(io.BytesIO(Z["png"].read(f"png/{i}.png"))).convert("L")).astype(float)/255
    ink=im<.75
    sp=svg_pts(Z["svg"].read(f"svg/{i}.svg"))
    for k,_ in sp: kinds[k]=kinds.get(k,0)+1
    P=[p for k,p in sp if p is not None and len(p)]
    A=np.vstack(P); inb=((A>=0)&(A<=979)).all(1); A=A[inb]
    # coverage of label by ink (within 1 px), of ink skeleton by label (1 and 2 px)
    d=distance_transform_edt(~ink); q=np.clip(np.floor(A).astype(int),0,979); lab_on_ink=(d[q[:,1],q[:,0]]<=1.5).mean()
    sk=np.argwhere(skeletonize(ink))[:,::-1].astype(float)+.5; t=cKDTree(A); ds=t.query(sk)[0] if len(sk) else np.zeros(0)
    # duplicated length: exact same primitive twice; plus collinear overlap estimate
    key=[(round(float(p[0,0]),1),round(float(p[0,1]),1),round(float(p[-1,0]),1),round(float(p[-1,1]),1),len(p)) for p in P]
    key=[min(k,(k[2],k[3],k[0],k[1],k[4])) for k in key]; from collections import Counter; c=Counter(key); dup=sum(v-1 for v in c.values())/len(key)
    # per-sample-point: other primitive within .6 px almost parallel -> overlap
    ow=np.concatenate([np.full(len(p),n) for n,p in enumerate(P)]); allp=np.vstack(P)
    nb=cKDTree(allp).query_pairs(0.3,output_type='ndarray') if len(allp)<400000 else np.zeros((0,2),int)
    dif=nb[ow[nb[:,0]]!=ow[nb[:,1]]] if len(nb) else nb
    ov=len(np.unique(dif))/len(allp) if len(allp) else 0
    pp=cKDTree(allp);k=pp.query_pairs(4,output_type='ndarray') if len(allp)<60000 else np.zeros((0,2),int);k=k[ow[k[:,0]]!=ow[k[:,1]]] if len(k) else k;dd=np.linalg.norm(allp[k[:,0]]-allp[k[:,1]],axis=1) if len(k) else np.zeros(0);close=len(np.unique(k[(dd>1.2)]))/len(allp) if len(k) else -1
    L=np.array([len(p)*.5 for p in P]); w=ink.sum()/max(1,len(sk))
    rows.append(dict(id=i,ents=len(J),svg=len(P),ink=round(float(ink.mean()),4),width=round(float(w),2),label_on_ink=round(float(lab_on_ink),4),ink1=round(float((ds<=1).mean()),4) if len(ds) else 0,ink2=round(float((ds<=2).mean()),4) if len(ds) else 0,off=round(float(np.median(ds)),3),dup=round(dup,4),overlap=round(ov,4),close=round(close,3),short8=round(float((L<8).mean()),3),px=len(A)))
    print(rows[-1],flush=True)
csv.DictWriter(open(R/"summary.csv","w",newline=""),rows[0].keys()).writeheader()
with open(R/"summary.csv","w",newline="") as f:
    w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
print(kinds)
for k in list(rows[0])[1:]: print(k,np.percentile([r[k] for r in rows],[0,10,50,90,100]))
