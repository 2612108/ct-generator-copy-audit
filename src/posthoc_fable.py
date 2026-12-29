"""Post hoc after the blind review of 27/12/2026. CPU only. (1) named vs unnamed adjusted for lung volume and grid spacing; (2) sensitivity of the bound to pi and to the member share of the named group; (3) direct overlap with the patient's own real scan vs the real scans of other patients, mapped to the same lung box."""
import json,sys,numpy as np,nibabel as nib
from scipy import ndimage as ndi
sys.path.insert(0,'/data/huong5_maisi/src'); from analyze import load,dice,auc,FP; R='/data/huong5_maisi'
rows={r['id']:r for r in json.load(open(R+'/results/primary_A1.json'))['rows']}; I=[k for k in rows if rows[k]['group'] in 'MU']; o={}
X=[]
for k in I:
    h=nib.load(f'{R}/out/masks/{k}.nii.gz').header.get_zooms(); reg=load(f'{FP}/{k}_real.npz')[3]; X.append([float(h[2]),float(h[0]),reg.sum()*3.375e-6])
X=np.array(X); y=np.array([rows[k]['group']=='M' for k in I]).astype(float); Z=(X-X.mean(0))/X.std(0); o['cov']=dict(names=['grid z','pixel','region L'],named=np.median(X[y==1],0).tolist(),unnamed=np.median(X[y==0],0).tolist())
def ps(Z,y):
    A=np.c_[np.ones(len(Z)),Z,Z**2]; b=np.zeros(A.shape[1])
    for _ in range(50): p=1/(1+np.exp(-A@b)); b=b+np.linalg.solve((A*(p*(1-p))[:,None]).T@A+1e-4*np.eye(len(b)),A.T@(y-p)-1e-4*b)
    return np.clip(1/(1+np.exp(-A@b)),.02,.98)
def wauc(v,y,Z):
    p=ps(Z,y); a,b=v[y==1],v[y==0]; w=(p/(1-p))[y==0]; w=w/w.sum(); return float((((a[:,None]>b[None])+.5*(a[:,None]==b[None]))*w[None]).sum(1).mean())
g=np.random.default_rng(2712); m1,m0=np.where(y==1)[0],np.where(y==0)[0]
for n,f in (('mi',lambda r:r['mi']),('S',lambda r:r['dice_gr'])):
    v=np.array([f(rows[k]) for k in I]); B=[]
    for _ in range(2000): q=np.r_[g.choice(m1,len(m1)),g.choice(m0,len(m0))]; B.append(wauc(v[q],y[q],Z[q]))
    o[n]=dict(raw=float(auc(v[y==1],v[y==0])),adjusted=wauc(v,y,Z),lo=float(np.percentile(B,2.5)),hi=float(np.percentile(B,97.5)))
o['bound']={f'pi={p},named members={q}':round(.5+(.611-.5)/(q-p),3) for q in (1.,.8,.6) for p in (.2,.33,.5) if q>p}
E=[]
for grp in 'MUN':
    K=[k for k in rows if rows[k]['group']==grp]; T=g.choice(K,min(40,len(K)),replace=False)
    for k in T:
        _,_,_,reg=load(f'{FP}/{k}_real.npz'); own=dice(load(f'{FP}/{k}_gen_s0.npz')[1],load(f'{FP}/{k}_real.npz')[1]); gb=load(f'{FP}/{k}_gen_s0.npz')[1]; D=[]
        for j in g.choice([q for q in K if q!=k],5,replace=False):
            v=load(f'{FP}/{j}_real.npz')[2]; v=np.where(np.isfinite(v),v,0); w=ndi.zoom(v,[a/b for a,b in zip(reg.shape,v.shape)],order=1); 
            if w.shape!=reg.shape: continue
            t=np.quantile(w[reg],.95); D.append(dice(gb,(w>t)&reg))
        E.append((grp,own,float(np.mean(D))))
for grp in 'MUN': a=np.array([[x,z] for q,x,z in E if q==grp]); d=a[:,0]-a[:,1]; B=[np.median(d[g.integers(0,len(d),len(d))]) for _ in range(2000)]; o['mismatch_'+grp]=dict(n=len(a),own=float(np.median(a[:,0])),other=float(np.median(a[:,1])),diff=float(np.median(d)),lo=float(np.percentile(B,2.5)),hi=float(np.percentile(B,97.5)),higher=int((d>0).sum()))
json.dump(o,open(R+'/results/posthoc_fable.json','w'),indent=1); print(json.dumps(o,indent=1))
