"""Recompute all spin curves from two-component wavefunctions and real least squares."""
from pathlib import Path
import os, re, math
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
figs=Path(__file__).resolve().parents[1]/'reference'/'figures'
X,Y,Z,I=map(lambda a:np.array(a,complex),([[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]],np.eye(2)))
def ev(v,A):
    return np.vdot(v,A@v).real
def ket(x,y,z):
    return np.array([1+z,x+1j*y])/math.sqrt(2*(1+z))
def exact(H,v,t):
    e,U=np.linalg.eigh(H)
    w=U@(np.exp(-t*(e-e[0]))*(U.conj().T@v))
    return w/np.linalg.norm(w)
def fit(H,v,pool,alpha=0):
    d=ev(v,H)*v-H@v
    B=np.stack([-1j*A@v for A in pool],axis=1)
    target=d+1j*alpha*v
    c=np.linalg.lstsq(np.vstack([B.real,B.imag]),np.r_[target.real,target.imag],rcond=1e-13)[0]
    residual=B@c-target
    err=np.vdot(residual,residual).real
    rate=2*np.vdot(H@v,B@c).real
    cent=err-abs(np.vdot(v,residual))**2
    return c,err,rate,cent
def calc(t):
    m,R=.8,.6
    v=ket(-R*math.tanh(2*R*t),m,R/math.cosh(2*R*t))
    q=exact(X,ket(0,m,R),t)
    for w,axes in ((v,[X,Y]),(q,[X,Y,I])):
        c,err,rate,_=fit(X,w,axes)
        assert abs(err-(m*m if w is v else 0))<1e-11
        assert abs(rate+2*(R/math.cosh(2*R*t) if w is v else 1/math.cosh(2*t))**2)<1e-11
    limits=[ev(w,A) for A in (I+X,(I-X)/2,Y) for w in (v,q)]
    H=X-.75*Z-.5*I
    q=exact(H,np.array([2,1j])/math.sqrt(5),t)
    v,p=[ket(-.8*math.tanh(k*t),.8/math.cosh(k*t),.6) for k in (1.6,2.5)]
    a,b,c=fit(H,v,[Z]),fit(H,p,[Z,I]),fit(H,q,[X,Y,Z])
    e,f=fit(H,q,[Z]),fit(H,q,[Z,I])
    paths=[ev(w,H) for w in (v,p,q)]+[a[2],b[2],c[2],a[1],b[1],a[3]]
    paths+=[np.linalg.norm(w-q*np.vdot(q,w)/abs(np.vdot(q,w))) for w in (v,p)]
    generators=[*c[0],*a[0],*b[0],e[1],f[1],e[3],e[2],f[2],c[2]]
    return limits,paths,generators
for k,name in enumerate(('limits','paths','generators')):
    plots=re.findall(r'coordinates\s*\{([^}]+)\}',(figs/f'spin_{name}.tex').read_text())
    ts=np.linspace(0,3 if k==0 else 1.6,111 if k==0 else 81)
    obs=np.array([re.findall(r'\(([^,]+),([^\)]+)\)',p) for p in plots],float)
    pred=np.array([calc(t)[k] for t in ts]).T
    dx=max(abs(obs[:,:,0]-ts).ravel())
    dy=max(abs(obs[:,:,1]-pred).ravel())
    print(name,pred.shape,pred.size,'max |dx|, |dy|',dx,dy)
    assert dx<5.1e-8 and dy<5.1e-8
l,r=0.,1.
for _ in range(60):
    t=(l+r)/2
    if math.cosh(1.6*t)/math.cosh(2.5*t)>.8:l=t
    else:r=t
print('crossing',t,-2/math.cosh(2.5*t)**2)
w=ket(0,1,0)
for alpha in [0,.5,1]:
    print('fixed phase',alpha,'(coeff., squared error)',fit(X+.75*Z,w,[X],alpha)[:2])
# Axis-pool formula, including equatorial and polar rank deficiencies.
rng=np.random.default_rng(42)
samples=[np.array([1.,0.,0.]),np.array([0.,.6,.8]),np.array([.6,.8,0.]),np.array([0.,0.,1.]),np.array([0.,0.,-1.])]
samples += [r/np.linalg.norm(r) for r in rng.normal(size=(12,3))]
for r in samples:
    w=ket(*r) if r[2]>-1 else np.array([0.,1.])
    for delta in (-.75,0,.2):
        H=X+delta*Z
        v=np.cross([1,0,delta],r)
        for mask in range(1,8):
            idx=[j for j in range(3) if (mask>>j)&1]
            axes=[[X,Y,Z][j] for j in idx]
            a,b=fit(H,w,axes),fit(H,w,axes+[I])
            den=1-r[idx]@r[idx]
            gain=0. if den<1e-14 else (v[idx]@r[idx])**2/den
            assert np.allclose([a[1]-b[1],a[2]-b[2]],[gain,2*gain],atol=1e-11,rtol=0)
print('Axis cases checked',len(samples)*3*7)
