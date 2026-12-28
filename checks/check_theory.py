"""Small independent checks on the revised manuscript. Run with Python and NumPy."""
import numpy as np
rng = np.random.default_rng(20261217)
def real(z):
    return np.concatenate((z.real,z.imag))
def hermitian(n):
    z=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    return (z+z.conj().T)/2
def sq(x):
    return x@x
def solve(a,b):
    return np.linalg.lstsq(a,b,rcond=1e-12)[0]
worst=0.
def check(left,right):
    global worst
    err=np.max(np.abs(left-right))
    worst=max(err,worst)
    assert err<1e-10, (left,right)
for k in range(24):
    n=5
    p=rng.normal(size=n)+1j*rng.normal(size=n)
    p/=np.linalg.norm(p)
    rho=np.outer(p,p.conj())
    I=np.eye(n)
    H=hermitian(n)
    B=np.diag([0,0,1,1,1])
    constraints=[B, 2*B+I]
    def mean(X):
        return np.vdot(p,X@p).real
    def centered(X):
        return X-mean(X)*I
    N=np.column_stack([real(centered(X)@p) for X in constraints])
    h=real(-centered(H)@p)
    bet=solve(N,h)
    G=H+sum(t*X for t,X in zip(bet,constraints))
    u=real(-centered(G)@p)
    check(N.T@u,0)
    A=-1j*(G@rho-rho@G)
    check(real(-1j*A@p),u)
    pool=[hermitian(n)*(B.diagonal()[:,None]==B.diagonal()) for j in range(3)]
    if k%2: pool.append(pool[0]-pool[1])
    if k%3==0: pool.append(I)
    D=np.column_stack([real(-1j*X@p) for X in pool])
    C=np.column_stack([real(-1j*centered(X)@p) for X in pool])
    b=np.array([-2*np.vdot(p,G@X@p).imag for X in pool])
    v=real(-1j*p)
    M=C.T@C
    coeff=.5*solve(M,b)
    y=C@coeff
    F=np.column_stack([D,v])
    joint=solve(F,u)
    check(y,F@joint)
    r=sq(y-u)
    check(r,sq(u)-.5*b@coeff)
    rate=lambda x:-2*h@x
    check(rate(u),-2*sq(u))
    for a in (0.,-0.8,1.3):
        q=D@solve(D,u-a*v)+a*v
        gap=sq(q-u)-r
        check(gap,sq(y-q))
        check(rate(q),rate(u)+2*sq(q-u)-2*a*(q@v))
        if a==0:
            check(rate(q)-rate(y),2*gap)
            assert (abs(q@v)<1e-8)==(gap<1e-12)
        else:
            check((rate(q)-rate(y))*(joint[-1]-a),2*joint[-1]*gap)
print('24 constrained matrix tests passed. Largest absolute discrepancy',worst)
# Fixed nonzero phase rates can have the same admissible component yet larger loss.
p=np.array([1.,0.])
X=np.array([[0,1],[1,0]])
Y=np.array([[0,-1j],[1j,0]])
for a in (0.,1.):
    c=solve(real(-1j*X@p)[:,None],real(-Y@p+1j*a*p))[0]
    check(c,1.)
    check(sq(real(-Y@p+1j*(c*X@p+a*p))),a*a)
print('Fixed-phase counterexample confirmed at alpha = 0 and 1.')
