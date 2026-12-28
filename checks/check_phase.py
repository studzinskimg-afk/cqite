"""Test phase minimization, constrained rates, singular rank and propagator claims.

Run locally with /usr/bin/python3 -B check.py > output.json. All comparisons
are computed directly from Hermitian matrices or real least-squares tangents.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import json
import sys
import time
import numpy as np

I, X, Y, Z = (np.array(m, dtype=complex) for m in (
    [[1,0],[0,1]], [[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]))
z0 = I[:, 0]
xp = (I[:, 0] + I[:, 1])/np.sqrt(2)
norm = np.linalg.norm
errors = {}
seed = 20261217
rng = np.random.default_rng(seed)


def check(name, actual, target, tol=4e-11):
    err = float(np.max(np.abs(actual-target)))
    errors[name] = max(err, errors.get(name, 0.0))
    assert err <= tol, (name, err, actual, target)


def real(v):
    return np.concatenate([v.real, v.imag], axis=0)


def mean(p, A):
    return np.vdot(p, A @ p).real


def rate(p, op, vel):
    return 2*np.vdot(op @ p, vel).real


def centered(p, op):
    return op - mean(p, op)*np.eye(len(p))


def herm(d):
    m = rng.normal(size=(d,d)) + 1j*rng.normal(size=(d,d))
    return (m+m.conj().T)/2


def exponential(h, A):
    lam, V = np.linalg.eigh(A)
    return (V*np.exp(-1j*h*lam)) @ V.conj().T


def columns(p, ops):
    return np.column_stack([op @ p for op in ops])


def fit(cols, target):
    return np.linalg.lstsq(real(cols), real(target), rcond=1e-12)[0]


def reference(p, H, Bs):
    C = columns(p, [centered(p,B) for B in Bs])
    grad = centered(p,H) @ p
    betas = fit(C, -grad)
    G = H + sum(b*B for b,B in zip(betas,Bs))
    tangent = -centered(p,G) @ p
    check("multiplier_normal_equations", real(C).T @ real(tangent), 0)
    check("norm_derivative", np.vdot(p,tangent), 0)
    check("exact_energy", rate(p,H,tangent), -2*norm(tangent)**2)
    return betas, G, tangent


def phase_trial(p, H, Bs, ops, alphas):
    beta, G, tangent = reference(p,H,Bs)
    f = norm(tangent)**2
    rho = np.outer(p,p.conj())
    Aex = -1j*(G @ rho-rho @ G)
    check("exact_unitary_tangent", -1j*Aex @ p, tangent)
    check("density_derivative", np.outer(tangent,p.conj())+np.outer(p,tangent.conj()),
          -1j*(Aex @ rho-rho @ Aex))
    Mcols = columns(p, ops)
    # Fit the physical velocity directly in a real Euclidean space.
    joint = fit(-1j*np.column_stack([Mcols,p]), tangent)
    astar = joint[-1]
    ystar = Mcols @ joint[:-1]+astar*p
    estar = norm(tangent+1j*ystar)**2
    check("horizontal", np.vdot(p,ystar), 0)
    C = columns(p, [centered(p,op) for op in ops])
    M = (C.conj().T @ C).real
    b = -2*(p.conj() @ G @ Mcols).imag
    a = 0.5*np.linalg.pinv(M, rcond=1e-12) @ b
    check("coordinates", C @ a, ystar)
    check("projective_squared_error", f-0.5*b @ a, estar)
    w = p-Mcols @ fit(Mcols,p)
    kappa = norm(w)**2
    def weighted_rate(y):
        return rate(p,H,-1j*y)+sum(b*rate(p,B,-1j*y) for b,B in zip(beta,Bs))
    gstar = weighted_rate(ystar)
    check("joint_rate", gstar, -2*f+2*estar)
    results = {}
    for alpha in (*alphas, astar):
        a0 = fit(-1j*Mcols, tangent+1j*alpha*p)
        y = Mcols @ a0+alpha*p
        e = norm(tangent+1j*y)**2
        m = np.vdot(p,y).real
        g = weighted_rate(y)
        check("shifted_vector", y-ystar, (alpha-astar)*w)
        check("mean", m, kappa*(alpha-astar))
        check("gap", e-estar, kappa*(alpha-astar)**2)
        check("gap_as_tangent_norm", e-estar, norm(y-ystar)**2)
        check("general_rate", g, e-f-norm(y)**2)
        check("optimized_rate", g, -2*f+2*e-2*alpha*m)
        check("rate_difference", gstar-g, -2*kappa*astar*(astar-alpha))
        if alpha == 0:
            assert -2*f-1e-10 <= gstar <= g+1e-10 <= 2e-10
        results[str(alpha)] = [e, rate(p,H,-1j*y)]
    return dict(kappa=kappa, optimal_phase=astar, joint_error=estar,
                joint_energy_rate=rate(p,H,-1j*ystar), alpha_error_and_rate=results)


def random_tests():
    for _ in range(12):
        d = 5
        p = rng.normal(size=d)+1j*rng.normal(size=d)
        p /= norm(p)
        H = herm(d)
        B, D = np.diag(rng.normal(size=d)), np.diag(rng.normal(size=d))
        Bs = [B, D, B+2*D]
        pool = [herm(d) for _ in range(4)]
        pool.append(pool[0]-pool[1])
        for extra in [[], [np.eye(d)], [np.outer(p,p.conj())]]:
            phase_trial(p,H,Bs,pool+extra,[-2.2,0.,0.15,1.9])


def rank_change():
    v, v1, v2 = np.eye(3,dtype=complex)
    s, a = (v1+v2)/np.sqrt(2),(v1-v2)/np.sqrt(2)
    H = np.outer(v,a)+np.outer(a,v)+np.outer(s,s)
    B = np.diag([0,1,-1])
    history = []
    for t in (0.,4.,8.,12.):
        c = 1/np.sqrt(1+np.exp(-2*t))
        u = np.exp(-t)*c
        p = c*v+u*s
        beta, _, tangent = reference(p,H,[B])
        check("rank_change_solution", tangent, c*u**2*v - c**2*u*s)
        check("rank_change_multiplier", beta[0]*u, -c)
        check("rank_change_expectation", mean(p,B), 0)
        history.append([t,beta[0],norm(tangent)])
    beta, _, tangent = reference(v,H,[B])
    check("limit_vector", tangent, -a)
    return dict(time_beta_norm=history, limit_beta=beta[0], limit_tangent_norm=norm(tangent))


def constraints():
    # A regular constraint can fail under a projected tangent.
    p = xp
    beta, _, tangent = reference(p,Y+2*Z,[Z])
    P = Y+Z
    a = fit(columns(p,[-1j*P]),tangent)[0]
    vel = -1j*a*P @ p
    dB, dH = rate(p,Z,vel), rate(p,Y+2*Z,vel)
    check("nonconserving_tangent", np.array([beta[0],a,dB,dH]), np.array([-2,-.5,1,1]))
    # A first-order preserving tangent can drift under its own exact exponential.
    B = X+Z
    _, _, tangent = reference(p,Y,[B])
    a2 = fit(columns(p,[-1j*Z]),tangent)[0]
    initial_rate = rate(p,B,-1j*a2*Z @ p)
    h = .2
    at_h = mean(exponential(h,a2*Z) @ p,B)
    check("preserving_tangent", initial_rate, 0)
    check("drifting_step", at_h, np.cos(2*h))
    return dict(first=dict(beta=beta[0],field=a,dB=dB,dH=dH),
                second=dict(field=a2,dB=initial_rate,B_initial=mean(p,B),h=h,B_final=at_h))


def propagation():
    # Analytic normalized imaginary time for H=X, piecewise constant
    # noncommuting unitary controls and arbitrary piecewise phase rates.
    def state(t):
        return np.array([np.cosh(t),-np.sinh(t)])/np.sqrt(np.cosh(2*t))
    steps = [(.21, .4*X+.8*Z, -.8),(.30, .3*Y-.4*X, .1)]
    nodes, weights = np.polynomial.legendre.leggauss(16)
    right = I.copy()
    integral = np.zeros(2,dtype=complex)
    bound = 0.
    T = sum(dt for dt,_,_ in steps)
    end = T
    for dt,A,alpha in reversed(steps):
        for q,w in zip(nodes,weights):
            u = .5*dt*(1+q)
            p = state(end-dt+u)
            G0 = centered(p,X)
            residual = (G0-1j*(A+alpha*I)) @ p
            U = right @ exponential(dt-u,A+alpha*I)
            integral -= .5*dt*w*(U @ residual)
            bound += .5*dt*w*norm((G0-1j*centered(p,A)) @ p)
        right = right @ exponential(dt,A+alpha*I)
        end -= dt
    check("duhamel", state(T)-right @ z0, integral)
    distance = np.sqrt(2-2*abs(np.vdot(state(T),right @ z0)))
    assert distance <= bound+1e-12
    split = []
    for n in (4,8,16,32):
        h = T/n
        S = exponential(.5*h,X) @ exponential(h,Z) @ exponential(.5*h,X)
        gap = norm(np.linalg.matrix_power(S,n)-exponential(T,X+Z),ord=2)
        split.append([n,gap])
    assert all(3.9 < a[1]/b[1] < 4.1 for a,b in zip(split,split[1:]))
    return dict(Bures=distance,integral_bound=bound,Strang_n_error=split)


if __name__ == "__main__":
    random_tests()
    result = dict(seed=seed,numpy=np.__version__,python=sys.version.split()[0],
                  random_configuration_count=36,
                  arbitrary_phase=phase_trial(z0,X,[I],[I+Y],[-2,0,2]),
                  singular_limit=rank_change(),constraint_examples=constraints(),
                  propagation=propagation(),max_abs_defects=errors)
    result["process_cpu_seconds"] = time.process_time()
    print(json.dumps(result, indent=2))
