"""Independent off-diagonal H4 check. Only input is data/h4_input.npz."""

import csv
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "appendix_b"
DATA = HERE.parent / "data/h4_input.npz"
DT = 0.02
TOL = 2.0e-14
with np.load(DATA, allow_pickle=False) as data:
    masks = list(map(int, data["determinants"]))
    sector = [k for k, m in enumerate(masks) if (m & 15).bit_count() == 2]
    inv = {masks[k]: a for a, k in enumerate(sector)}
    n = len(inv)
    assert n == 36 and all(m.bit_count() == 4 for m in masks)
    H, evec = np.linalg.eigh(data["hamiltonian"])
    fci = float(H[0])
    target = data["targets"]
    fci_occ = data["number_diagonals"].T @ abs(evec[:, 0]) ** 2
    assert np.max(abs(fci_occ - target)) < 1.0e-12
    assert (
        np.max(abs(data["hamiltonian"][np.ix_(sector, list(set(range(70)) - set(sector)))]))
        < 1.0e-13
    )
    H = data["hamiltonian"][np.ix_(sector, sector)]
    N = data["number_diagonals"][sector, :].astype(float)
    archive_init = data["initial_state"][sector]
assert np.max(abs(H - H.T.conj())) < 1.0e-13
assert np.array_equal(N, [[(m & (17 << k)).bit_count() for k in range(4)] for m in inv])
a, b, c = target[:3]
weights = np.array(
    [(a + 2 * b - 2 * c - 2) / 4, (a + 2 * c - 2) / 2, (6 - a - 2 * b - 2 * c) / 4, 1 - a / 2]
)
psi0 = np.zeros(n, complex)
for (up, dn), weight, ph in zip(
    [(3, 3), (3, 5), (9, 9), (6, 10)], weights, [0, 7 * np.pi / 20, 0, 0]
):
    psi0[inv[up + 16 * dn]] = np.sqrt(weight) * np.exp(1j * ph)
assert np.max(abs(abs(archive_init) - abs(psi0))) < 1.0e-13
assert np.max(abs(N.T @ abs(psi0) ** 2 - target)) < TOL
assert abs(np.vdot(psi0, H @ psi0).real + 3.162332535639) < 1.0e-12


def number_transfer(i, j):
    mtx = np.zeros((n, n))
    for m, k in inv.items():
        if m & (1 << j) and not m & (1 << i):
            q = m ^ (1 << j)
            parity = (q % (1 << i)).bit_count() + (q % (1 << j)).bit_count()
            mtx[inv[q + (1 << i)], k] = (-1) ** parity
    return mtx


# Store anti-Hermitian generators K=-iP.
K = []
for i, j in combinations(range(8), 2):
    if i // 4 == j // 4:
        T = number_transfer(i, j)
        K.extend([-1j * (T + T.T), T - T.T])
K = np.array(K)
assert len(K) == 24 and np.max(abs(K + K.conj().transpose(0, 2, 1))) == 0
K2 = K @ K
assert np.max(abs(K2 @ K + K)) == 0
order = list(range(24)) + list(reversed(range(23)))


def rotate(psi, angles):
    # exp(t K) = I + sin(t) K + (1 - cos(t)) K^2
    half = angles * 0.5
    half[-1] *= 2
    sn, cm = np.sin(half), 2 * np.sin(half * 0.5) ** 2
    for j in order:
        psi = psi + (sn[j] * (K[j] @ psi) + cm[j] * (K2[j] @ psi))
    return psi / np.linalg.norm(psi)


def real(z):
    return np.concatenate([z.real, z.imag], axis=0)


def svd(A):
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    r = np.sum(s > max(1e-12, 1e-10 * s[0]))
    return U[:, :r], s[:r], Vh[:r].T


def occ_err(psi):
    return N.T @ abs(psi) ** 2 - target


def restore(psi):
    err = occ_err(psi)[:3]
    start = np.max(abs(err))
    halves = 0
    for it in range(31):
        if np.max(abs(err)) <= TOL:
            return psi, float(start), it, halves
        cols = (K @ psi).T
        C = real(cols - np.outer(psi, psi.conj() @ cols))
        U, s, V = svd(C)
        L = 2 * real(psi[:, None] * N[:, :3]).T @ U
        q = -np.linalg.pinv(L, rcond=1e-12) @ err
        step = V @ (q / s)
        for _ in range(31):
            trial = rotate(psi, step)
            new = occ_err(trial)[:3]
            if np.max(abs(new)) < np.max(abs(err)):
                psi, err = trial, new
                break
            halves += 1
            step *= 0.5
        else:
            raise RuntimeError(("backtrack", err))
    raise RuntimeError(("correction", err))


def measure(psi, joint):
    Hpsi = H @ psi
    energy = float(np.vdot(psi, Hpsi).real)
    h = real(Hpsi - energy * psi)
    X = real(psi[:, None] * (N[:, :3] - (abs(psi) ** 2 @ N[:, :3])))
    beta = -np.linalg.pinv(X.T @ X, rcond=1e-12) @ (X.T @ h)
    t = -h - X @ beta
    W = real((K @ psi).T)
    phase = real(-1j * psi)
    U, s, V = svd(W)
    Uj, sj, Vj = svd(np.column_stack([W, phase]))
    distance = np.linalg.norm(phase - U @ (U.T @ phase))
    a0 = V @ ((U.T @ t) / s)
    aj = Vj @ ((Uj.T @ t) / sj)
    y0 = W @ a0
    yj = W @ aj[:-1] + aj[-1] * phase
    eps0 = np.linalg.norm(t - y0)
    epsj = np.linalg.norm(t - yj)
    C = W - np.outer(phase, phase @ W)
    Uc, sc, Vc = svd(C)
    resp = 2 * X.T @ Uc
    sv_resp = np.linalg.svd(resp, compute_uv=False)
    coeff = aj[:-1] if joint else a0
    stats = {
        "energy": energy,
        "identity_distance": distance,
        "phase_zero_mean": phase @ y0,
        "phase_joint": aj[-1],
        "resid_zero": eps0,
        "resid_joint": epsj,
        "squared_gain": eps0**2 - epsj**2,
        "gain_check": abs((eps0**2 - epsj**2) - np.linalg.norm(y0 - yj) ** 2),
        "centered_check": np.linalg.norm(yj - Uc @ (Uc.T @ t)),
        "n0_rate_max": np.max(abs(2 * X.T @ y0)),
        "nj_rate_max": np.max(abs(2 * X.T @ yj)),
        "dE0": 2 * h @ y0,
        "dEj": 2 * h @ yj,
        "raw_rank": len(s),
        "joint_rank": len(sj),
        "raw_min_kept": s[-1],
        "joint_min_kept": sj[-1],
        "response_rank": np.sum(sv_resp > sv_resp[0] * 1.0e-12),
        "response_min": sv_resp[-1],
        "max_err3": np.max(abs(occ_err(psi)[:3])),
        "max_err4": np.max(abs(occ_err(psi))),
        "max_coeff": np.max(abs(coeff)),
    }
    return coeff, {key: float(v) for key, v in stats.items()}


# Complete both runs before reading any reference energies.
STEPS = 10000
REF = HERE / "reference/h4_phase_0.02_200_1.09956"


def run_long(joint):
    psi = psi0.copy()
    rows = []
    trial, its, halves = 0.0, 0, 0
    for k in range(STEPS + 1):
        a, stats = measure(psi, joint)
        rows.append(
            dict(
                step=k,
                time=DT * k,
                incoming_trial_error=trial,
                iterations=its,
                halvings=halves,
                **stats,
            )
        )
        if k < STEPS:
            psi, trial, its, halves = restore(rotate(psi, DT * a))
    return rows, psi


def compare(rows, name):
    f = REF / (name + ".csv")
    with f.open() as fp:
        ref = list(csv.DictReader(fp))
    assert len(rows) == len(ref) == STEPS + 1
    assert all(
        int(x["k"]) == k and abs(float(x["tau"]) - DT * k) < 1.0e-10 for k, x in enumerate(ref)
    )
    err = np.abs([float(x["energy"]) - r["energy"] for x, r in zip(ref, rows)])
    ranges = {key: [min(r[key] for r in rows), max(r[key] for r in rows)] for key in rows[0]}
    return dict(
        final_energy=rows[-1]["energy"],
        max_abs_E_error=float(err.max()),
        time_max_error=DT * int(np.argmax(err)),
        ranges=ranges,
        time_min_distance=min(rows, key=lambda r: r["identity_distance"])["time"],
        max_E_increase=float(max(np.diff([r["energy"] for r in rows]))),
        file_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    z, zpsi = run_long(False)
    j, jpsi = run_long(True)
    de = np.array([a["energy"] - b["energy"] for a, b in zip(z, j)])
    nonzero = np.flatnonzero(abs(de) > 1.0e-12)
    crossings = [
        (int(left), int(right))
        for left, right in zip(nonzero, nonzero[1:])
        if de[left] * de[right] < 0
    ]
    report = dict(
        python=sys.version,
        numpy=np.__version__,
        dt=DT,
        steps=STEPS,
        input_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
        ordinary=compare(z, "ordinary"),
        joint=compare(j, "joint"),
        crossings=[
            dict(
                bracket=[left * DT, right * DT],
                gaps=[de[left], de[right]],
                estimate=DT * (left - de[left] * (right - left) / (de[right] - de[left])),
            )
            for left, right in crossings
        ],
        max_difference=dict(time=int(np.argmax(de)) * DT, gap=max(de)),
        min_difference=dict(time=int(np.argmin(de)) * DT, gap=min(de)),
        final_gap=de[-1],
        final_overlap_sq=abs(np.vdot(zpsi, jpsi)) ** 2,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name in ("ordinary", "joint"):
        r = report[name]
        print(name, {left: v for left, v in r.items() if left not in ("ranges", "file_sha256")})
        print(
            {
                left: r["ranges"][left]
                for left in (
                    "identity_distance",
                    "raw_rank",
                    "joint_rank",
                    "response_rank",
                    "raw_min_kept",
                    "joint_min_kept",
                    "centered_check",
                    "max_err4",
                    "iterations",
                    "halvings",
                )
            }
        )
    print("Crossings", len(crossings), report["crossings"][:3])
    print(
        {
            left: report[left]
            for left in ("max_difference", "min_difference", "final_gap", "final_overlap_sq")
        }
    )

    assert max(report[name]["max_abs_E_error"] for name in ("ordinary", "joint")) < 1e-9
