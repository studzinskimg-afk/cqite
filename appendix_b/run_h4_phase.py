"""Constrained H4. Fit the same hopping pool with a fixed or a free phase rate.
Run from the repository root with python -m appendix_b.run_h4_phase.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import h4_occupation_constrained_cqite as cq
import h4_selfcontained_core as core

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs" / "appendix_b"


def inputs(phase):
    with np.load(ROOT / "data/h4_input.npz", allow_pickle=False) as data:
        dets = list(map(int, data["determinants"]))
        rows = [i for i, d in enumerate(dets) if (d & 15).bit_count() == 2]
        H = data["hamiltonian"][np.ix_(rows, rows)]
        n = data["number_diagonals"][rows]
        targets = data["targets"]
        x = data["initial_state"].astype(complex)
        assert np.array_equal(np.flatnonzero(x), [9, 10, 27, 43])
        x[10] *= np.exp(1j * phase)
        x = x[rows] / np.linalg.norm(x)
        assert max(abs(cq.occupations(x, n) - targets)) < 2e-14
    # Fixed M_S=0, ordered as in the full singles pool. Store -i times each P.
    dets = tuple(dets[i] for i in rows)
    index = {d: i for i, d in enumerate(dets)}
    pool = []
    for i, j in itertools.combinations(range(8), 2):
        if i // 4 != j // 4:
            continue
        T = core._operator_matrix(dets, index, ((False, j), (True, i)))
        pool.extend((-1j * (T + T.T), T - T.T))
    assert len(pool) == 24 and len(x) == 36
    return H, n, targets, x, np.array(pool)


def diagnostics(x, H, n, P):
    # All comparisons here use the SAME ket, even along different trajectories.
    raw = cq.real_components((P @ x).T)
    phase = cq.real_components(-1j * x)
    u, s, _ = np.linalg.svd(raw, full_matrices=False)
    assert s[-1] > 1e-10 * s[0]
    dist = np.linalg.norm(phase - u @ (u.T @ phase))
    zero, f = cq.fit_generator(x, H, n, P, metric="nonbures")
    joint, g = cq.fit_generator(x, H, n, P, metric="bures")
    mean = phase @ (raw @ zero)
    gain = f["objective_residual"] ** 2 - g["objective_residual"] ** 2
    # Directly solve for all the coefficients, including the identity.
    beta = f["beta"]
    G = H + np.diag(n[:, :3] @ beta)
    rhs = cq.real_components(x * np.vdot(x, G @ x).real - G @ x)
    extended = np.column_stack((raw, phase))
    a = np.linalg.lstsq(extended, rhs, rcond=1e-10)[0]
    check = np.linalg.norm(extended @ a - (raw @ joint - phase * (phase @ (raw @ joint))))
    assert check < 1e-10 and abs(gain - (mean / dist) ** 2) < 1e-10
    return (
        dist,
        s[-1],
        mean,
        gain,
        f["residual"] ** 2,
        g["residual"] ** 2,
        f["uncorrected_pool_constraint_derivative"],
        g["uncorrected_pool_constraint_derivative"],
        check,
    )


def run(step, end, phase, dest):
    H, n, b, x0, P = inputs(phase)
    plans = cq.rotation_plan(P)
    steps = round(end / step)
    assert abs(steps * step - end) < 1e-12
    e, U = np.linalg.eigh(H)
    assert abs(e[0] + 3.524884489458) < 6e-13
    dest.mkdir(parents=True, exist_ok=True)
    stats = dict(step=step, end=end, phase=phase, ground=float(e[0]), steps=steps)
    for name, metric in [("ordinary", "nonbures"), ("joint", "bures")]:
        x = x0.copy()
        raw_error, iterations = 0.0, 0
        rows = []
        for k in range(steps + 1):
            values = diagnostics(x, H, n, P)
            E = np.vdot(x, H @ x).real
            err = max(abs(cq.occupations(x, n) - b))
            assert err < 2.2e-14
            rows.append(
                (
                    k,
                    k * step,
                    E,
                    1000 * (E - e[0]),
                    abs(np.vdot(U[:, 0], x)) ** 2,
                    err,
                    raw_error,
                    iterations,
                    *values,
                )
            )
            if k == steps:
                break
            x, info = cq.constrained_step(x, H, n, b, P, plans, step, metric=metric)
            assert info["substeps"] == 1
            raw_error, iterations = info["raw_drift"], info["correction_iterations"]
        keys = "k tau energy gap_mEh fidelity occupation_error trial_drift corrections distance_I smin mean_ordinary gain centered_ordinary_sq joint_sq drift_rate_ordinary drift_rate_joint explicit_I_defect".split()
        with (dest / (name + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(keys)
            writer.writerows(rows)
        v = dict(zip(keys, np.array(rows).T))
        stats[name] = {
            "energy": float(E),
            "distance_min": min(v["distance_I"]),
            "smin": min(v["smin"]),
            "max_trial": max(v["trial_drift"]),
            "max_corrected": max(v["occupation_error"]),
            "iterations": int(sum(v["corrections"])),
            "max_explicit_I_defect": max(v["explicit_I_defect"]),
        }
        print(name, stats[name], flush=True)
    (dest / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=0.02)
    parser.add_argument("--end", type=float, default=10)
    parser.add_argument(
        "--phase", type=float, default=7 * np.pi / 20, help="initial relative phase, radians"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (
        not np.all(np.isfinite([args.step, args.end, args.phase]))
        or args.step <= 0
        or args.end <= 0
    ):
        parser.error("Use positive finite times and a finite initial phase.")
    if abs(round(args.end / args.step) * args.step - args.end) > 1e-12:
        parser.error("--end must be an integer multiple of --step")
    output = args.out or OUTPUTS / f"h4_phase_{args.step:g}_{args.end:g}_{args.phase:.6g}"
    with threadpool_limits(limits=1):
        run(args.step, args.end, args.phase, output)
