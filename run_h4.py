#!/usr/bin/env python3
"""Run the paper's complex-initial-state H4 occupation-constrained benchmark.

The numerical fit, symmetric product, and same-pool occupation correction are
provided by the unchanged h4_occupation_constrained_cqite.py implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

import h4_occupation_constrained_cqite as cq
import h4_selfcontained_core as core


ROOT = Path(__file__).resolve().parent
PHASES = np.array([0.0, 7 * np.pi / 20, 0.0, 0.0])
SUPPORT = np.array([9, 10, 27, 43])
SHARED_FIELDS = (
    "time", "hamiltonian", "determinants", "number_diagonals", "targets",
    "ground_state", "initial_state", "initial_phases",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def positive_float(value):
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return result


def load_input(path):
    with np.load(path, allow_pickle=False) as saved:
        h = saved["hamiltonian"].copy()
        dets = saved["determinants"].copy()
        numbers = saved["number_diagonals"].copy()
        targets = saved["targets"].copy()
        ground = saved["ground_state"].copy()
        initial = saved["initial_state"].astype(complex, copy=True)
    if h.shape != (70, 70) or numbers.shape != (70, 4):
        raise ValueError("The input must describe the full 70-dimensional N=4 space.")
    if dets.shape != (70,) or ground.shape != (70,) or targets.shape != (4,):
        raise ValueError("Invalid determinant, ground-state, or occupation dimensions.")
    if initial.shape != (70,) or not np.array_equal(np.flatnonzero(initial), SUPPORT):
        raise ValueError("The real input state must have support [9, 10, 27, 43].")
    if np.max(np.abs(initial.imag)) > 1e-14 or np.min(initial[SUPPORT].real) <= 0:
        raise ValueError("The input must contain positive real initial coefficients.")
    probabilities = np.abs(initial[SUPPORT]) ** 2
    initial[SUPPORT] *= np.exp(1j * PHASES)
    initial /= np.linalg.norm(initial)
    if np.max(np.abs(cq.occupations(initial, numbers) - targets)) >= 2e-14:
        raise ValueError("The input state does not satisfy the occupation constraints.")
    return h, dets, numbers, targets, ground, initial, probabilities


def run(name, input_path, output_dir, steps=10000, delta_tau=0.02, compiled=False):
    """Run one pool, retaining the original benchmark's coefficient diagnostics."""
    if steps <= 0 or not np.isfinite(delta_tau) or delta_tau <= 0:
        raise ValueError("steps and delta_tau must be positive.")
    started = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    h, dets, numbers, targets, ground, initial, probabilities = load_input(input_path)
    sector = SimpleNamespace(
        determinants=tuple(map(int, dets)),
        determinant_index={int(det): index for index, det in enumerate(dets)},
    )
    ps, psd, _, _ = core.build_spin_orbital_generator_pools(sector)
    pool = -1j * (ps if name == "singles" else psd)
    del ps, psd
    plans = cq.rotation_plan(pool)
    reduction = cq.symmetry_reduction(pool, dets)
    original_fit = cq.fit_generator
    original_product = cq.symmetric_product
    product_source = None

    def recorded_fit(*args, **kwargs):
        coefficients, diagnostics = original_fit(*args, **kwargs)
        diagnostics["coefficients"] = coefficients.copy()
        return coefficients, diagnostics

    states = np.empty((steps + 1, len(initial)), complex)
    states[0] = initial
    state = initial.copy()
    diagnostics = []
    try:
        if compiled:
            import compiled_products
            cq.symmetric_product = compiled_products.symmetric_product
            product_source = Path(compiled_products.__file__)
        cq.fit_generator = recorded_fit
        for step in range(steps):
            try:
                state, row = cq.constrained_step(
                    state, h, numbers, targets, pool, plans, delta_tau,
                    reduction=reduction, metric="bures",
                )
            except Exception:
                np.savez_compressed(
                    output_dir / f"{name}_failure.npz", step=step,
                    states=states[:step + 1], initial=initial, hamiltonian=h,
                    targets=targets, number_diagonals=numbers,
                )
                raise
            states[step + 1] = state
            diagnostics.append(row)
            if (step + 1) % 500 == 0 or step + 1 == steps:
                print(
                    f"{name}: {step + 1}/{steps}; E={np.vdot(state, h @ state).real:.12f}; "
                    f"occupation error={np.max(np.abs(cq.occupations(state, numbers) - targets)):.3e}; "
                    f"elapsed={time.perf_counter() - started:.1f}s", flush=True,
                )
        _, final_fit = recorded_fit(state, h, numbers, pool, reduction=reduction, metric="bures")
    finally:
        cq.fit_generator = original_fit
        cq.symmetric_product = original_product

    fits = diagnostics + [final_fit]
    norms = np.sum(np.abs(states) ** 2, axis=1)
    measured = np.abs(states) ** 2 @ numbers
    energy = np.einsum("ni,ij,nj->n", states.conj(), h, states, optimize=True).real
    fields = dict(states=states, occupations=measured, energy=energy)
    for field in ("coefficients", "residual", "objective_residual", "speed", "beta", "pool_tangent_rank"):
        fields[field] = np.asarray([row[field] for row in fits])
    for field in ("raw_drift", "correction_iterations", "correction_norm", "substeps",
                  "uncorrected_pool_constraint_derivative"):
        fields[field] = np.asarray([row[field] for row in diagnostics])
    populations = np.asarray([(int(det) & 15).bit_count() for det in dets])
    ground_energy = float(np.vdot(ground, h @ ground).real)
    source_paths = [Path(__file__), Path(cq.__file__), Path(core.__file__)]
    if product_source is not None:
        source_paths.append(product_source)
    report = dict(
        pool=name, raw_generator_count=len(pool),
        initial_phases_radians=PHASES.tolist(), phase_angles=["0", "7*pi/20", "0", "0"],
        initial_probabilities=probabilities.tolist(), initial_energy_Eh=float(energy[0]),
        ground_energy_Eh=ground_energy, final_energy_Eh=float(energy[-1]),
        final_energy_error_Eh=float(energy[-1] - ground_energy),
        maximum_occupation_error=float(np.max(np.abs(measured - targets))),
        maximum_normalized_occupation_error=float(np.max(np.abs(measured / norms[:, None] - targets))),
        maximum_norm_error=float(np.max(np.abs(norms - 1))),
        maximum_outside_initial_magnetization_amplitude=float(np.max(np.abs(states[:, populations != 2]))),
        maximum_imaginary_amplitude=float(np.max(np.abs(states.imag))),
        final_projective_residual_Eh=float(final_fit["residual"]),
        final_velocity_norm_Eh=float(final_fit["speed"]),
        largest_energy_increase_Eh=float(max(0.0, np.max(np.diff(energy)))),
        initial_spin_orbital_1rdm_eigenvalues=np.linalg.eigvalsh(cq.one_rdm(initial, sector)).tolist(),
        final_spin_orbital_1rdm_eigenvalues=np.linalg.eigvalsh(cq.one_rdm(state, sector)).tolist(),
        ground_spin_orbital_1rdm_eigenvalues=np.linalg.eigvalsh(cq.one_rdm(ground, sector)).tolist(),
        total_accepted_substeps=int(np.sum(fields["substeps"])),
        total_correction_iterations=int(np.sum(fields["correction_iterations"])),
        occupation_targets=targets.tolist(), delta_tau_Eh_inv=delta_tau, steps=steps,
        final_tau_Eh_inv=delta_tau * steps, constraint_tolerance=cq.CONSTRAINT_TOLERANCE,
        svd_rcond=cq.SVD_RCOND,
        implementation="Covariance fit, full Hermitian pool, exact magnetization block evaluation, "
                       "symmetric product predictor, same-pool unitary occupation enforcement.",
        input_sha256=sha(input_path),
        product_evaluation="Compiled ordered rotation product" if compiled else "Original NumPy ordered rotation product",
        source_sha256={path.name: sha(path) for path in source_paths},
        software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        elapsed_seconds=time.perf_counter() - started,
    )
    data = dict(
        time=np.arange(steps + 1) * delta_tau, hamiltonian=h, determinants=dets,
        number_diagonals=numbers, targets=targets, ground_state=ground,
        initial_state=initial, initial_phases=PHASES, **fields,
    )
    np.savez_compressed(output_dir / f"{name}_run.npz", **data)
    (output_dir / f"{name}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def combine(output_dir):
    """Combine matching run files; derive the grid from their saved metadata."""
    output_dir = Path(output_dir)
    reports = {}
    combined = {}
    for name in ("singles", "sd"):
        report = json.loads((output_dir / f"{name}_report.json").read_text(encoding="utf-8"))
        with np.load(output_dir / f"{name}_run.npz", allow_pickle=False) as saved:
            grid = saved["time"]
            steps = len(grid) - 1
            dt = float(report["delta_tau_Eh_inv"])
            if (steps < 1 or report["steps"] != steps or not np.isfinite(dt) or dt <= 0
                    or not np.allclose(grid, np.arange(steps + 1) * dt, rtol=0, atol=1e-12)
                    or not np.isclose(report["final_tau_Eh_inv"], grid[-1], rtol=0, atol=1e-12)):
                raise ValueError(f"Inconsistent saved time grid for {name}.")
            for key in saved.files:
                value = saved[key]
                if key in SHARED_FIELDS:
                    if key in combined and not np.array_equal(combined[key], value):
                        raise ValueError(f"The pool runs have different shared field {key!r}.")
                    combined[key] = value.copy()
                else:
                    if value.shape[0] not in (steps, steps + 1):
                        raise ValueError(f"Unexpected history length for {name}/{key}.")
                    combined[f"{name}_{key}"] = value.copy()
        reports[name] = report
    for field in ("delta_tau_Eh_inv", "steps", "final_tau_Eh_inv", "input_sha256"):
        if reports["singles"][field] != reports["sd"][field]:
            raise ValueError(f"The pool reports disagree on {field!r}.")
    first = reports["singles"]
    report = dict(
        initial_phases_radians=combined["initial_phases"].tolist(),
        phase_angles=["0", "7*pi/20", "0", "0"],
        initial_energy_Eh=first["initial_energy_Eh"], ground_energy_Eh=first["ground_energy_Eh"],
        occupation_targets=combined["targets"].tolist(), delta_tau_Eh_inv=first["delta_tau_Eh_inv"],
        steps=first["steps"], final_tau_Eh_inv=first["final_tau_Eh_inv"], pools=reports,
    )
    np.savez_compressed(output_dir / "trajectories.npz", **combined)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "trajectories.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tau_Eh_inv", "E_S_Eh", "E_SD_Eh"] +
                        [f"n{orbital}_{pool}" for pool in ("S", "SD") for orbital in range(1, 5)])
        for index, tau in enumerate(combined["time"]):
            writer.writerow(
                [tau, combined["singles_energy"][index], combined["sd_energy"][index]] +
                combined["singles_occupations"][index].tolist() +
                combined["sd_occupations"][index].tolist()
            )
    print(f"Combined {first['steps']} steps from both pools in {output_dir}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--pool", choices=("singles", "sd"))
    operation.add_argument("--combine", action="store_true")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "h4_input.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "h4")
    parser.add_argument("--steps", type=positive_int, default=10000)
    parser.add_argument("--delta-tau", type=positive_float, default=0.02)
    parser.add_argument("--compiled-products", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.combine:
            combine(args.output_dir.resolve())
        else:
            run(args.pool, args.input.resolve(), args.output_dir.resolve(),
                args.steps, args.delta_tau, args.compiled_products)


if __name__ == "__main__":
    main()
