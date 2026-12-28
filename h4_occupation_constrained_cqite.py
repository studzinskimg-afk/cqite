#!/usr/bin/env python3
"""H4 CQITE with three independent ground-state orbital-occupation constraints.

Uses a linear-programming feasible initial state; covariance multipliers;
Algorithm 1's coefficient solve (Bures or uncentered comparison); symmetric excitation
products; and the algorithm's finite-step unitary constraint enforcement.
All four occupations are measured from the propagated state, including n4.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

import h4_selfcontained_core as core


ROOT = Path(__file__).resolve().parent
CONSTRAINT_TOLERANCE = 2.0e-14
SVD_RCOND = 1.0e-10


def occupations(state: np.ndarray, number_diagonals: np.ndarray) -> np.ndarray:
    return number_diagonals.T @ np.abs(state)**2 / float(np.vdot(state, state).real)


def feasible_initial_state(number_diagonals, targets):
    """Solve Penz--van Leeuwen Eq. (20), then choose all coefficient phases zero."""
    equations = np.vstack((np.ones(len(number_diagonals)), number_diagonals[:, :3].T))
    values = np.r_[1.0, targets[:3]]
    solution = linprog(np.zeros(len(number_diagonals)), A_eq=equations, b_eq=values,
                       bounds=(0.0, None), method="highs")
    if not solution.success:
        raise RuntimeError(f"Initial-state linear feasibility solve failed: {solution.message}")
    if np.min(solution.x) < -CONSTRAINT_TOLERANCE:
        raise RuntimeError("The linear solver returned a negative probability.")
    probabilities = np.maximum(solution.x, 0.0)
    probabilities /= probabilities.sum()
    if np.max(np.abs(equations @ probabilities - values)) > CONSTRAINT_TOLERANCE:
        raise RuntimeError("Initial probabilities do not satisfy the linear constraints.")
    state = np.sqrt(probabilities)
    return state / np.linalg.norm(state), probabilities


def rotation_plan(pool):
    plans = []
    for generator in pool:
        diagonal = np.diag(generator)
        off_diagonal = generator - np.diag(diagonal)
        rows, columns = np.nonzero(np.triu(generator, 1))
        signs = generator[rows, columns]
        if (np.any(np.count_nonzero(off_diagonal, axis=1) > 1)
                or not np.all(np.abs(signs) == 1)
                or not np.allclose(generator, -generator.conj().T, atol=1e-14, rtol=0)
                or (np.any(diagonal) and np.any(off_diagonal))):
            raise RuntimeError("A pool term is not a diagonal phase or disjoint unitary rotations.")
        plans.append((rows, columns, signs, diagonal))
    return plans


def apply_rotation(state, angle, plan):
    if abs(angle) < 1.0e-18:
        return
    rows, columns, signs, diagonal = plan
    if np.any(diagonal):
        state *= np.exp(angle * diagonal)
        return
    first, second = state[rows].copy(), state[columns].copy()
    cosine, sine = np.cos(angle), np.sin(angle)
    state[rows] = cosine * first + sine * signs * second
    state[columns] = cosine * second - sine * signs.conj() * first


def symmetric_product(state, angles, plans):
    result = state.astype(complex, copy=True)
    active = np.flatnonzero(np.abs(angles) >= 1.0e-18)
    if not len(active):
        return result
    for index in active[:-1]:
        apply_rotation(result, 0.5 * angles[index], plans[index])
    apply_rotation(result, angles[active[-1]], plans[active[-1]])
    for index in reversed(active[:-1]):
        apply_rotation(result, 0.5 * angles[index], plans[index])
    return result / np.linalg.norm(result)


def real_components(vectors):
    """Real inner-product representation; pool coefficients remain real."""
    return np.concatenate((vectors.real, vectors.imag), axis=0)


def symmetry_reduction(pool, determinants, n_up=2):
    """Exact block decomposition, not an additional variational constraint.

    For a definite magnetization, spin-changing columns are orthogonal to
    the target and constraint normals. Their minimum-norm coefficients vanish.
    """
    populations = np.array([(int(det) & 15).bit_count() for det in determinants])
    rows = np.flatnonzero(populations == n_up)
    differences = populations[:, None] - populations[None, :]
    columns = np.flatnonzero(np.all(pool * differences == 0, axis=(1, 2)))
    return rows, columns, pool[columns][:, rows][:, :, rows]


def tangent_svd(state, pool, reduction=None, centered=True):
    if reduction is not None:
        rows, columns, reduced_pool = reduction
        outside = np.ones(len(state), dtype=bool)
        outside[rows] = False
        if not np.any(state[outside]):
            block_left, singular, block_right = tangent_svd(state[rows], reduced_pool, centered=centered)
            left = np.zeros((2 * len(state), len(singular)))
            left[np.r_[rows, rows + len(state)]] = block_left
            right = np.zeros((len(singular), len(pool)))
            right[:, columns] = block_right
            return left, singular, right
    directions = np.einsum("kij,j->ik", pool, state, optimize=False)
    if centered:
        # Anti-Hermitian expectations are purely imaginary. Enforce that
        # exact identity instead of retaining its real roundoff component.
        means = 1j * np.imag(state.conj() @ directions)
        directions -= state[:, None] * means[None, :]
    if not np.any(state.imag):
        # For a real ket the two Hermitian quadratures occupy orthogonal
        # real/imaginary tangent blocks. Factoring them separately preserves
        # their exact zeros; a joint SVD can seed imaginary roundoff that
        # grows near an unstable real stationary state. Both metrics use
        # this identical factorization, with the same global SVD cutoff.
        real_columns = ~np.any(directions.imag, axis=0)
        imaginary_columns = ~np.any(directions.real, axis=0) & ~real_columns
        if np.all(real_columns | imaginary_columns):
            blocks = []
            for mask, values, offset in (
                    (real_columns, directions.real, 0),
                    (imaginary_columns, directions.imag, len(state))):
                columns = np.flatnonzero(mask)
                if len(columns):
                    left, singular, right = np.linalg.svd(values[:, columns], full_matrices=False)
                    blocks.append((columns, offset, left, singular, right))
            largest = max(block[3][0] for block in blocks)
            cutoff = max(1e-12, SVD_RCOND * largest)
            left_blocks, right_blocks, singular_blocks = [], [], []
            for columns, offset, block_left, singular, block_right in blocks:
                active = singular > cutoff
                left = np.zeros((2 * len(state), np.count_nonzero(active)))
                right = np.zeros((np.count_nonzero(active), len(pool)))
                left[offset:offset + len(state)] = block_left[:, active]
                right[:, columns] = block_right[active]
                left_blocks.append(left)
                right_blocks.append(right)
                singular_blocks.append(singular[active])
            singular = np.concatenate(singular_blocks)
            order = np.argsort(singular)[::-1]
            return (np.concatenate(left_blocks, axis=1)[:, order], singular[order],
                    np.concatenate(right_blocks, axis=0)[order])
    left, singular, right = np.linalg.svd(real_components(directions), full_matrices=False)
    active = singular > max(1.0e-12, SVD_RCOND * singular[0])
    return left[:, active], singular[active], right[active]


def fit_generator(state, hamiltonian, number_diagonals, pool, reduction=None, metric="bures"):
    if metric not in ("bures", "nonbures"):
        raise ValueError(f"Unknown generator metric: {metric}")
    energy = float(np.vdot(state, hamiltonian @ state).real)
    means = occupations(state, number_diagonals)
    normals = (number_diagonals[:, :3] - means[:3]) * state[:, None]
    centered_h_state = hamiltonian @ state - energy * state
    covariance = (normals.conj().T @ normals).real
    gamma = -(normals.conj().T @ centered_h_state).real
    beta = np.linalg.lstsq(covariance, gamma, rcond=1.0e-12)[0]
    target = -centered_h_state - normals @ beta
    left, singular, right = tangent_svd(state, pool, reduction, centered=metric == "bures")
    free_coordinates = left.T @ real_components(target)
    constraint_response = 2.0 * real_components(normals).T @ left
    # Algorithm 1: a_star = X^+ v_c (uncentered X for the comparison).
    # Do not add tangent restrictions to this fit.
    coordinates = free_coordinates
    velocity = left @ coordinates
    coefficients = right.T @ (coordinates / singular)
    complex_velocity = velocity[:len(state)] + 1j * velocity[len(state):]
    horizontal_velocity = complex_velocity - state * np.vdot(state, complex_velocity)
    free_constraint_derivative = constraint_response @ free_coordinates
    diagnostics = {
        "energy": energy,
        "residual": float(np.linalg.norm(target - horizontal_velocity)),
        "objective_residual": float(np.linalg.norm(real_components(target) - velocity)),
        "speed": float(np.linalg.norm(horizontal_velocity)),
        "beta": beta,
        "pool_tangent_rank": int(len(singular)),
        "uncorrected_pool_constraint_derivative": float(np.max(np.abs(free_constraint_derivative))),
    }
    return coefficients, diagnostics


def correct_occupations(state, number_diagonals, targets, pool, plans, reduction=None):
    """Apply only rotations from the same pool; never reset occupations by hand."""
    result = state.copy()
    residual = occupations(result, number_diagonals)[:3] - targets[:3]
    if np.max(np.abs(residual)) <= CONSTRAINT_TOLERANCE:
        return result, 0, 0.0
    total_angle_norm = 0.0
    for iteration in range(12):
        # This realizes Algorithm 1's finite-step enforcement, after its
        # unmodified a_star predictor. Use the smallest local state correction
        # in the same pool, rather than altering the coefficient solve.
        left, singular, right = tangent_svd(result, pool, reduction)
        number_states = number_diagonals[:, :3] * result[:, None]
        response = 2.0 * real_components(number_states).T @ left
        # Identically zero response columns cannot change occupations.
        # Solve only the nonzero columns so the underdetermined SVD does
        # not seed roundoff coefficients in exact phase-only directions.
        responsive = np.any(response != 0, axis=0)
        correction = np.zeros(response.shape[1])
        correction[responsive] = np.linalg.lstsq(
            response[:, responsive], -residual, rcond=1.0e-12)[0]
        angles = right.T @ (correction / singular)
        if np.linalg.norm(angles) > 0.25:
            raise RuntimeError("Constraint correction is too large for a local step.")
        old_error = np.max(np.abs(residual))
        for backtrack in range(12):
            scaled_angles = angles * 0.5**backtrack
            trial = symmetric_product(result, scaled_angles, plans)
            trial_residual = occupations(trial, number_diagonals)[:3] - targets[:3]
            if np.max(np.abs(trial_residual)) < old_error:
                result, residual = trial, trial_residual
                total_angle_norm += float(np.linalg.norm(scaled_angles))
                break
        else:
            raise RuntimeError("Constraint correction did not reduce the residual.")
        if np.max(np.abs(residual)) <= CONSTRAINT_TOLERANCE:
            return result, iteration + 1, total_angle_norm
    raise RuntimeError("Constraint correction did not converge.")


def constrained_step(state, hamiltonian, diagonals, targets, pool, plans, delta_tau, depth=0, reduction=None, metric="bures"):
    coefficients, diagnostics = fit_generator(state, hamiltonian, diagonals, pool, reduction, metric)
    predicted = symmetric_product(state, delta_tau * coefficients, plans)
    raw_drift = float(np.max(np.abs(occupations(predicted, diagonals) - targets)))
    try:
        corrected, iterations, correction_norm = correct_occupations(predicted, diagonals, targets, pool, plans, reduction)
    except RuntimeError:
        if depth >= 12:
            raise
        middle, first = constrained_step(state, hamiltonian, diagonals, targets, pool, plans, delta_tau / 2, depth + 1, reduction, metric)
        corrected, second = constrained_step(middle, hamiltonian, diagonals, targets, pool, plans, delta_tau / 2, depth + 1, reduction, metric)
        diagnostics["correction_iterations"] = first["correction_iterations"] + second["correction_iterations"]
        diagnostics["substeps"] = first["substeps"] + second["substeps"]
        diagnostics["raw_drift"] = max(first["raw_drift"], second["raw_drift"])
        diagnostics["correction_norm"] = first["correction_norm"] + second["correction_norm"]
        return corrected, diagnostics
    diagnostics.update(correction_iterations=iterations, substeps=1, raw_drift=raw_drift, correction_norm=correction_norm)
    return corrected, diagnostics


def one_rdm(state, sector):
    gamma = np.empty((8, 8), dtype=complex)
    for p in range(8):
        for q in range(8):
            operator = core._operator_matrix(sector.determinants, sector.determinant_index,
                                             ((False, q), (True, p)))
            gamma[p, q] = np.vdot(state, operator @ state)
    return gamma


def simulate(delta_tau, steps, output_directory, metric="bures"):
    started = time.perf_counter()
    molecule = core.build_molecule(1.5)
    reference_sector = core.build_sector(molecule)
    sector = core.build_number_sector(molecule)
    reference_energies, reference_vectors = np.linalg.eigh(reference_sector.matrix)
    energies = np.linalg.eigvalsh(sector.matrix)
    reference_rows = [sector.determinant_index[det] for det in reference_sector.determinants]
    ground = np.zeros(len(sector.determinants))
    ground[reference_rows] = reference_vectors[:, 0]
    if abs(energies[0] - reference_energies[0]) > 1e-12:
        raise RuntimeError("The fixed-spin reference is not the full N=4 ground state")
    spin_bits = np.array([[(determinant >> index) & 1 for index in range(8)] for determinant in sector.determinants])
    diagonals = spin_bits[:, :4] + spin_bits[:, 4:]
    targets = occupations(ground, diagonals)
    reference_initial, reference_probabilities = feasible_initial_state(diagonals[reference_rows], targets)
    initial, initial_probabilities = np.zeros(len(ground)), np.zeros(len(ground))
    initial[reference_rows], initial_probabilities[reference_rows] = reference_initial, reference_probabilities
    hermitian_singles, hermitian_sd, _, _ = core.build_spin_orbital_generator_pools(sector)
    singles, sd = -1j * hermitian_singles, -1j * hermitian_sd
    output_directory.mkdir(parents=True, exist_ok=True)
    paths, histories = {}, {}
    for name, pool in (("singles", singles), ("sd", sd)):
        plans = rotation_plan(pool)
        reduction = symmetry_reduction(pool, sector.determinants)
        state = initial.astype(complex)
        states = np.empty((steps + 1, len(initial)), dtype=complex)
        states[0] = state
        rows = []
        maximum_errors = {"uncorrected_pool_constraint_derivative": 0.0, "raw_drift": 0.0}
        total_substeps = 0
        for step in range(steps):
            state, diagnostics = constrained_step(state, sector.matrix, diagonals, targets, pool, plans, delta_tau,
                                                  reduction=reduction, metric=metric)
            states[step + 1] = state
            rows.append(diagnostics)
            total_substeps += diagnostics["substeps"]
            for key in maximum_errors:
                maximum_errors[key] = max(maximum_errors[key], diagnostics[key])
            if (step + 1) % 500 == 0 or step == steps - 1:
                print(f"{name}: step {step+1}/{steps}, E={np.vdot(state, sector.matrix @ state).real:.12f}, "
                      f"occupation error={np.max(np.abs(occupations(state, diagonals)-targets)):.3e}", flush=True)
        measured_occupations = np.abs(states)**2 @ diagonals
        energy_history = np.einsum("ni,ij,nj->n", states.conj(), sector.matrix, states, optimize=True).real
        summary = {
            "final_energy_Eh": float(energy_history[-1]),
            "final_energy_error_Eh": float(energy_history[-1] - energies[0]),
            "maximum_occupation_error": float(np.max(np.abs(measured_occupations - targets))),
            "maximum_norm_error": float(np.max(np.abs(np.sum(np.abs(states)**2, axis=1) - 1))),
            "maximum_imaginary_amplitude": float(np.max(np.abs(states.imag))),
            "raw_generator_count": len(pool),
            "largest_energy_increase_Eh": float(max(0.0, np.diff(energy_history).max())),
            "initial_pool_tangent_rank": len(tangent_svd(initial, pool)[1]),
            "final_pool_tangent_rank": len(tangent_svd(state, pool)[1]),
            "initial_active_symmetry_block_tangent_rank": rows[0]["pool_tangent_rank"],
            "final_active_symmetry_block_tangent_rank": rows[-1]["pool_tangent_rank"],
            "spin_changing_generator_count": len(pool) - len(reduction[1]),
            "final_projective_residual_Eh": rows[-1]["residual"],
            "final_velocity_norm_Eh": rows[-1]["speed"],
            "total_accepted_substeps": total_substeps,
            "final_spin_orbital_1rdm_eigenvalues": np.linalg.eigvalsh(one_rdm(state, sector)).tolist(),
            **maximum_errors,
        }
        histories[name] = dict(states=states, occupations=measured_occupations, energy=energy_history,
                               residual=np.array([row["residual"] for row in rows]),
                               beta=np.array([row["beta"] for row in rows]))
        paths[name] = summary
    report = {
        "bond_angstrom": 1.5, "N": 4, "initial_N_up": 2, "initial_N_down": 2,
        "hilbert_space_dimension": len(ground),
        "ground_energy_Eh": float(energies[0]), "occupation_targets": targets.tolist(),
        "independent_constraints": [1, 2, 3], "delta_tau_Eh_inv": delta_tau,
        "steps": steps, "final_tau_Eh_inv": delta_tau * steps,
        "initial_probabilities": initial_probabilities.tolist(),
        "initial_nonzero_determinant_indices_one_based": (np.flatnonzero(initial_probabilities) + 1).tolist(),
        "initial_nonzero_determinant_bitstrings": [sector.determinants[index] for index in np.flatnonzero(initial_probabilities)],
        "initial_coefficient_phases": "all zero",
        "initial_state": initial.tolist(), "initial_energy_Eh": float(initial @ sector.matrix @ initial),
        "initial_ground_overlap_squared": float((initial @ ground)**2),
        "initial_spin_orbital_1rdm_eigenvalues": np.linalg.eigvalsh(one_rdm(initial, sector)).tolist(),
        "ground_spin_orbital_1rdm_eigenvalues": np.linalg.eigvalsh(one_rdm(ground, sector)).tolist(),
        "constraint_tolerance": CONSTRAINT_TOLERANCE, "svd_rcond": SVD_RCOND,
        "generator_metric": metric,
        "finite_step_method": "symmetric excitation predictor with Algorithm 1 a_star, followed by minimum-state-displacement in-pool unitary occupation correction",
        "pool_fit": ("Algorithm 1 covariance pseudoinverse" if metric == "bures" else
                     "Algorithm 1 with uncentered generator anticommutator pseudoinverse") + ", without additional tangent constraints",
        "real_state_factorization": "Exact real/imaginary tangent blocks factored separately for both metrics; analytical zero coefficients remain zero, avoiding spurious symmetry breaking from SVD roundoff",
        "pool_family": "fixed Hermitian one/two-body operators on all eight spin orbitals; spin flips, diagonal terms, both quadratures, and shared indices included",
        "symmetry_evaluation": "Exact magnetization block decomposition of Algorithm 1: the target and normals have M_s=0; spin-changing tangent blocks have zero right-hand side and hence zero minimum-norm coefficients. No spin expectation constraint is imposed.",
        "initialization": "Penz--van Leeuwen Eq. (20): nonnegative linear feasibility, zero objective, scipy.optimize.linprog(method='highs'); all coefficient phases zero",
        "initialization_reference": "https://arxiv.org/pdf/2504.05332, Sec. III and Eq. (20)",
        "pools": paths, "elapsed_seconds": time.perf_counter() - started,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (Path(__file__), Path(core.__file__))},
    }
    data = dict(time=np.arange(steps + 1) * delta_tau, hamiltonian=sector.matrix,
                determinants=np.array(sector.determinants), number_diagonals=diagonals,
                targets=targets, ground_state=ground)
    for name, history in histories.items():
        data.update({f"{name}_{key}": value for key, value in history.items()})
    np.savez_compressed(output_directory / "trajectories.npz", **data)
    (output_directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output_directory / "trajectories.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tau_Eh_inv", "E_S_Eh", "E_SD_Eh"]
                        + [f"n_{index}_{name}" for name in ("S", "SD") for index in range(1, 5)])
        for index, tau in enumerate(data["time"]):
            writer.writerow([tau, histories["singles"]["energy"][index], histories["sd"]["energy"][index]]
                            + histories["singles"]["occupations"][index].tolist()
                            + histories["sd"]["occupations"][index].tolist())
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta-tau", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--metric", choices=("bures", "nonbures"), default="bures")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research" / "h4_occupation_constrained")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        simulate(args.delta_tau, args.steps, args.output_dir.resolve(), args.metric)


if __name__ == "__main__":
    main()
