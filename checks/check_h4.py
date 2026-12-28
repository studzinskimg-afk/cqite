"""Check the H4 inputs, archived observables, and two recomputed steps per pool."""

from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import h4_occupation_constrained_cqite as cq
import h4_selfcontained_core as core


def main():
    with np.load(ROOT / "data/h4_input.npz", allow_pickle=False) as saved:
        hamiltonian, determinants, numbers, targets, ground, initial = (
            saved[key].copy() for key in (
                "hamiltonian", "determinants", "number_diagonals", "targets",
                "ground_state", "initial_state",
            )
        )
    with np.load(ROOT / "reference/h4_samples.npz", allow_pickle=False) as saved:
        samples = {key: saved[key].copy() for key in saved.files}
    assert hamiltonian.shape == (70, 70)
    np.testing.assert_array_equal(numbers.sum(axis=1), 4)
    np.testing.assert_array_equal(np.flatnonzero(initial), [9, 10, 27, 43])
    initial[[9, 10, 27, 43]] *= np.exp(1j * np.array([0, 7 * np.pi / 20, 0, 0]))
    initial /= np.linalg.norm(initial)
    np.testing.assert_allclose(initial, samples["initial_state"], atol=2e-14, rtol=0)
    eigenvalues = np.linalg.eigvalsh(hamiltonian)
    np.testing.assert_allclose(eigenvalues[0], -3.524884489458, atol=6e-13, rtol=0)
    sector = SimpleNamespace(
        determinants=tuple(map(int, determinants)),
        determinant_index={int(d): i for i, d in enumerate(determinants)},
    )
    singles, doubles, _, _ = core.build_spin_orbital_generator_pools(sector)
    assert len(singles) == 64 and len(doubles) == 848
    np.testing.assert_allclose(singles[:8].sum(axis=0) / 4, np.eye(70), atol=0, rtol=0)
    initial_spectrum = np.linalg.eigvalsh(cq.one_rdm(initial, sector))
    ground_spectrum = np.linalg.eigvalsh(cq.one_rdm(ground, sector))
    np.testing.assert_allclose(
        [initial_spectrum[0], ground_spectrum[0]], [0.025003, 0.086041],
        atol=5e-7, rtol=0,
    )
    summary = {}
    for name, hermitian_pool in (("singles", singles), ("sd", doubles)):
        states = samples[name + "_states"]
        np.testing.assert_allclose(np.sum(abs(states) ** 2, axis=1), 1, atol=2e-14, rtol=0)
        np.testing.assert_allclose(abs(states) ** 2 @ numbers, samples[name + "_occupations"], atol=2e-14, rtol=0)
        np.testing.assert_allclose(abs(states) ** 2 @ numbers, np.broadcast_to(targets, (len(states), 4)), atol=3e-14, rtol=0)
        energies = np.einsum("ni,ij,nj->n", states.conj(), hamiltonian, states).real
        np.testing.assert_allclose(energies, samples[name + "_energy"], atol=5e-12, rtol=0)
        if name == "singles":
            for state in states:
                np.testing.assert_allclose(np.linalg.eigvalsh(cq.one_rdm(state, sector)), initial_spectrum, atol=2e-12, rtol=0)
        pool = -1j * hermitian_pool
        plans = cq.rotation_plan(pool)
        reduction = cq.symmetry_reduction(pool, determinants)
        state = initial.copy()
        defects = []
        for step in (1, 2):
            state, _ = cq.constrained_step(state, hamiltonian, numbers, targets, pool, plans, 0.02, reduction=reduction, metric="bures")
            position = int(np.flatnonzero(samples["step_indices"] == step)[0])
            defect = float(np.linalg.norm(state - states[position]))
            assert defect < 5e-10, (name, step, defect)
            assert np.max(abs(cq.occupations(state, numbers) - targets)) < 2.1e-14
            defects.append(defect)
        summary[name] = {"first_two_state_defects": defects, "archived_final_energy_Eh": float(energies[-1])}
    table = np.loadtxt(ROOT / "data/h4_reference/trajectories.csv", delimiter=",", skiprows=1)
    assert table.shape == (10001, 11)
    np.testing.assert_allclose(table[:, 0], np.arange(10001) * 0.02, atol=5e-14, rtol=0)
    for offset in (3, 7):
        np.testing.assert_allclose(table[:, offset:offset + 4], np.broadcast_to(targets, (len(table), 4)), atol=3e-14, rtol=0)
    np.testing.assert_allclose(table[-1, 1:3], [-3.431252555393, eigenvalues[0]], atol=1e-12, rtol=0)
    print(json.dumps({"ground_energy_Eh": float(eigenvalues[0]), "pools": summary, "archived_steps": len(table) - 1}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
