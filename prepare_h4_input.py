#!/usr/bin/env python3
"""Rebuild the linear-H4/STO-3G Hamiltonian and feasible real input state.

The orbital signs are fixed to (-,+,+,-) in the first AO coefficient row,
as specified in the paper. run_h4.py subsequently adds the relative phase.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import h4_selfcontained_core as core


ROOT = Path(__file__).resolve().parent


def prepare(output):
    molecule = core.build_molecule(1.5)
    coefficients = molecule.mo_coefficients.copy()
    first_row = coefficients[0]
    if np.any(np.abs(first_row) < 1e-12):
        raise RuntimeError("The orbital signs cannot be fixed from a vanishing first coefficient.")
    signs = np.array([-1.0, 1.0, 1.0, -1.0]) / np.sign(first_row)
    coefficients *= signs
    molecule = replace(
        molecule, mo_coefficients=coefficients,
        hcore_mo=coefficients.T @ molecule.hcore @ coefficients,
        eri_mo=np.einsum("ma,nb,lc,sd,mnls->abcd", coefficients, coefficients,
                         coefficients, coefficients, molecule.eri_ao, optimize=True),
    )
    sector = core.build_number_sector(molecule)
    h = sector.matrix
    energies, vectors = np.linalg.eigh(h)
    ground = vectors[:, 0]
    if ground[np.argmax(np.abs(ground))] < 0:
        ground *= -1
    dets = np.asarray(sector.determinants)
    bits = np.array([[(int(det) >> index) & 1 for index in range(8)] for det in dets])
    numbers = bits[:, :4] + bits[:, 4:]
    targets = numbers.T @ np.abs(ground) ** 2
    n1, n2, n3 = targets[:3]
    probabilities = np.array([
        (n1 + 2 * n2 - 2 * n3 - 2) / 4,
        (n1 + 2 * n3 - 2) / 2,
        (6 - n1 - 2 * n2 - 2 * n3) / 4,
        1 - n1 / 2,
    ])
    support_modes = ((0, 1, 4, 5), (0, 1, 4, 6), (0, 3, 4, 7), (1, 2, 5, 7))
    support = np.array([sector.determinant_index[sum(1 << mode for mode in modes)]
                        for modes in support_modes])
    if not np.array_equal(support, [9, 10, 27, 43]) or np.min(probabilities) <= 0:
        raise RuntimeError("The expected four-determinant initialization was not recovered.")
    initial = np.zeros(len(dets))
    initial[support] = np.sqrt(probabilities)
    initial /= np.linalg.norm(initial)
    occupation_error = float(np.max(np.abs(numbers.T @ initial ** 2 - targets)))
    if occupation_error >= 2e-14 or abs(energies[0] + 3.524884489458) >= 5e-10:
        raise RuntimeError("The rebuilt reference does not match the paper benchmark.")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, hamiltonian=h, determinants=dets, number_diagonals=numbers,
                        targets=targets, ground_state=ground, initial_state=initial)
    print(json.dumps(dict(output=str(output), ground_energy_Eh=float(energies[0]),
                          occupation_targets=targets.tolist(), support=support.tolist(),
                          probabilities=probabilities.tolist(), occupation_error=occupation_error,
                          orbital_first_row=coefficients[0].tolist()), indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "h4_input.npz")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        prepare(args.output.resolve())


if __name__ == "__main__":
    main()
