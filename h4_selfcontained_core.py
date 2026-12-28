#!/usr/bin/env python3
"""Self-contained linear-H4/STO-3G benchmark core.

This module intentionally keeps the complete classical reference calculation in
the paper directory.  It evaluates contracted Cartesian s-Gaussian integrals,
performs restricted Hartree--Fock, builds the ``N_alpha = N_beta = 2``
determinant Hamiltonian, constructs the fixed singles and disjoint
singles-plus-doubles CQITE pools, and propagates the CITE reference with the
centered self-consistent Crank--Nicolson scheme of Penz and van Leeuwen.

Only NumPy and SciPy are required.  Fixed-N spin-flip calculations use
70 by 70 matrices; the original fixed-spin sector has dimension 36.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.linalg import expm


RealArray = np.ndarray
ComplexArray = np.ndarray

ANGSTROM_TO_BOHR = 1.8897261254578281
STO3G_EXPONENTS = np.asarray(
    (3.42525091, 0.62391373, 0.16885540), dtype=float
)
STO3G_COEFFICIENTS = np.asarray(
    (0.15432897, 0.53532814, 0.44463454), dtype=float
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Numerical choices used by the paper's fixed-geometry benchmark."""

    single_bond_angstrom: float = 1.5
    delta_tau: float = 0.02
    number_of_steps: int = 750
    bond_grid_angstrom: tuple[float, ...] = (
        0.8,
        1.0,
        1.2,
        1.4,
        1.5,
        1.6,
        1.8,
        2.0,
        2.4,
    )
    timestep_grid: tuple[float, ...] = (0.0025, 0.005, 0.01, 0.02)
    final_tau: float = 15.0
    tangent_column_tolerance: float = 1.0e-12
    tangent_svd_rcond: float = 1.0e-10
    crank_nicolson_tolerance: float = 1.0e-13
    crank_nicolson_max_iterations: int = 100
    velocity_mode: str = "infinitesimal"
    initial_state_kind: str = "rhf"
    initial_state_seed: int = 0

    def steps_for(self, delta_tau: float | None = None) -> int:
        step = self.delta_tau if delta_tau is None else float(delta_tau)
        return int(round(self.final_tau / step))


@dataclass(frozen=True)
class MolecularData:
    bond_angstrom: float
    centers_bohr: RealArray
    nuclear_repulsion: float
    overlap: RealArray
    kinetic: RealArray
    nuclear_attraction: RealArray
    hcore: RealArray
    eri_ao: RealArray
    mo_coefficients: RealArray
    orbital_energies: RealArray
    density_matrix: RealArray
    rhf_electronic_energy: float
    rhf_total_energy: float
    eri_mo: RealArray
    hcore_mo: RealArray


@dataclass(frozen=True)
class SectorData:
    matrix: RealArray
    determinants: tuple[int, ...]
    determinant_index: dict[int, int]
    hf_state: RealArray


@dataclass
class FixedTrajectoryResult:
    bond_angstrom: float
    molecular: MolecularData
    sector: SectorData
    rows: list[dict[str, object]]
    final_states: dict[str, RealArray]
    cn_iterations: list[int]
    initial_state: RealArray | None = None
    initial_state_kind: str = "rhf"
    initial_state_seed: int | None = None
    initial_ground_state_overlap: float | None = None


def _primitive_s_normalization(exponent: float) -> float:
    return (2.0 * exponent / math.pi) ** 0.75


def _boys_zero(argument: float) -> float:
    if argument < 1.0e-10:
        # Enough terms to retain double precision at the branch point.
        return (
            1.0
            - argument / 3.0
            + argument * argument / 10.0
            - argument**3 / 42.0
        )
    root = math.sqrt(argument)
    return 0.5 * math.sqrt(math.pi) * math.erf(root) / root


def _raw_contracted_coefficients() -> RealArray:
    # Retain the tabulated STO-3G contraction verbatim.  With the rounded
    # published coefficients its self-overlap is 0.9999999908898 rather than
    # being artificially renormalized to one; this matches standard benchmark
    # integral generation and the established H4 regression data.
    return STO3G_COEFFICIENTS * np.asarray(
        [_primitive_s_normalization(a) for a in STO3G_EXPONENTS]
    )


CONTRACTED_COEFFICIENTS = _raw_contracted_coefficients()


def _gaussian_product(
    alpha: float, center_a: RealArray, beta: float, center_b: RealArray
) -> tuple[float, float, float, RealArray]:
    total = alpha + beta
    reduced = alpha * beta / total
    separation_squared = float(np.dot(center_a - center_b, center_a - center_b))
    prefactor = math.exp(-reduced * separation_squared)
    product_center = (alpha * center_a + beta * center_b) / total
    return total, reduced, prefactor, product_center


def _contracted_overlap(center_a: RealArray, center_b: RealArray) -> float:
    value = 0.0
    for i, alpha in enumerate(STO3G_EXPONENTS):
        for j, beta in enumerate(STO3G_EXPONENTS):
            total, _, prefactor, _ = _gaussian_product(
                alpha, center_a, beta, center_b
            )
            value += (
                CONTRACTED_COEFFICIENTS[i]
                * CONTRACTED_COEFFICIENTS[j]
                * (math.pi / total) ** 1.5
                * prefactor
            )
    return value


def _contracted_kinetic(center_a: RealArray, center_b: RealArray) -> float:
    value = 0.0
    separation_squared = float(np.dot(center_a - center_b, center_a - center_b))
    for i, alpha in enumerate(STO3G_EXPONENTS):
        for j, beta in enumerate(STO3G_EXPONENTS):
            total, reduced, prefactor, _ = _gaussian_product(
                alpha, center_a, beta, center_b
            )
            value += (
                CONTRACTED_COEFFICIENTS[i]
                * CONTRACTED_COEFFICIENTS[j]
                * reduced
                * (3.0 - 2.0 * reduced * separation_squared)
                * (math.pi / total) ** 1.5
                * prefactor
            )
    return value


def _contracted_nuclear_attraction(
    center_a: RealArray,
    center_b: RealArray,
    nuclear_centers: RealArray,
) -> float:
    value = 0.0
    for i, alpha in enumerate(STO3G_EXPONENTS):
        for j, beta in enumerate(STO3G_EXPONENTS):
            total, _, prefactor, product_center = _gaussian_product(
                alpha, center_a, beta, center_b
            )
            primitive = 0.0
            for nucleus in nuclear_centers:
                distance_squared = float(
                    np.dot(product_center - nucleus, product_center - nucleus)
                )
                primitive -= (
                    2.0
                    * math.pi
                    / total
                    * prefactor
                    * _boys_zero(total * distance_squared)
                )
            value += (
                CONTRACTED_COEFFICIENTS[i]
                * CONTRACTED_COEFFICIENTS[j]
                * primitive
            )
    return value


def _contracted_eri(
    center_a: RealArray,
    center_b: RealArray,
    center_c: RealArray,
    center_d: RealArray,
) -> float:
    value = 0.0
    for i, alpha in enumerate(STO3G_EXPONENTS):
        for j, beta in enumerate(STO3G_EXPONENTS):
            p, _, prefactor_ab, product_ab = _gaussian_product(
                alpha, center_a, beta, center_b
            )
            for k, gamma in enumerate(STO3G_EXPONENTS):
                for ell, delta in enumerate(STO3G_EXPONENTS):
                    q, _, prefactor_cd, product_cd = _gaussian_product(
                        gamma, center_c, delta, center_d
                    )
                    pq_over_sum = p * q / (p + q)
                    distance_squared = float(
                        np.dot(product_ab - product_cd, product_ab - product_cd)
                    )
                    primitive = (
                        2.0
                        * math.pi**2.5
                        / (p * q * math.sqrt(p + q))
                        * prefactor_ab
                        * prefactor_cd
                        * _boys_zero(pq_over_sum * distance_squared)
                    )
                    value += (
                        CONTRACTED_COEFFICIENTS[i]
                        * CONTRACTED_COEFFICIENTS[j]
                        * CONTRACTED_COEFFICIENTS[k]
                        * CONTRACTED_COEFFICIENTS[ell]
                        * primitive
                    )
    return value


def linear_h4_centers(bond_angstrom: float) -> RealArray:
    spacing = float(bond_angstrom) * ANGSTROM_TO_BOHR
    positions = spacing * (np.arange(4, dtype=float) - 1.5)
    centers = np.zeros((4, 3), dtype=float)
    centers[:, 2] = positions
    return centers


def nuclear_repulsion(centers: RealArray) -> float:
    return float(
        sum(
            1.0 / np.linalg.norm(centers[a] - centers[b])
            for a in range(4)
            for b in range(a)
        )
    )


def ao_integrals(
    centers: RealArray,
) -> tuple[RealArray, RealArray, RealArray, RealArray]:
    number_of_orbitals = len(centers)
    overlap = np.empty((number_of_orbitals, number_of_orbitals), dtype=float)
    kinetic = np.empty_like(overlap)
    attraction = np.empty_like(overlap)
    for mu in range(number_of_orbitals):
        for nu in range(mu + 1):
            overlap_value = _contracted_overlap(centers[mu], centers[nu])
            kinetic_value = _contracted_kinetic(centers[mu], centers[nu])
            attraction_value = _contracted_nuclear_attraction(
                centers[mu], centers[nu], centers
            )
            overlap[mu, nu] = overlap[nu, mu] = overlap_value
            kinetic[mu, nu] = kinetic[nu, mu] = kinetic_value
            attraction[mu, nu] = attraction[nu, mu] = attraction_value

    eri = np.empty((number_of_orbitals,) * 4, dtype=float)
    for mu in range(number_of_orbitals):
        for nu in range(number_of_orbitals):
            for lam in range(number_of_orbitals):
                for sig in range(number_of_orbitals):
                    eri[mu, nu, lam, sig] = _contracted_eri(
                        centers[mu], centers[nu], centers[lam], centers[sig]
                    )
    return overlap, kinetic, attraction, eri


def _symmetric_orthogonalizer(overlap: RealArray) -> RealArray:
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    if eigenvalues.min() <= 1.0e-12:
        raise RuntimeError("The AO overlap matrix is numerically singular")
    return (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T


def _build_fock(
    hcore: RealArray, eri: RealArray, density: RealArray
) -> RealArray:
    coulomb = np.einsum("ls,mnls->mn", density, eri, optimize=True)
    exchange = np.einsum("ls,mlns->mn", density, eri, optimize=True)
    return hcore + coulomb - 0.5 * exchange


def _diis_extrapolate(
    fock_history: Sequence[RealArray], error_history: Sequence[RealArray]
) -> RealArray:
    count = len(fock_history)
    b_matrix = np.empty((count + 1, count + 1), dtype=float)
    b_matrix[-1, :] = -1.0
    b_matrix[:, -1] = -1.0
    b_matrix[-1, -1] = 0.0
    for i in range(count):
        for j in range(count):
            b_matrix[i, j] = float(np.vdot(error_history[i], error_history[j]).real)
    rhs = np.zeros(count + 1, dtype=float)
    rhs[-1] = -1.0
    coefficients = np.linalg.lstsq(b_matrix, rhs, rcond=1.0e-14)[0][:-1]
    return sum(c * f for c, f in zip(coefficients, fock_history))


def restricted_hartree_fock(
    overlap: RealArray,
    hcore: RealArray,
    eri: RealArray,
    repulsion: float,
    *,
    energy_tolerance: float = 1.0e-13,
    density_tolerance: float = 1.0e-11,
    maximum_iterations: int = 200,
) -> tuple[RealArray, RealArray, RealArray, float, float]:
    """Return canonical RHF orbitals, energies, density, and energies."""

    orthogonalizer = _symmetric_orthogonalizer(overlap)
    initial_fock = orthogonalizer.T @ hcore @ orthogonalizer
    _, initial_vectors = np.linalg.eigh(initial_fock)
    coefficients = orthogonalizer @ initial_vectors
    density = 2.0 * coefficients[:, :2] @ coefficients[:, :2].T
    previous_energy: float | None = None
    fock_history: list[RealArray] = []
    error_history: list[RealArray] = []

    for _ in range(maximum_iterations):
        fock = _build_fock(hcore, eri, density)
        error = fock @ density @ overlap - overlap @ density @ fock
        fock_history.append(fock.copy())
        error_history.append(error.copy())
        if len(fock_history) > 8:
            fock_history.pop(0)
            error_history.pop(0)
        if len(fock_history) >= 2:
            fock = _diis_extrapolate(fock_history, error_history)

        transformed_fock = orthogonalizer.T @ fock @ orthogonalizer
        orbital_energies, transformed_vectors = np.linalg.eigh(transformed_fock)
        coefficients = orthogonalizer @ transformed_vectors
        new_density = 2.0 * coefficients[:, :2] @ coefficients[:, :2].T
        physical_fock = _build_fock(hcore, eri, new_density)
        electronic_energy = 0.5 * float(
            np.einsum("mn,mn->", new_density, hcore + physical_fock)
        )
        density_change = float(np.linalg.norm(new_density - density))
        energy_change = (
            math.inf
            if previous_energy is None
            else abs(electronic_energy - previous_energy)
        )
        density = new_density
        previous_energy = electronic_energy
        if energy_change < energy_tolerance and density_change < density_tolerance:
            # Rediagonalize the converged physical Fock matrix so that the
            # returned orbitals are genuinely canonical.
            transformed_fock = orthogonalizer.T @ physical_fock @ orthogonalizer
            orbital_energies, transformed_vectors = np.linalg.eigh(
                transformed_fock
            )
            coefficients = orthogonalizer @ transformed_vectors
            density = 2.0 * coefficients[:, :2] @ coefficients[:, :2].T
            physical_fock = _build_fock(hcore, eri, density)
            electronic_energy = 0.5 * float(
                np.einsum("mn,mn->", density, hcore + physical_fock)
            )
            return (
                coefficients,
                orbital_energies,
                density,
                electronic_energy,
                electronic_energy + repulsion,
            )
    raise RuntimeError("RHF failed to converge")


def build_molecule(bond_angstrom: float) -> MolecularData:
    centers = linear_h4_centers(bond_angstrom)
    repulsion = nuclear_repulsion(centers)
    overlap, kinetic, attraction, eri_ao = ao_integrals(centers)
    hcore = kinetic + attraction
    coefficients, orbital_energies, density, electronic, total = (
        restricted_hartree_fock(overlap, hcore, eri_ao, repulsion)
    )
    hcore_mo = coefficients.T @ hcore @ coefficients
    eri_mo = np.einsum(
        "ma,nb,lc,sd,mnls->abcd",
        coefficients,
        coefficients,
        coefficients,
        coefficients,
        eri_ao,
        optimize=True,
    )
    return MolecularData(
        bond_angstrom=float(bond_angstrom),
        centers_bohr=centers,
        nuclear_repulsion=repulsion,
        overlap=overlap,
        kinetic=kinetic,
        nuclear_attraction=attraction,
        hcore=hcore,
        eri_ao=eri_ao,
        mo_coefficients=coefficients,
        orbital_energies=orbital_energies,
        density_matrix=density,
        rhf_electronic_energy=electronic,
        rhf_total_energy=total,
        eri_mo=eri_mo,
        hcore_mo=hcore_mo,
    )


def _sector_determinants(n_up: int = 2, n_down: int = 2) -> tuple[int, ...]:
    for population in (n_up, n_down):
        if isinstance(population, bool) or not isinstance(population, (int, np.integer)):
            raise ValueError("Each spin population must be an integer from 0 to 4")
        if not 0 <= population <= 4:
            raise ValueError("Each spin population must be an integer from 0 to 4")
    alpha_strings = tuple(
        sum(1 << orbital for orbital in occupied)
        for occupied in itertools.combinations(range(4), n_up)
    )
    beta_strings = tuple(
        sum(1 << orbital for orbital in occupied)
        for occupied in itertools.combinations(range(4), n_down)
    )
    return tuple(
        alpha | (beta << 4) for alpha in alpha_strings for beta in beta_strings
    )


def _apply_fermion_operation(
    determinant: int, orbital: int, create: bool
) -> tuple[int, int] | None:
    occupied = bool(determinant & (1 << orbital))
    if create == occupied:
        return None
    sign = -1 if (determinant & ((1 << orbital) - 1)).bit_count() % 2 else 1
    if create:
        determinant |= 1 << orbital
    else:
        determinant &= ~(1 << orbital)
    return determinant, sign


def _apply_operations(
    determinant: int, operations: Iterable[tuple[bool, int]]
) -> tuple[int, int] | None:
    sign = 1
    result = determinant
    for create, orbital in operations:
        applied = _apply_fermion_operation(result, orbital, create)
        if applied is None:
            return None
        result, local_sign = applied
        sign *= local_sign
    return result, sign


def _operator_matrix(
    determinants: Sequence[int],
    determinant_index: dict[int, int],
    operations: Sequence[tuple[bool, int]],
) -> RealArray:
    matrix = np.zeros((len(determinants), len(determinants)), dtype=float)
    for column, determinant in enumerate(determinants):
        applied = _apply_operations(determinant, operations)
        if applied is None:
            continue
        result, sign = applied
        row = determinant_index.get(result)
        if row is not None:
            matrix[row, column] += sign
    return matrix


def build_sector(
    molecular: MolecularData, n_up: int = 2, n_down: int = 2
) -> SectorData:
    """Build the electronic Hamiltonian in a fixed spin-population sector.

    The default reproduces the original 36-dimensional (2,2) sector. The
    reference determinant occupies the lowest canonical orbitals of each spin.
    The supplied molecular orbitals are retained without reoptimization.
    """
    determinants = _sector_determinants(n_up, n_down)
    determinant_index = {determinant: i for i, determinant in enumerate(determinants)}
    dimension = len(determinants)
    hamiltonian = np.zeros((dimension, dimension), dtype=float)

    # One-electron operator sum_{pq,sigma} h_pq a^dagger_p a_q.
    for spin_offset in (0, 4):
        for p in range(4):
            for q in range(4):
                coefficient = molecular.hcore_mo[p, q]
                if abs(coefficient) < 1.0e-15:
                    continue
                hamiltonian += coefficient * _operator_matrix(
                    determinants,
                    determinant_index,
                    ((False, q + spin_offset), (True, p + spin_offset)),
                )

    # 1/2 sum_{pqrs,sigma,sigma'} v_{pq;rs} c^dagger_p c^dagger_q c_s c_r.
    # v_{pq;rs} is the unantisymmetrized spatial Coulomb integral (p r | q s).
    for spin_p in (0, 4):
        for spin_q in (0, 4):
            for p, q, r, s in itertools.product(range(4), repeat=4):
                coefficient = 0.5 * molecular.eri_mo[p, r, q, s]
                if abs(coefficient) < 1.0e-15:
                    continue
                hamiltonian += coefficient * _operator_matrix(
                    determinants,
                    determinant_index,
                    (
                        (False, r + spin_p),
                        (False, s + spin_q),
                        (True, q + spin_q),
                        (True, p + spin_p),
                    ),
                )

    hamiltonian = 0.5 * (hamiltonian + hamiltonian.T)
    hf_determinant = ((1 << n_up) - 1) | (((1 << n_down) - 1) << 4)
    hf_state = np.zeros(dimension, dtype=float)
    hf_state[determinant_index[hf_determinant]] = 1.0
    return SectorData(
        matrix=hamiltonian,
        determinants=determinants,
        determinant_index=determinant_index,
        hf_state=hf_state,
    )


def _single_excitation_matrix(
    sector: SectorData, p: int, q: int, spin_offset: int
) -> RealArray:
    return _operator_matrix(
        sector.determinants,
        sector.determinant_index,
        ((False, q + spin_offset), (True, p + spin_offset)),
    )


def build_number_sector(molecular: MolecularData, particles: int = 4) -> SectorData:
    """Assemble all magnetizations at fixed total particle number."""
    if not isinstance(particles, (int, np.integer)) or not 0 <= particles <= 8:
        raise ValueError("The total particle number must be an integer from 0 to 8")
    determinants = tuple(sum(1 << orbital for orbital in occupied)
                         for occupied in itertools.combinations(range(8), particles))
    determinant_index = {det: index for index, det in enumerate(determinants)}
    matrix = np.zeros((len(determinants), len(determinants)))
    hf_state = np.zeros(len(determinants))
    for n_up in range(max(0, particles - 4), min(4, particles) + 1):
        block = build_sector(molecular, n_up, particles - n_up)
        positions = [determinant_index[det] for det in block.determinants]
        matrix[np.ix_(positions, positions)] = block.matrix
        if n_up == (particles + 1) // 2:
            hf_state[positions] = block.hf_state
    return SectorData(matrix, determinants, determinant_index, hf_state)


def build_spin_orbital_generator_pools(
    sector: SectorData,
) -> tuple[ComplexArray, ComplexArray, tuple[str, ...], tuple[str, ...]]:
    """Fixed Hermitian one/two-body pool on all eight spin orbitals.

    Spin-flip terms are included: only total particle number is conserved.
    Return P_I, with diagonal terms and both unscaled Hermitian quadratures.
    """
    singles, doubles, single_labels, double_labels = [], [], [], []

    def append(terms, labels, operator, label, diagonal):
        if diagonal:
            terms.append(operator.astype(complex))
            labels.append(label + ":diagonal")
        else:
            terms.extend(((operator + operator.T).astype(complex),
                          1j * (operator - operator.T)))
            labels.extend((label + ":symmetric", label + ":antisymmetric"))

    for p in range(8):
        append(singles, single_labels, _operator_matrix(
            sector.determinants, sector.determinant_index,
            ((False, p), (True, p))), f"S({p})", True)
    for p, q in itertools.combinations(range(8), 2):
        append(singles, single_labels, _operator_matrix(
            sector.determinants, sector.determinant_index,
            ((False, q), (True, p))), f"S({q}->{p})", False)
    pairs = tuple(itertools.combinations(range(8), 2))
    for a, (p, q) in enumerate(pairs):
        for b in range(a, len(pairs)):
            r, s = pairs[b]
            operator = _operator_matrix(
                sector.determinants, sector.determinant_index,
                ((False, r), (False, s), (True, q), (True, p)))
            append(doubles, double_labels, operator,
                   f"D({(r, s)}->{(p, q)})", a == b)
    if len(singles) != 64 or len(doubles) != 784:
        raise AssertionError("Unexpected full spin-orbital pool size")
    return (np.asarray(singles), np.asarray(singles + doubles),
            tuple(single_labels), tuple(single_labels + double_labels))


def _double_excitation_matrix(
    sector: SectorData,
    target: tuple[int, int],
    source: tuple[int, int],
    spin_offsets: tuple[int, int],
) -> RealArray:
    p, q = target
    r, s = source
    spin_p, spin_q = spin_offsets
    return _operator_matrix(
        sector.determinants,
        sector.determinant_index,
        (
            (False, r + spin_p),
            (False, s + spin_q),
            (True, q + spin_q),
            (True, p + spin_p),
        ),
    )


def build_generator_pools(
    sector: SectorData,
) -> tuple[RealArray, RealArray, tuple[str, ...], tuple[str, ...]]:
    """Return real skew generators K=-iA for the S and S+D pools."""

    singles: list[RealArray] = []
    single_labels: list[str] = []
    for spin_name, spin_offset in (("alpha", 0), ("beta", 4)):
        for p, q in itertools.combinations(range(4), 2):
            excitation = _single_excitation_matrix(sector, p, q, spin_offset)
            singles.append(excitation - excitation.T)
            single_labels.append(f"S({spin_name}:{q}->{p})")

    doubles: list[RealArray] = []
    double_labels: list[str] = []

    # Same-spin disjoint pair rotations: the six orbital pairs form three
    # complementary, adjoint-paired rotations for each spin.
    spatial_pairs = tuple(itertools.combinations(range(4), 2))
    for spin_name, spin_offset in (("alpha", 0), ("beta", 4)):
        for source in spatial_pairs:
            for target in spatial_pairs:
                if target <= source or set(source) & set(target):
                    continue
                excitation = _double_excitation_matrix(
                    sector, target, source, (spin_offset, spin_offset)
                )
                doubles.append(excitation - excitation.T)
                double_labels.append(
                    f"D({spin_name}{spin_name}:{source}->{target})"
                )

    # Opposite-spin disjoint pair rotations.  Vertices (p_alpha,q_beta)
    # form a 4x4 grid; connect unordered pairs differing in both coordinates.
    opposite_spin_pairs = tuple(itertools.product(range(4), repeat=2))
    for source in opposite_spin_pairs:
        for target in opposite_spin_pairs:
            if target <= source or target[0] == source[0] or target[1] == source[1]:
                continue
            excitation = _double_excitation_matrix(
                sector, target, source, (0, 4)
            )
            doubles.append(excitation - excitation.T)
            double_labels.append(f"D(alpha-beta:{source}->{target})")

    if len(singles) != 12 or len(doubles) != 78:
        raise AssertionError(
            f"Unexpected pool sizes: {len(singles)} singles, {len(doubles)} doubles"
        )
    singles_array = np.asarray(singles, dtype=float)
    sd_array = np.concatenate((singles_array, np.asarray(doubles, dtype=float)))
    return (
        singles_array,
        sd_array,
        tuple(single_labels),
        tuple(single_labels + double_labels),
    )


def build_hermitian_generator_pools(
    sector: SectorData,
) -> tuple[ComplexArray, ComplexArray, tuple[str, ...], tuple[str, ...]]:
    """Return all spin-population-preserving Hermitian one/two-body terms.

    Unlike ``build_generator_pools``, this includes both quadratures, diagonal
    terms, and doubles with shared source/target indices. Returned matrices
    are the Hermitian P_I themselves, not the anti-Hermitian -i P_I. There
    are 32 one-body terms and 328 two-body terms (360 raw S+D terms); their
    restrictions to the fixed particle sector contain linear dependencies.
    """
    singles: list[ComplexArray] = []
    single_labels: list[str] = []
    doubles: list[ComplexArray] = []
    double_labels: list[str] = []

    def append_quadratures(terms, labels, excitation, label, diagonal=False):
        if diagonal:
            terms.append(excitation.astype(complex))
            labels.append(label + ":diagonal")
        else:
            terms.extend(((excitation + excitation.T).astype(complex),
                          1j * (excitation - excitation.T)))
            labels.extend((label + ":symmetric", label + ":antisymmetric"))

    for spin_name, spin_offset in (("alpha", 0), ("beta", 4)):
        for p in range(4):
            append_quadratures(singles, single_labels,
                               _single_excitation_matrix(sector, p, p, spin_offset),
                               f"S({spin_name}:{p})", diagonal=True)
        for p, q in itertools.combinations(range(4), 2):
            append_quadratures(singles, single_labels,
                               _single_excitation_matrix(sector, p, q, spin_offset),
                               f"S({spin_name}:{q}->{p})")

    pair_blocks = (
        ("alpha-alpha", tuple(itertools.combinations(range(4), 2)), (0, 0)),
        ("beta-beta", tuple(itertools.combinations(range(4), 2)), (4, 4)),
        ("alpha-beta", tuple(itertools.product(range(4), repeat=2)), (0, 4)),
    )
    for spin_name, pairs, offsets in pair_blocks:
        for source_index, source in enumerate(pairs):
            for target_index in range(source_index, len(pairs)):
                target = pairs[target_index]
                excitation = _double_excitation_matrix(sector, target, source, offsets)
                append_quadratures(doubles, double_labels, excitation,
                                   f"D({spin_name}:{source}->{target})",
                                   diagonal=target_index == source_index)

    if len(singles) != 32 or len(doubles) != 328:
        raise AssertionError("Unexpected general Hermitian pool sizes")
    singles_array = np.asarray(singles, dtype=complex)
    sd_array = np.concatenate((singles_array, np.asarray(doubles, dtype=complex)))
    if not np.allclose(sd_array, sd_array.conj().transpose(0, 2, 1), atol=1e-14, rtol=0):
        raise AssertionError("Non-Hermitian generator in general pool")
    return singles_array, sd_array, tuple(single_labels), tuple(single_labels + double_labels)


def build_reference_hermitian_generator_pools(
    sector: SectorData,
) -> tuple[ComplexArray, ComplexArray, tuple[str, ...], tuple[str, ...]]:
    """Hermitian occupied-to-virtual excitations relative to the RHF reference.

    Spatial orbitals 0,1 are occupied and 2,3 are virtual for both spins.
    Both quadratures of every allowed reference single/double are included.
    Diagonal and occupied-occupied/virtual-virtual rotations are excluded.
    The fixed pools contain 16 singles and 52 singles-plus-doubles terms.
    """
    singles, doubles = [], []
    single_labels, double_labels = [], []

    def append(terms, labels, excitation, label):
        terms.extend(((excitation + excitation.T).astype(complex),
                      1j * (excitation - excitation.T)))
        labels.extend((label + ":symmetric", label + ":antisymmetric"))

    for spin_name, offset in (("alpha", 0), ("beta", 4)):
        for q in (0, 1):
            for p in (2, 3):
                append(singles, single_labels,
                       _single_excitation_matrix(sector, p, q, offset),
                       f"S({spin_name}:{q}->{p})")
    for spin_name, offsets in (("alpha-alpha", (0, 0)), ("beta-beta", (4, 4))):
        append(doubles, double_labels,
               _double_excitation_matrix(sector, (2, 3), (0, 1), offsets),
               f"D({spin_name}:(0,1)->(2,3))")
    for source in itertools.product((0, 1), repeat=2):
        for target in itertools.product((2, 3), repeat=2):
            append(doubles, double_labels,
                   _double_excitation_matrix(sector, target, source, (0, 4)),
                   f"D(alpha-beta:{source}->{target})")
    if len(singles) != 16 or len(doubles) != 36:
        raise AssertionError("Unexpected reference excitation pool size")
    return (np.asarray(singles), np.asarray(singles + doubles),
            tuple(single_labels), tuple(single_labels + double_labels))


def normalize_state(state: ComplexArray) -> ComplexArray:
    norm = float(np.linalg.norm(state))
    if not np.isfinite(norm) or norm == 0.0:
        raise FloatingPointError("Cannot normalize a zero or nonfinite state")
    normalized = np.asarray(state) / norm
    if np.max(np.abs(normalized.imag)) < 5.0e-14:
        return normalized.real
    return normalized


def normalized_real_coefficients(
    coefficients: Sequence[float] | RealArray, dimension: int = 36
) -> RealArray:
    """Validate and normalize real coefficients in determinant basis order.

    The propagation and operator pools in this module use real states.  Complex
    coefficients with a nonzero imaginary part are therefore rejected rather
    than silently discarded.
    """

    values = np.asarray(coefficients)
    if values.shape != (dimension,):
        raise ValueError(f"Expected {dimension} determinant coefficients")
    if np.iscomplexobj(values):
        if np.any(values.imag != 0.0):
            raise ValueError("Initial determinant coefficients must be real")
        values = values.real
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Initial determinant coefficients must be finite")
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        raise ValueError("Initial determinant coefficients cannot all be zero")
    # Scaling first avoids overflow/underflow for valid user-supplied values.
    scaled = values / scale
    return scaled / np.linalg.norm(scaled)


def random_real_state(dimension: int = 36, seed: int = 0) -> RealArray:
    """Draw a reproducible pure state with nonzero real Gaussian coefficients.

    Coefficients follow the order of ``SectorData.determinants``.  Changing the
    seed changes their relative amplitudes; each draw is normalized to one.
    """

    if isinstance(dimension, bool) or int(dimension) != dimension or dimension < 1:
        raise ValueError("State dimension must be a positive integer")
    generator = np.random.default_rng(seed)
    coefficients = generator.standard_normal(int(dimension))
    # A floating-point Gaussian draw can exceptionally be exactly zero.
    zero_coefficients = coefficients == 0.0
    while np.any(zero_coefficients):
        coefficients[zero_coefficients] = generator.standard_normal(
            np.count_nonzero(zero_coefficients)
        )
        zero_coefficients = coefficients == 0.0
    return normalized_real_coefficients(coefficients, int(dimension))


def expectation(state: ComplexArray, operator: ComplexArray) -> float:
    denominator = np.vdot(state, state)
    return float((np.vdot(state, operator @ state) / denominator).real)


def total_energy(
    state: ComplexArray, hamiltonian: ComplexArray, repulsion: float
) -> float:
    return expectation(state, hamiltonian) + float(repulsion)


def phase_invariant_state_distance(
    state_a: ComplexArray, state_b: ComplexArray
) -> float:
    normalized_a = normalize_state(state_a)
    normalized_b = normalize_state(state_b)
    overlap = min(1.0, float(abs(np.vdot(normalized_a, normalized_b))))
    return math.sqrt(max(0.0, 2.0 - 2.0 * overlap))


def crank_nicolson_cite_step(
    state: RealArray,
    hamiltonian: RealArray,
    delta_tau: float,
    *,
    tolerance: float = 1.0e-13,
    maximum_iterations: int = 100,
) -> tuple[RealArray, int]:
    """One centered self-consistent Crank--Nicolson CITE step.

    The half-step generator is obtained from Eq. (21) of Penz and van
    Leeuwen, and the final linear solve is their Eq. (22).  The solved state is
    normalized after every full step.
    """

    state = normalize_state(state).real
    identity = np.eye(hamiltonian.shape[0], dtype=float)
    half_step = 0.5 * float(delta_tau)
    self_consistent = state.copy()
    generator = hamiltonian - expectation(
        self_consistent, hamiltonian
    ) * identity
    for iteration in range(1, maximum_iterations + 1):
        updated = (identity - half_step * generator) @ state
        new_generator = hamiltonian - expectation(updated, hamiltonian) * identity
        if np.linalg.norm(updated - self_consistent) <= tolerance * (
            1.0 + np.linalg.norm(updated)
        ):
            self_consistent = updated
            generator = new_generator
            break
        self_consistent = updated
        generator = new_generator
    else:
        raise RuntimeError(
            "Crank--Nicolson half-step self-consistency failed to converge"
        )

    rhs = (identity - half_step * generator) @ state
    propagated = np.linalg.solve(identity + half_step * generator, rhs)
    return normalize_state(propagated).real, iteration


def projective_cqite_generator(
    state: RealArray,
    hamiltonian: RealArray,
    skew_pool: RealArray,
    *,
    column_tolerance: float = 1.0e-12,
    svd_rcond: float = 1.0e-10,
) -> tuple[RealArray, float, RealArray]:
    """Return K=-iA, the projective residual, and pool coefficients."""

    state = normalize_state(state).real
    energy = expectation(state, hamiltonian)
    target = -(hamiltonian @ state - energy * state)
    directions = np.einsum("kij,j->ik", skew_pool, state, optimize=True)
    column_norms = np.linalg.norm(directions, axis=0)
    active = column_norms > column_tolerance
    coefficients = np.zeros(skew_pool.shape[0], dtype=float)
    if np.any(active):
        active_coefficients = np.linalg.lstsq(
            directions[:, active], target, rcond=svd_rcond
        )[0]
        coefficients[active] = active_coefficients
    approximation = directions @ coefficients
    residual = float(np.linalg.norm(target - approximation))
    skew_generator = np.einsum(
        "k,kij->ij", coefficients, skew_pool, optimize=True
    )
    skew_generator = 0.5 * (skew_generator - skew_generator.T)
    return skew_generator, residual, coefficients


def cqite_step(
    state: RealArray,
    hamiltonian: RealArray,
    skew_pool: RealArray,
    delta_tau: float,
    *,
    column_tolerance: float = 1.0e-12,
    svd_rcond: float = 1.0e-10,
) -> tuple[RealArray, float]:
    generator, residual, _ = projective_cqite_generator(
        state,
        hamiltonian,
        skew_pool,
        column_tolerance=column_tolerance,
        svd_rcond=svd_rcond,
    )
    if np.linalg.norm(generator) < 1.0e-15:
        return normalize_state(state).real, residual
    # Since K=-iA is real skew-symmetric, exp(dt K)=exp(-i dt A).
    propagated = expm(float(delta_tau) * generator) @ state
    return normalize_state(propagated).real, residual


def simulate_fixed_geometry(
    bond_angstrom: float,
    config: BenchmarkConfig | None = None,
    *,
    keep_rows: bool = True,
    progress: bool = False,
    delta_tau: float | None = None,
    number_of_steps: int | None = None,
    initial_state: Sequence[float] | RealArray | None = None,
) -> FixedTrajectoryResult:
    """Propagate CITE and both pools from one common normalized pure state.

    The default remains the RHF determinant.  Set ``initial_state_kind`` to
    ``"random"`` in the configuration to vary all determinant coefficients by
    ``initial_state_seed``, or supply explicit real ``initial_state`` values.
    """

    config = BenchmarkConfig() if config is None else config
    step_size = config.delta_tau if delta_tau is None else float(delta_tau)
    if number_of_steps is None:
        steps = (
            config.number_of_steps
            if delta_tau is None
            else config.steps_for(step_size)
        )
    else:
        steps = int(number_of_steps)
    molecular = build_molecule(float(bond_angstrom))
    sector = build_sector(molecular)
    singles_pool, sd_pool, _, _ = build_generator_pools(sector)
    if initial_state is not None:
        prepared_state = normalized_real_coefficients(
            initial_state, len(sector.determinants)
        )
        initial_kind = "supplied"
        initial_seed = None
    elif config.initial_state_kind == "rhf":
        prepared_state = sector.hf_state.copy()
        initial_kind = "rhf"
        initial_seed = None
    elif config.initial_state_kind == "random":
        prepared_state = random_real_state(
            len(sector.determinants), config.initial_state_seed
        )
        initial_kind = "random"
        initial_seed = config.initial_state_seed
    else:
        raise ValueError("initial_state_kind must be 'rhf' or 'random'")
    eigenvalues, eigenvectors = np.linalg.eigh(sector.matrix)
    ground_vectors = eigenvectors[:, np.isclose(
        eigenvalues, eigenvalues[0], rtol=0.0, atol=1.0e-10
    )]
    ground_overlap = float(np.linalg.norm(ground_vectors.T @ prepared_state))
    states = {
        "CITE": prepared_state.copy(),
        "CQITE_singles": prepared_state.copy(),
        "CQITE_SD": prepared_state.copy(),
    }
    rows: list[dict[str, object]] = []
    cn_iterations: list[int] = []

    for step in range(steps + 1):
        tau = step * step_size
        if keep_rows:
            _, residual_s, _ = projective_cqite_generator(
                states["CQITE_singles"],
                sector.matrix,
                singles_pool,
                column_tolerance=config.tangent_column_tolerance,
                svd_rcond=config.tangent_svd_rcond,
            )
            _, residual_sd, _ = projective_cqite_generator(
                states["CQITE_SD"],
                sector.matrix,
                sd_pool,
                column_tolerance=config.tangent_column_tolerance,
                svd_rcond=config.tangent_svd_rcond,
            )
            rows.append(
                {
                    "step": step,
                    "tau_Eh_inv": tau,
                    "E_CITE_Eh": total_energy(
                        states["CITE"], sector.matrix, molecular.nuclear_repulsion
                    ),
                    "E_CQITE_singles_Eh": total_energy(
                        states["CQITE_singles"],
                        sector.matrix,
                        molecular.nuclear_repulsion,
                    ),
                    "E_CQITE_SD_Eh": total_energy(
                        states["CQITE_SD"],
                        sector.matrix,
                        molecular.nuclear_repulsion,
                    ),
                    "singles_projection_residual": residual_s,
                    "SD_projection_residual": residual_sd,
                }
            )
        if step == steps:
            break

        states["CITE"], iterations = crank_nicolson_cite_step(
            states["CITE"],
            sector.matrix,
            step_size,
            tolerance=config.crank_nicolson_tolerance,
            maximum_iterations=config.crank_nicolson_max_iterations,
        )
        cn_iterations.append(iterations)
        states["CQITE_singles"], _ = cqite_step(
            states["CQITE_singles"],
            sector.matrix,
            singles_pool,
            step_size,
            column_tolerance=config.tangent_column_tolerance,
            svd_rcond=config.tangent_svd_rcond,
        )
        states["CQITE_SD"], _ = cqite_step(
            states["CQITE_SD"],
            sector.matrix,
            sd_pool,
            step_size,
            column_tolerance=config.tangent_column_tolerance,
            svd_rcond=config.tangent_svd_rcond,
        )
        if progress and (step + 1) % 100 == 0:
            print(f"  H4 R={bond_angstrom:g}: step {step + 1}/{steps}")

    return FixedTrajectoryResult(
        bond_angstrom=float(bond_angstrom),
        molecular=molecular,
        sector=sector,
        rows=rows,
        final_states={name: state.copy() for name, state in states.items()},
        cn_iterations=cn_iterations,
        initial_state=prepared_state.copy(),
        initial_state_kind=initial_kind,
        initial_state_seed=initial_seed,
        initial_ground_state_overlap=ground_overlap,
    )


def run_time_step_study(
    bond_angstrom: float, config: BenchmarkConfig | None = None
) -> list[dict[str, object]]:
    config = BenchmarkConfig() if config is None else config
    rows: list[dict[str, object]] = []
    for delta_tau in config.timestep_grid:
        result = simulate_fixed_geometry(
            bond_angstrom,
            config,
            keep_rows=False,
            progress=False,
            delta_tau=delta_tau,
            number_of_steps=config.steps_for(delta_tau),
        )
        cite = result.final_states["CITE"]
        sd = result.final_states["CQITE_SD"]
        rows.append(
            {
                "delta_tau_Eh_inv": delta_tau,
                "CQITE_SD_state_distance_to_CITE": phase_invariant_state_distance(
                    sd, cite
                ),
                "CQITE_SD_energy_difference_to_CITE_Eh": abs(
                    total_energy(
                        sd, result.sector.matrix, result.molecular.nuclear_repulsion
                    )
                    - total_energy(
                        cite,
                        result.sector.matrix,
                        result.molecular.nuclear_repulsion,
                    )
                ),
            }
        )
    return rows


def validation_landmarks(bond_angstrom: float = 1.5) -> dict[str, float]:
    """Return inexpensive chemistry regression landmarks."""

    molecule = build_molecule(bond_angstrom)
    sector = build_sector(molecule)
    hf_sector_energy = total_energy(
        sector.hf_state, sector.matrix, molecule.nuclear_repulsion
    )
    return {
        "rhf_total_energy": molecule.rhf_total_energy,
        "hf_sector_total_energy": hf_sector_energy,
        "fci_total_energy": float(np.linalg.eigvalsh(sector.matrix)[0])
        + molecule.nuclear_repulsion,
    }


__all__ = (
    "BenchmarkConfig",
    "FixedTrajectoryResult",
    "MolecularData",
    "SectorData",
    "build_generator_pools",
    "build_molecule",
    "build_sector",
    "cqite_step",
    "crank_nicolson_cite_step",
    "expectation",
    "normalize_state",
    "phase_invariant_state_distance",
    "projective_cqite_generator",
    "run_time_step_study",
    "simulate_fixed_geometry",
    "total_energy",
    "validation_landmarks",
)
