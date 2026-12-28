"""Reproduce the three spin figures in CQITE_v2 without a LaTeX installation.

Run ``python run_spin.py`` to write CSV tables and Matplotlib PDFs under
``outputs/spin``. Times and energies use J = 1. The two-dimensional matrices
represent the zero-magnetization sector of the two-spin Hamiltonian.
The CSV columns follow the curve order in the corresponding reference TeX.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)

LIMIT_COLUMNS = (
    "energy_gap_ordinary", "energy_gap_joint",
    "ground_fidelity_ordinary", "ground_fidelity_joint",
    "tau_y_ordinary", "tau_y_joint",
)
PATH_COLUMNS = (
    "energy_ordinary", "energy_joint", "energy_exact",
    "energy_derivative_ordinary", "energy_derivative_joint", "energy_derivative_exact",
    "squared_error_ordinary", "squared_error_joint", "centered_error_ordinary",
    "bures_distance_ordinary", "bures_distance_joint",
)
GENERATOR_COLUMNS = (
    "exact_coefficient_x", "exact_coefficient_y", "exact_coefficient_z",
    "ordinary_coefficient_z", "joint_coefficient_z", "joint_alpha",
    "common_error_ordinary", "common_error_joint", "common_error_centered_ordinary",
    "common_energy_derivative_ordinary", "common_energy_derivative_joint",
    "common_energy_derivative_exact",
)


def expectation(state: np.ndarray, operator: np.ndarray) -> float:
    return float(np.vdot(state, operator @ state).real)


def ket(x: float, y: float, z: float) -> np.ndarray:
    """Normalized pure-state spinor away from the south pole."""
    return np.array([1 + z, x + 1j * y]) / math.sqrt(2 * (1 + z))


def exact_state(hamiltonian: np.ndarray, initial: np.ndarray, tau: float) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    weights = np.exp(-tau * (eigenvalues - eigenvalues[0]))
    state = eigenvectors @ (weights * (eigenvectors.conj().T @ initial))
    return state / np.linalg.norm(state)


def fit(hamiltonian: np.ndarray, state: np.ndarray,
        pool: list[np.ndarray], alpha: float = 0.0) -> tuple:
    """Fit real generator coefficients directly to the complex ket tangent."""
    tangent = expectation(state, hamiltonian) * state - hamiltonian @ state
    columns = np.column_stack([-1j * operator @ state for operator in pool])
    target = tangent + 1j * alpha * state
    coefficients = np.linalg.lstsq(
        np.vstack([columns.real, columns.imag]),
        np.concatenate([target.real, target.imag]), rcond=1e-13,
    )[0]
    residual = columns @ coefficients - target
    squared_error = float(np.vdot(residual, residual).real)
    energy_derivative = float(2 * np.vdot(hamiltonian @ state, columns @ coefficients).real)
    centered_error = float(squared_error - abs(np.vdot(state, residual)) ** 2)
    return coefficients, squared_error, energy_derivative, centered_error


def bures_distance(state: np.ndarray, reference: np.ndarray) -> float:
    overlap = np.vdot(reference, state)
    phase = overlap / abs(overlap) if abs(overlap) else 1.0
    return float(np.linalg.norm(state - reference * phase))


def spin_values(tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the 6, 11 and 12 curves from the paper at one time."""
    # Two-axis example: H0 = tau_x up to a scalar; r(0) = (0, 4/5, 3/5).
    m, radius = 0.8, 0.6
    ordinary = ket(-radius * math.tanh(2 * radius * tau), m,
                   radius / math.cosh(2 * radius * tau))
    joint = exact_state(X, ket(0, m, radius), tau)
    limits = [expectation(state, operator)
              for operator in (I + X, (I - X) / 2, Y)
              for state in (ordinary, joint)]

    # One-axis example: H0 = tau_x - 3/4 tau_z - 1/2 I;
    # r(0) = (0, 4/5, 3/5). Ordinary and joint flows stay on z = 3/5.
    hamiltonian = X - 0.75 * Z - 0.5 * I
    reference = exact_state(hamiltonian, np.array([2, 1j]) / math.sqrt(5), tau)
    ordinary, joint = [
        ket(-0.8 * math.tanh(speed * tau), 0.8 / math.cosh(speed * tau), 0.6)
        for speed in (1.6, 2.5)
    ]
    ordinary_fit = fit(hamiltonian, ordinary, [Z])
    joint_fit = fit(hamiltonian, joint, [Z, I])
    exact_fit = fit(hamiltonian, reference, [X, Y, Z])
    common_ordinary = fit(hamiltonian, reference, [Z])
    common_joint = fit(hamiltonian, reference, [Z, I])
    paths = [expectation(state, hamiltonian) for state in (ordinary, joint, reference)]
    paths += [ordinary_fit[2], joint_fit[2], exact_fit[2],
              ordinary_fit[1], joint_fit[1], ordinary_fit[3]]
    paths += [bures_distance(state, reference) for state in (ordinary, joint)]
    generators = [*exact_fit[0], *ordinary_fit[0], *joint_fit[0],
                  common_ordinary[1], common_joint[1], common_ordinary[3],
                  common_ordinary[2], common_joint[2], exact_fit[2]]
    return np.asarray(limits), np.asarray(paths), np.asarray(generators)


def write_csv(path: Path, times: np.ndarray, values: np.ndarray, columns: tuple) -> None:
    np.savetxt(path, np.column_stack([times, values]), delimiter=",",
               header=",".join(("J_tau",) + columns), comments="", fmt="%.16g")


def derivative_crossing() -> tuple[float, float]:
    lower, upper = 0.0, 1.0
    for _ in range(60):
        tau = (lower + upper) / 2
        if math.cosh(1.6 * tau) / math.cosh(2.5 * tau) > 0.8:
            lower = tau
        else:
            upper = tau
    return tau, -2 / math.cosh(2.5 * tau) ** 2


def plot_results(output: Path, limit_times: np.ndarray, limits: np.ndarray,
                 times: np.ndarray, paths: np.ndarray, generators: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2,
                         "text.usetex": False, "savefig.bbox": "tight"})
    styles = {"ordinary": {"color": "#bf5b17", "linestyle": "--"},
              "joint": {"color": "#2569a6", "linestyle": "-"},
              "exact": {"color": "#333333", "linestyle": ":"},
              "centered": {"color": "#8c4aa8", "linestyle": "-."}}

    def curve(ax, t, values, label, style):
        ax.plot(t, values, label=label, linewidth=1.8, **styles[style])

    def finish(fig, axes, filename):
        for ax in np.asarray(axes).ravel():
            ax.set_xlabel(r"$J\tau$")
            ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(output / filename)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for index, (title, ylabel) in enumerate([
        ("Energy above ground", r"$(E-E_g)/J$"),
        ("Ground-state fidelity", r"$F_g$"),
        ("Conserved ordinary component", r"$\langle\tau_y\rangle$"),
    ]):
        curve(axes[index], limit_times, limits[:, 2 * index], "Ordinary {x, y}", "ordinary")
        curve(axes[index], limit_times, limits[:, 2 * index + 1], "Joint {x, y, I} (exact)", "joint")
        axes[index].set(title=title, ylabel=ylabel, xlim=(0, 3))
    finish(fig, axes, "spin_limits.pdf")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for offset, ax in ((0, axes[0, 0]), (3, axes[0, 1])):
        for j, style in enumerate(("ordinary", "joint", "exact")):
            curve(ax, times, paths[:, offset + j], style.capitalize(), style)
    axes[0, 0].set(title="A  Energy", ylabel=r"$E/J$", ylim=(-1.81, -0.87))
    axes[0, 1].set(title="B  Energy derivative", ylabel=r"$\dot E/J^2$", ylim=(-2.95, 0.1))
    crossing, derivative = derivative_crossing()
    axes[0, 1].plot(crossing, derivative, "o", color=styles["exact"]["color"], markersize=4)
    for index, label, style in [(6, "Ordinary", "ordinary"), (7, "Joint", "joint"),
                                (8, "Centered ordinary", "centered")]:
        curve(axes[1, 0], times, paths[:, index], label, style)
    axes[1, 0].set(title="C  Squared local error", ylabel=r"$\mathcal{E}/J^2$",
                   yscale="log", ylim=(7e-8, 1.5))
    for index, style in ((9, "ordinary"), (10, "joint")):
        curve(axes[1, 1], times, paths[:, index], style.capitalize(), style)
    axes[1, 1].set(title="D  Distance to exact state", ylabel=r"$D_{\mathrm{B}}$", ylim=(0, 0.17))
    for ax in axes.ravel():
        ax.set_xlim(0, 1.6)
    finish(fig, axes, "spin_paths.pdf")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for index, linestyle, label in ((0, "--", "x"), (1, "-.", "y"), (2, "-", "z")):
        axes[0, 0].plot(times, generators[:, index], linestyle=linestyle,
                        color=styles["exact"]["color"], linewidth=1.8, label=label)
    axes[0, 0].set(title="A  Exact generator", ylabel="Coefficient / J", ylim=(-0.82, 1))
    curve(axes[0, 1], times, generators[:, 3], r"$a_{\mathrm{ord}}$", "ordinary")
    curve(axes[0, 1], times, generators[:, 4], r"$a_\star$", "joint")
    axes[0, 1].plot(times, generators[:, 5], color=styles["joint"]["color"],
                    linestyle=":", linewidth=1.8, label=r"$\alpha_\star$")
    axes[0, 1].set(title="B  Optimized generators", ylabel="Coefficient / J", ylim=(-1.05, 1.44))
    for index, label, style in [(6, "Ordinary", "ordinary"), (7, "Joint", "joint"),
                                (8, "Centered ordinary", "centered")]:
        curve(axes[1, 0], times, generators[:, index], label, style)
    axes[1, 0].set(title="C  Common-state error", ylabel=r"$\mathcal{E}/J^2$", ylim=(0, 0.78))
    for index, style in ((9, "ordinary"), (10, "joint"), (11, "exact")):
        curve(axes[1, 1], times, generators[:, index], style.capitalize(), style)
    axes[1, 1].set(title="D  Common-state derivative", ylabel=r"$\dot E/J^2$", ylim=(-2.95, 0.1))
    for ax in axes.ravel():
        ax.set_xlim(0, 1.6)
    finish(fig, axes, "spin_generators.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "spin",
                        help="Destination for three CSV tables and three PDFs.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    limit_times = np.linspace(0, 3, 111)
    times = np.linspace(0, 1.6, 81)
    limits = np.array([spin_values(tau)[0] for tau in limit_times])
    values = [spin_values(tau) for tau in times]
    paths = np.array([value[1] for value in values])
    generators = np.array([value[2] for value in values])
    write_csv(output / "spin_limits.csv", limit_times, limits, LIMIT_COLUMNS)
    write_csv(output / "spin_paths.csv", times, paths, PATH_COLUMNS)
    write_csv(output / "spin_generators.csv", times, generators, GENERATOR_COLUMNS)
    plot_results(output, limit_times, limits, times, paths, generators)
    print(f"Recomputed 29 curves (2,529 points). Results: {output}")


if __name__ == "__main__":
    main()
