# Projective Constrained Quantum Imaginary-Time Evolution

Python simulations, plotting scripts, reference trajectories and numerical checks for *Projective Constrained Quantum Imaginary-Time Evolution*. Run the commands from the repository root. Generated results go into `outputs/`.

| Paper | Calculation | Reproduce the plots |
| --- | --- | --- |
| Sec. V and Appendix A, Figs. 1, 3 and 4 | Two-spin XXZ model | `python run_spin.py` |
| Sec. VI, Fig. 2 | Linear H₄ with singles and singles plus doubles | `python plot_h4.py` |
| Appendix B, Fig. 5 | [Linear H₄ with 24 off-diagonal singles](appendix_b/README.md) | `python -m appendix_b.compare_h4_phase` |

The two full molecular pools contain the identity on the four-electron space. The [Appendix B calculation](appendix_b/) compares the zero-phase and joint fits with the same restricted pool and the same three occupation constraints. The [energy difference](appendix_b/reference/h4_phase.pdf) favors joint optimization at early times for the complex initial state and reverses at longer times.

## Installation

Use **Python 3.11** and create a virtual environment:

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux. Then install the dependencies:

```sh
python -m pip install -r requirements.txt
```

The NumPy and SciPy versions match the archived H4 calculation. For the optional compiled rotation products used in that calculation, install:

```sh
python -m pip install -r requirements-fast.txt
```

## Spin examples

Recompute the spin curves and save CSV data and PDF figures:

```sh
python run_spin.py
```

The three datasets correspond to the draft's limiting-state example, trajectory comparison, and generator comparison. The reference PGFPlots files are in `reference/figures/`.

## H4 with full singles and doubles pools

Recreate the molecular energy plot directly from the archived scalar trajectories:

```sh
python plot_h4.py
```

The figure is saved as `outputs/figures/h4_occupation_constrained_panels.pdf`, together with a PNG preview. `data/h4_reference/trajectories.csv` contains the energies and all four orbital occupations at every step; `report.json` records the original run parameters and diagnostics.

### Recompute the full-pool trajectories

The simulation uses the full 70-determinant four-electron space, with fixed singles and singles-plus-doubles pools. Defaults reproduce the draft's complex initialization, `delta_tau = 0.02`, and 10,000 steps for each pool.

```sh
python run_h4.py --pool singles --compiled-products
python run_h4.py --pool sd --compiled-products
python run_h4.py --combine
python plot_h4.py --data-dir outputs/h4
```

Omit `--compiled-products` to use the NumPy rotation implementation. Each pool writes its own state history and report into `outputs/h4/`. The combine command creates `trajectories.npz`, `trajectories.csv`, and `report.json` for both pools. These generated histories contain the states and fitted coefficients as well as scalar observables.

For a short run in a separate output directory:

```sh
python run_h4.py --pool singles --steps 2 --output-dir outputs/smoke
python run_h4.py --pool sd --steps 2 --output-dir outputs/smoke
python run_h4.py --combine --output-dir outputs/smoke
```

`data/h4_input.npz` supplies the exact archived Hamiltonian, determinant ordering, occupation targets, ground state, and real four-determinant amplitudes. The runner applies the relative phases `(0, 7*pi/20, 0, 0)` before evolving either pool.

To rebuild these inputs from STO-3G Gaussian integrals, RHF orbitals, and FCI diagonalization:

```sh
python prepare_h4_input.py --output outputs/h4_input.npz
python run_h4.py --pool singles --input outputs/h4_input.npz --compiled-products
python run_h4.py --pool sd --input outputs/h4_input.npz --compiled-products
```

The molecular core computes these quantities using NumPy and SciPy. Electronic energies exclude nuclear repulsion. The fixed four-determinant support and orbital-sign convention are part of the specified initialization.

## H4 with off-diagonal singles

The [Appendix B instructions](appendix_b/README.md) cover the full runs, the real initial state, step refinement and an independent calculation. Both scripts below read the stored inputs. The first generates Figure 5 and the comparison CSV. The second independently recomputes both 10,000-step trajectories and compares every energy with the reference.

```sh
python -m appendix_b.compare_h4_phase
python -m appendix_b.replay
```

## Numerical checks

```sh
python checks/check_phase.py
python checks/check_theory.py
python checks/check_spin.py
python checks/check_h4.py
```

These check the phase-minimization identities, constrained energy rates, singular examples, propagation bounds, and the spin plotting coordinates. The H4 check also validates the archived scalar trajectories and selected states, the singles one-particle spectrum invariant, and the first two recomputed steps of each pool. Comparisons use numerical tolerances; floating-point results can vary slightly across platforms.

## Files and provenance

| File | Purpose |
| --- | --- |
| `run_spin.py` | Recompute and plot the spin examples |
| `run_h4.py` | Run the occupation-constrained H4 trajectories |
| `prepare_h4_input.py` | Rebuild the molecular input from integrals and FCI |
| `plot_h4.py` | Plot archived or newly computed H4 trajectories |
| `h4_selfcontained_core.py` | STO-3G integrals, RHF, determinant Hamiltonian, operator pools |
| `h4_occupation_constrained_cqite.py` | Generator fit, symmetric products, occupation corrections |
| `compiled_products.py` | Optional Numba implementation of the ordered products |
| `appendix_b/` | Restricted-pool runs, Figure 5, independent replay and reference data |
| `checks/` | Independent numerical checks |
| `data/` | Small molecular input and archived scalar trajectories |
| `reference/` | Draft figures, source provenance, and validation information |

The two molecular core modules and optional accelerator are copies of the original calculation code. The run and plotting entry points have been adapted for this repository's paths and command-line options. The spin plotting entry point uses the models evaluated by the independent spin check. `reference/source_provenance.json` records the original source paths and SHA-256 hashes of copied files. The archived H4 report retains the original production-code hashes and software versions; newly generated reports describe the code used for that run.

## Package validation

The package was checked with Python 3.11 and the supplied dependencies. All four numerical checks passed. The three spin datasets and PDF figures were regenerated, both H4 pools were run for two steps using the compiled products, and the combined output was plotted. Rebuilt molecular inputs agree with the archived inputs to floating-point precision and were used in a separate short run. The complete 10,000-step scalar trajectories and sampled states are reference data from the original calculation. Details are recorded in `reference/validation.json`.

To verify the files in an unmodified checkout on macOS, run `shasum -a 256 -c reference/files.sha256`. On Linux, use `sha256sum -c reference/files.sha256`. The manifest covers every tracked file except the manifest itself.
