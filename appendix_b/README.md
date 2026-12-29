# Constrained H₄ with spin-preserving off-diagonal singles

[Figure 5](reference/h4_phase.pdf) · [Energy and fidelity table](reference/comparison.csv) · [Independent replay](reference/replay.json)

![The energy difference starts near zero, reaches about 6.3 millihartree and then changes sign near time 29.5.](reference/h4_phase.png)

Run the commands below from the **repository root** after [installing the dependencies](../README.md#installation). All generated files go in `outputs/appendix_b/`. The [archived trajectories](reference/) remain unchanged.

## What the comparison measures

The linear chain has spacing 1.5 Å in STO-3G. The Hamiltonian is electronic, in hartree. Both trajectories start from Eq. (30), with a relative phase of +7π/20 on D12;13. The stored initial amplitudes are real. The scripts explicitly restore the relative phase before evolution. Three spin-summed occupations are prescribed at their FCI values. Total particle number fixes the fourth. All four are checked.

In the 36-dimensional sector with two electrons of each spin, each same-spin mode pair p < q supplies two Hermitian quadratures of T = c†ₚ c_q. The real span has 24 generators. The physical rotation set contains no diagonal terms, spin flips or doubles. Each predictor uses the same pool. The zero-phase fit uses uncentered tangent columns. The joint fit uses centered columns and is checked against an explicit additional −iψ column. There is no separate scalar gate. Both use a symmetric product and the same centered correction within the physical pool.

The signed gap is the zero-phase energy minus the joint energy after correction. Positive values favor joint phase optimization. For a step of 0.02 inverse hartree, the two energies cross between 29.46 and 29.48 inverse hartree.

| Time (1/Eh) | Zero-phase energy (Eh) | Joint energy (Eh) | Difference (mEh) |
| ---: | ---: | ---: | ---: |
| 5 | −3.375645817 | −3.381837915 | +6.19210 |
| 10 | −3.406763259 | −3.410928895 | +4.16564 |
| 200 | −3.424846846 | −3.423435465 | −1.41138 |

The comparison is conditional on the prepared state, pool and time budget. Changing the phase of a single determinant changes the initial state. This is separate from changing the fitted global phase rate.

## Reproduce Figure 5

To check the stored trajectories and draw the figure, run

```sh
python -m appendix_b.compare_h4_phase
```

For a fresh calculation, run the following commands in order. Keep Python assertions enabled. The last command checks the energies, fidelities, distances to the phase direction and squared residual gains against the archived values, then plots the new data.

```sh
python -m appendix_b.run_h4_phase --step 0.02 --end 200
python -m appendix_b.run_h4_phase --step 0.01 --end 40
python -m appendix_b.refine_h4_phase
python -m appendix_b.compare_h4_phase --computed
```

The first command produces both trajectories for all 10,000 steps. The second follows the crossing at half the time step. The third checks step sizes 0.01 and 0.005 through time 10 and initial relative phases 0, π/4 and π/2 at step size 0.02. For a shorter test, use `python -m appendix_b.run_h4_phase --end 10`.

## Independent calculation

```sh
python -m appendix_b.replay
```

This calculation uses [the shared molecular input](../data/h4_input.npz) and builds its own fermionic matrices. It reconstructs the initial weights from the occupation targets, fits the phase rate explicitly and propagates both trajectories before reading any reference energies. It compares all 20,002 energy values and writes `outputs/appendix_b/replay.json`. The archived replay agrees to within 1.53 × 10⁻¹³ Eh. Roundoff varies with the linear algebra library. For reproducible CPU runs, set the thread count to one for the BLAS library in use.

## Read the data

The name of each run directory records the time step, final time and initial relative phase in radians. Full parameters are in `summary.json`. Each of `ordinary.csv` and `joint.csv` begins with the initial state. Subsequent rows are corrected states. Time is in inverse hartree.

| Columns | Interpretation |
|---|---|
| k, tau, energy, gap_mEh, fidelity | Step, time, electronic energy in Eh, excess over FCI in mEh, squared FCI overlap |
| occupation_error, trial_drift, corrections | Maximum absolute error over four occupations after and before restoration, iteration count for the incoming step |
| distance_I, smin | Real distance from −iψ to the uncentered column span and its smallest singular value |
| mean_ordinary, gain | Zero-phase generator expectation in Eh and squared ket loss reduction in Eh² |
| centered_ordinary_sq, joint_sq | Squared horizontal residuals after centering the ordinary fit and after joint fitting, in Eh² |
| drift_rate_ordinary, drift_rate_joint | Largest absolute uncorrected occupation rate for the three enforced constraints in Eh |
| explicit_I_defect | Norm of the difference between the centered and explicitly augmented optimal derivatives |

The two fits used for each local error comparison are evaluated at the **same** state on the indicated trajectory. Comparing the energy columns of the two files at matched times instead compares **different** corrected states.
