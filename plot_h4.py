#!/usr/bin/env python3
"""Recreate the H4 energy plot from archived CSV or newly generated NPZ data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent


def plot(input_dir, output):
    input_dir, output = Path(input_dir), Path(output)
    report = json.loads((input_dir / "report.json").read_text(encoding="utf-8"))
    if (input_dir / "trajectories.npz").exists():
        with np.load(input_dir / "trajectories.npz", allow_pickle=False) as data:
            tau = data["time"].copy()
            es = data["singles_energy"].copy()
            esd = data["sd_energy"].copy()
    else:
        data = np.genfromtxt(input_dir / "trajectories.csv", delimiter=",", names=True)
        tau, es, esd = (np.atleast_1d(data[name]) for name in ("tau_Eh_inv", "E_S_Eh", "E_SD_Eh"))
    if len(tau) < 2 or not (tau.shape == es.shape == esd.shape):
        raise ValueError("The plot requires matching energy histories with at least two times.")
    e0 = report["ground_energy_Eh"]
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .05})
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    stride = max(1, len(tau) // 16)
    ax.plot(tau, es, color="C4", lw=1.8, ls=(0, (5, 2)), marker="v", markersize=3.3,
            markevery=stride, label="CQITE S")
    ax.plot(tau, esd, color="C1", lw=1.4, marker="s", markersize=3.2,
            markerfacecolor="white", markevery=(stride // 3, stride), label="CQITE S+D")
    ax.axhline(e0, color=".25", ls=":", lw=1.25, label=r"Exact $E_0$")
    ax.text(.98, .12, rf"$E_0={e0:.12f}\,E_h$", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
    ax.set(xlim=(tau[0], tau[-1]), ylim=(e0 - .025, max(es[0], esd[0]) + .02),
           xlabel=r"Imaginary time $\tau$ ($E_h^{-1}$)",
           ylabel=r"Electronic energy $E$ ($E_h$)")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(alpha=.23)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".pdf", ".png"):
        target = output.with_suffix(extension)
        fig.savefig(target, dpi=200)
        print(target)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", "--data-dir", dest="input_dir", type=Path,
                        default=ROOT / "data" / "h4_reference")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs" / "figures" / "h4_occupation_constrained_panels.pdf")
    args = parser.parse_args()
    plot(args.input_dir.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
