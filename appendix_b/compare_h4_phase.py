"""Generate the signed energy difference in the manuscript and compare all grids."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent


def read(folder):
    a, b = [
        np.genfromtxt(folder / (label + ".csv"), names=True, delimiter=",")
        for label in ("ordinary", "joint")
    ]
    assert np.array_equal(a["tau"], b["tau"])
    return a, b, a["tau"], a["gap_mEh"] - b["gap_mEh"]


def compare(root, dest):
    cases = {}
    table = []
    # Only use the published protocols. An extra smoke test must not change the plot.
    for ref in sorted((base / "reference").glob("h4_phase_*")):
        f = root / ref.name
        if not (f / "summary.json").is_file():
            raise SystemExit(
                f"Missing {f}. Run all three simulation commands in appendix_b/README.md."
            )
        info = json.loads((f / "summary.json").read_text())
        dt = info["step"]
        a, b, t, diff = read(f)
        assert len(t) == info["steps"] + 1 and np.allclose(
            t, dt * np.arange(len(t)), rtol=0, atol=1.0e-12
        )
        assert np.all(np.isfinite(diff))
        if root != base / "reference":
            ar, br, tr, _ = read(ref)
            assert np.array_equal(t, tr)
            for fresh, saved in ((a, ar), (b, br)):
                for key in ("energy", "fidelity", "distance_I", "gain"):
                    np.testing.assert_allclose(
                        fresh[key], saved[key], atol=1.0e-8, rtol=0, err_msg=f"{f.name} {key}"
                    )
        cross = np.where((diff[:-1] > 0) & (diff[1:] <= 0) & (t[:-1] > 1))[0]
        if info["phase"] == 0:
            assert max(abs(diff)) < 1e-8
        else:
            assert min(a["distance_I"]) > 0 and min(b["distance_I"]) > 0
        for z in [a, b]:
            assert max(z["occupation_error"]) < 2.2e-14
            assert np.max(z["explicit_I_defect"]) < 1e-10
            assert max(abs(z["gain"] - (z["mean_ordinary"] / z["distance_I"]) ** 2)) < 1e-10
        if info["phase"] == 0:
            cross = []
        print(
            f.name,
            "peak",
            round(float(max(diff)), 7),
            "at",
            t[np.argmax(diff)],
            "crossing brackets",
            [(t[i], t[i + 1]) for i in cross[:2]],
            "max difference on real control" if info["phase"] == 0 else "",
            max(abs(diff)) if info["phase"] == 0 else "",
        )
        if np.isclose(info["phase"], 7 * np.pi / 20):
            if dt not in cases or t[-1] > cases[dt][0][-1]:
                cases[dt] = (t, diff)
            if dt == 0.02:
                print(
                    "Corrections per step",
                    [np.unique(z["corrections"][1:], return_counts=True) for z in (a, b)],
                )
                assert min(a["distance_I"]) > 0.54 and min(b["distance_I"]) > 0.54
                assert len(cross) == 1 and 29.4 < t[cross[0]] < 29.6
                assert np.all(a["corrections"][1:] == 3) and np.all(b["corrections"][1:] == 3)
                assert diff[round(5 / dt)] > 6 and diff[-1] < -1
        for time in [0, 1, 2, 5, 10, 20, 30, 40, 100, 200]:
            if time <= t[-1]:
                j = round(time / dt)
                table.append(
                    [
                        info["phase"],
                        dt,
                        t[-1],
                        time,
                        a["energy"][j],
                        b["energy"][j],
                        diff[j],
                        a["fidelity"][j],
                        b["fidelity"][j],
                    ]
                )
        print("at 5 and 10 (mEh)", diff[round(5 / dt)], diff[round(10 / dt)])
    with (dest / "comparison.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "phase_rad",
                "step",
                "end",
                "tau",
                "ordinary_Eh",
                "joint_Eh",
                "ordinary_minus_joint_mEh",
                "ordinary_F",
                "joint_F",
            ]
        )
        writer.writerows(table)
    return cases


def plot(cases, root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.55,
            "pdf.fonttype": 42,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
        }
    )
    fig, ax = plt.subplots(figsize=(3.38, 2.0))
    fig.subplots_adjust(left=0.144, right=0.957, bottom=0.22, top=0.964)
    ax.set_xscale("log")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe3e6", lw=0.45)
    ax.axhline(0, color="#525c64", lw=0.65)
    t, y = cases[0.02]
    ax.plot(t[1:], y[1:], color="#007770", lw=1.45, label=r"$0.02$")
    for step, ts, marker, col in [
        (0.01, [0.08, 0.2, 0.6, 1.3, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40], "o", "#b44b15"),
        (0.005, [0.12, 0.35, 0.9, 1.6, 2.5, 3.5, 4.5, 5.5, 7, 9], "+", "#253D5D"),
    ]:
        ts = np.array(ts)
        ax.plot(
            ts,
            cases[step][1][np.rint(ts / step).astype(int)],
            marker,
            ms=3.6 if marker == "o" else 4.8,
            markeredgewidth=0.8,
            markerfacecolor="white",
            color=col,
            label="$%g$" % step,
        )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks([0.02, 0.1, 1, 5, 10, 30, 200], ["0.02", "0.1", "1", "5", "10", "30", "200"])
    ax.minorticks_off()
    ax.set_xlim(0.02, 210)
    ax.set_ylim(-2, 6.8)
    ax.set_yticks([-2, 0, 2, 4, 6])
    ax.set_xlabel(r"Imaginary time $\tau$ ($E_h^{-1}$)", labelpad=1.3)
    ax.set_ylabel(r"$\Delta E$ ($\mathrm{m}E_h$)", labelpad=1.2)
    ax.legend(
        loc="upper left",
        title=r"$\Delta\tau\, E_h$",
        frameon=False,
        borderpad=0.15,
        handlelength=1.6,
        handletextpad=0.45,
        labelspacing=0.25,
    )
    fig.savefig(root / "h4_phase.pdf", metadata={"CreationDate": None})
    fig.savefig(root / "h4_phase.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--computed",
        action="store_true",
        help="Check all newly computed runs against the archive and plot them.",
    )
    args = parser.parse_args()
    dest = base.parent / "outputs" / "appendix_b"
    dest.mkdir(parents=True, exist_ok=True)
    source = dest if args.computed else base / "reference"
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.setdefault("MPLCONFIGDIR", tmp)
        plot(compare(source, dest), dest)
    print("Figure and comparison table saved in", dest)
