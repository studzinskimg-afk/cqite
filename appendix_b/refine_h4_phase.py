"""Finite-time refinement and initial-phase controls for the off-diagonal H4 pool."""

import numpy as np
from threadpoolctl import threadpool_limits

from .run_h4_phase import OUTPUTS, run

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for step, phase in (
            (0.01, 7 * np.pi / 20),
            (0.005, 7 * np.pi / 20),
            (0.02, 0.0),
            (0.02, np.pi / 4),
            (0.02, np.pi / 2),
        ):
            print(step, phase)
            run(step, 10, phase, OUTPUTS / f"h4_phase_{step:g}_10_{phase:.6g}")
