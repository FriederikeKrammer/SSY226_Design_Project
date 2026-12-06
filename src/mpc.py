"""MPC step, plan the next N hours to minimize grid import."""

import numpy as np
import cvxpy as cp


def solve_step(pv: np.ndarray, load: np.ndarray, soc_now: float, capacity: float):
    """Solve the MPC optimization problem for the next H hours."""

    H = len(pv)
    grid_import = cp.Variable(H, nonneg=True)
    charge = cp.Variable(H, nonneg=True)
    discharge = cp.Variable(H, nonneg=True)
    surplus = cp.Variable(H, nonneg=True)
    soc = cp.Variable(H + 1, nonneg=True)

    constraints = [
        soc[0] == soc_now,  # 1. start from the current state of charge
        soc[1:] == soc[:-1] + charge - discharge,  # 2. SOC dynamics
        soc <= capacity,  # 3. SOC limit
        pv + grid_import + discharge == load + charge + surplus,  # 4. power balance
    ]
    objective = cp.Minimize(cp.sum(grid_import) - 0.001 * soc[H])
    cp.Problem(objective, constraints).solve(solver=cp.HIGHS)

    return {
        "grid_import": grid_import.value,
        "charge": charge.value,
        "discharge": discharge.value,
        "surplus": surplus.value,
        "soc": soc.value,
    }


if __name__ == "__main__":
    import numpy as np

    print(
        solve_step(
            pv=np.array([5.0, 0.0, 0.0]), load=np.array([1.0, 2.0, 2.0]), soc_now=0.0, capacity=10.0
        )
    )
