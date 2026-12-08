
"""
Main program for comparing SCP, SQP, and MPPI.

1. Define one standardized spacecraft problem.
2. Run all three optimization methods.
3. Calculate the same metrics for every method.
4. Print and save the comparison results.
5. Call visualizer.py to generate graphs.
"""

import time
import csv
import numpy as np

from pathlib import Path
from scipy.linalg import expm

from Problem import Problem, Obstacle, Result
from SCP import solve as solve_scp
from SQP import SQPSolver
from MPPI import MPPI
from Visualizer import plot_results


# ============================================================
# 1. PARAMETERS
# ============================================================

SAFETY_MARGIN = 10.0          # Extra ellipse semi-axis length (m)
BURN_THRESHOLD = 1e-3         # Minimum delta-v magnitude to count as a burn
OBSTACLE_TOLERANCE = 1e-4     # Maximum allowed normalized obstacle violation
NUMERICAL_TOLERANCE = 1e-5    # Tolerance for physical constraints
INTERVAL_SAMPLES = 5          # Samples per timestep for safety evaluation


# ============================================================
# 2. DEFINE ONE STANDARDIZED PROBLEM
# ============================================================


def make_problem(x0, goal, obstacle_specs):
    obstacles = [
        Obstacle(
            center=np.asarray(center, dtype=float),
            axes=np.asarray(axes, dtype=float) + SAFETY_MARGIN
        )
        for center, axes in obstacle_specs
    ]

    return Problem(
        x0=np.asarray(x0, dtype=float),
        goal=np.asarray(goal, dtype=float),
        N=40,
        dt=15.0,
        orbital_radius=6_771_000.0,
        u_max=0.2,
        v_max=1.0,
        max_range=250.0,
        obstacles=obstacles,
        epsilon_p=3.0,
        epsilon_v=0.1
    )

def random_case(rng, n_obstacles=5):
    # Example bounds only: adjust to match the operating region you want to test.
    start_xy = rng.uniform([-120.0, -80.0], [-80.0, 80.0])
    goal_xy  = rng.uniform([80.0, -80.0], [120.0, 80.0])

    x0 = [*start_xy, 0.0, 0.0]
    goal = [*goal_xy, 0.0, 0.0]

    obstacle_specs = []
    while len(obstacle_specs) < n_obstacles:
        center = rng.uniform([-70.0, -70.0], [70.0, 70.0])
        axes = rng.uniform([10.0, 10.0], [18.0, 18.0])

        # Match the expanded axes used when constructing Obstacle objects.
        expanded_axes = axes + SAFETY_MARGIN

        start_outside = (
            np.sum(((start_xy - center) / expanded_axes) ** 2) > 1.0
        )
        goal_outside = (
            np.sum(((goal_xy - center) / expanded_axes) ** 2) > 1.0
        )

        if start_outside and goal_outside:
            obstacle_specs.append((center.tolist(), axes.tolist()))
    return x0, goal, obstacle_specs


# ============================================================
# 3. CALL EACH SOLVER
# ============================================================

def run_scp(problem):
    """Run Sequential Convex Programming."""

    return solve_scp(
        problem,
        max_iterations=150,
        trust_radius=50.0,
        penalty=10000.0,
        tolerance=1e-4,
        verbose=False
    )


def run_sqp(problem):
    """Run Sequential Quadratic Programming."""

    solver = SQPSolver(
        max_iter=150,
        tol=1e-6,
        rho=50.0,
        qp_solver="clarabel",
        verbose=False
    )

    # Your SQP solver returns a dictionary
    output = solver.solve(problem)

    # Convert it to the shared Result format
    result = Result(
        name="SQP",
        X=np.asarray(output["X"]),
        U=np.asarray(output["U"]),
        runtime_s=float(output["runtime"]),
        iterations=int(output["iterations"]),
        status="converged" if output["success"] else str(output["message"])
    )

    return result


def run_mppi(problem):
    """Run Model Predictive Path Integral optimization."""

    # Fixed random seed for reproducible results
    np.random.seed(42)

    solver = MPPI(
        problem,
        K=500,                    # Number of sampled trajectories
        num_iterations=150,
        temperature=5.0,
        noise_sigma=0.05,
        alpha=0.2
    )

    result = solver.solve()

    # Correct zero-based iteration count in the uploaded MPPI.py
    result.iterations += 1

    return result


# ============================================================
# 4. RUN AND TIME SOLVERS
# ============================================================

def run_timed(name, solver, problem):
    """Run one solver and measure total computation time."""

    start_time = time.perf_counter()

    # Call the selected solver
    output = solver(problem)

    runtime = time.perf_counter() - start_time

    # Extract optimized impulses
    U = np.asarray(output.U, dtype=float)

    # Make sure the result has the expected shape
    if U.shape != (problem.N, 2):
        raise ValueError(f"{name} returned an incorrect control shape.")

    if not np.all(np.isfinite(U)):
        raise ValueError(f"{name} returned invalid control values.")

    # Recalculate trajectory using the shared dynamics
    X = problem.rollout(U)

    return Result(
        name=name,
        X=X,
        U=U,
        runtime_s=runtime,
        iterations=int(output.iterations),
        status=str(output.status)
    )


# ============================================================
# 5. SAMPLE TRAJECTORY BETWEEN TIMESTEPS
# ============================================================

def sample_trajectory(problem, U):
    """
    Evaluate the spacecraft trajectory between optimization nodes.

    Uses the same CWH dynamics for all three methods.
    """

    X = problem.rollout(U)

    sample_times = np.linspace(
        0.0,
        problem.dt,
        INTERVAL_SAMPLES,
        endpoint=False
    )

    # Precompute state transition matrices at sample times
    A_samples = [
        expm(problem.Ac * t)
        for t in sample_times
    ]

    sampled_states = []

    for k in range(problem.N):

        # Apply the control impulse
        state_after_burn = X[k] + problem.G @ U[k]

        # Evaluate intermediate states
        for A in A_samples:
            sampled_states.append(A @ state_after_burn)

    # Include the final state
    sampled_states.append(X[-1])

    return np.asarray(sampled_states)


# ============================================================
# 6. CALCULATE COMMON METRICS
# ============================================================

def evaluate(problem, result):
    """Calculate the same performance metrics for every solver."""

    # Existing metrics from Problem.py
    metrics = problem.metrics(result.U)

    # Evaluate intermediate states
    sampled_X = sample_trajectory(problem, result.U)

    # --------------------------------------------------------
    # Total delta-v and number of burns
    # --------------------------------------------------------

    impulse_magnitudes = np.linalg.norm(result.U, axis=1)

    total_delta_v = float(metrics["fuel_cost"])

    # Count meaningful impulses, not optimization iterations
    fuel_burns = int(
        np.count_nonzero(impulse_magnitudes > BURN_THRESHOLD)
    )

    # --------------------------------------------------------
    # Trajectory path length
    # --------------------------------------------------------

    position_changes = np.diff(sampled_X[:, :2], axis=0)

    path_length = float(
        np.sum(np.linalg.norm(position_changes, axis=1))
    )

    # --------------------------------------------------------
    # Obstacle violations
    # --------------------------------------------------------

    max_obstacle_violation = float(metrics["obstacle_violation"])

    for obstacle in problem.obstacles:

        relative_positions = sampled_X[:, :2] - obstacle.center

        normalized_positions = relative_positions / obstacle.axes

        distances = np.linalg.norm(normalized_positions, axis=1)

        violations = np.maximum(0.0, 1.0 - distances)

        max_obstacle_violation = max(
            max_obstacle_violation,
            float(np.max(violations))
        )

    # --------------------------------------------------------
    # Maximum spacecraft speed and operating range
    # --------------------------------------------------------

    sampled_speed = float(
        np.max(np.linalg.norm(sampled_X[:, 2:4], axis=1))
    )

    max_speed = max(
        float(metrics["max_speed"]),
        sampled_speed
    )

    sampled_range = float(
        np.max(
            np.linalg.norm(
                sampled_X[:, :2] - problem.goal[:2],
                axis=1
            )
        )
    )

    max_range = max(
        float(metrics["max_range"]),
        sampled_range
    )

    # --------------------------------------------------------
    # Check whether all common constraints are satisfied
    # --------------------------------------------------------

    feasible = (
        metrics["position_error"] <= problem.epsilon_p + NUMERICAL_TOLERANCE
        and metrics["velocity_error"] <= problem.epsilon_v + NUMERICAL_TOLERANCE
        and max_obstacle_violation <= OBSTACLE_TOLERANCE
        and metrics["max_impulse"] <= problem.u_max + NUMERICAL_TOLERANCE
        and max_speed <= problem.v_max + NUMERICAL_TOLERANCE
        and max_range <= problem.max_range + NUMERICAL_TOLERANCE
    )

    # Return common metric dictionary
    return {
        "method": result.name,
        "status": result.status,
        "feasible": bool(feasible),

        "total_delta_v": total_delta_v,
        "runtime_s": float(result.runtime_s),

        "fuel_burns": fuel_burns,
        "iterations": int(result.iterations),

        "position_error": float(metrics["position_error"]),
        "velocity_error": float(metrics["velocity_error"]),

        "obstacle_violation": float(metrics["obstacle_violation"]),
        "sampled_obstacle_violation": max_obstacle_violation,
        "total_obstacle_violation": float(metrics["total_obstacle_violation"]),

        "max_impulse": float(metrics["max_impulse"]),
        "max_speed": max_speed,
        "max_range": max_range,

        "path_length": path_length
    }


# ============================================================
# 7. PRINT AND SAVE RESULTS
# ============================================================

def print_comparison(comparisons):
    """Display a table comparing the three optimization methods."""

    print("\n" + "=" * 90)
    print("SPACECRAFT TRAJECTORY OPTIMIZATION COMPARISON")
    print("=" * 90)

    print(
        f"{'Method':<8}"
        f"{'Feasible':<12}"
        f"{'Delta-v':<12}"
        f"{'Time (s)':<12}"
        f"{'Burns':<10}"
        f"{'Iterations':<12}"
        f"{'Pos Error':<12}"
    )

    print("-" * 90)

    for metric in comparisons.values():

        print(
            f"{metric['method']:<8}"
            f"{str(metric['feasible']):<12}"
            f"{metric['total_delta_v']:<12.4f}"
            f"{metric['runtime_s']:<12.2f}"
            f"{metric['fuel_burns']:<10}"
            f"{metric['iterations']:<12}"
            f"{metric['position_error']:<12.3f}"
        )



def save_batch(rows, output_file="results/batch_comparison.csv"):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        print("No results to save.")
        return

    # Include fields added to some rows, such as failure messages.
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))

    with output_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Batch results saved to: {output_file}")
#checks
def print_constraint_checks(problem, metrics):
    """Print which physical constraints pass or fail."""

    checks = {
        "Position error": (
            metrics["position_error"],
            problem.epsilon_p + NUMERICAL_TOLERANCE
        ),
        "Velocity error": (
            metrics["velocity_error"],
            problem.epsilon_v + NUMERICAL_TOLERANCE
        ),
        "Obstacle violation": (
            metrics["sampled_obstacle_violation"],
            OBSTACLE_TOLERANCE
        ),
        "Max impulse": (
            metrics["max_impulse"],
            problem.u_max + NUMERICAL_TOLERANCE
        ),
        "Max speed": (
            metrics["max_speed"],
            problem.v_max + NUMERICAL_TOLERANCE
        ),
        "Max range": (
            metrics["max_range"],
            problem.max_range + NUMERICAL_TOLERANCE
        )
    }

    for name, (value, limit) in checks.items():
        status = "PASS" if value <= limit else "FAIL"
        print(f"{status}: {name}: {value:.8f} / {limit:.8f}")


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main(num_tests=2, seed=123):
    rng = np.random.default_rng(seed)

    solvers = {
        "SCP": run_scp,
        "SQP": run_sqp,
        "MPPI": run_mppi,
    }

    rows = []

    for test_id in range(num_tests):
        x0, goal, obstacle_specs = random_case(rng)
        print(obstacle_specs)
        print(x0)
        print(goal)
        problem = make_problem(x0, goal, obstacle_specs)

        print(f"\nTest {test_id + 1}/{num_tests}")

        for name, solver in solvers.items():
            row = {
                "test_id": test_id,
                "seed": seed,
                "solver": name,
                "start_x": float(problem.x0[0]),
                "start_y": float(problem.x0[1]),
                "goal_x": float(problem.goal[0]),
                "goal_y": float(problem.goal[1]),
                "num_obstacles": len(problem.obstacles),
            }

            try:
                result = run_timed(name, solver, problem)
                metrics = evaluate(problem, result)

                # Prefix metric names so they are easy to identify in the CSV.
                row.update({
                    "status": metrics["status"],
                    "feasible": metrics["feasible"],
                    "runtime_s": metrics["runtime_s"],
                    "total_delta_v": metrics["total_delta_v"],
                    "position_error": metrics["position_error"],
                    "velocity_error": metrics["velocity_error"],
                    "iterations": metrics["iterations"],
                    "fuel_burns": metrics["fuel_burns"],
                    "obstacle_violation": metrics["obstacle_violation"],
                    "sampled_obstacle_violation":
                        metrics["sampled_obstacle_violation"],
                    "max_impulse": metrics["max_impulse"],
                    "max_speed": metrics["max_speed"],
                    "max_range": metrics["max_range"],
                    "path_length": metrics["path_length"],
                })

                print(
                    f"  {name}: time={metrics['runtime_s']:.3f}s, "
                    f"Δv={metrics['total_delta_v']:.4f}, "
                    f"position error={metrics['position_error']:.3f}m"
                )

            except Exception as error:
                # Keep the failed attempt in the data instead of stopping the batch.
                row.update({
                    "status": "failed",
                    "feasible": False,
                    "error": str(error),
                })
                print(f"  {name} failed: {error}")

            rows.append(row)

    save_batch(rows)
    print("\nBatch complete.")

if __name__ == "__main__":
    main(num_tests=20, seed=123)