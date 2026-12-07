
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
from visualizer import plot_results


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

def make_problem():
    """Create the same spacecraft environment for all three solvers."""

    # Five elliptical obstacles: [center_x, center_y], [a, b]
    obstacle_specs = [
        ([-60.0, 15.0], [12.0, 14.0]),
        ([-55.0, -55.0], [15.0, 12.0]),
        ([0.0, 38.0], [15.0, 12.0]),
        ([5.0, -40.0], [14.0, 13.0]),
        ([60.0, -18.0], [13.0, 12.0])
    ]

    # Apply the same safety margin to every obstacle
    obstacles = [
        Obstacle(
            center=np.array(center),
            axes=np.array(axes) + SAFETY_MARGIN
        )
        for center, axes in obstacle_specs
    ]

    # Standardized spacecraft problem
    problem = Problem(
        x0=np.array([-100.0, -40.0, 0.0, 0.0]),
        goal=np.array([100.0, 40.0, 0.0, 0.0]),

        N=40,                       # Number of timesteps
        dt=15.0,                    # Seconds per timestep
        orbital_radius=6_771_000.0,

        u_max=0.2,                  # Maximum impulse magnitude (m/s)
        v_max=1.0,                  # Maximum velocity (m/s)
        max_range=250.0,            # Maximum distance from goal (m)

        obstacles=obstacles,

        epsilon_p=3.0,              # Terminal position tolerance (m)
        epsilon_v=0.1               # Terminal velocity tolerance (m/s)
    )

    return problem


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


def save_comparison(comparisons):
    """Save the comparison table as a CSV file."""

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "comparison.csv"

    rows = list(comparisons.values())

    with open(output_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nComparison saved to: {output_file}")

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

def main():

    print("\nStarting spacecraft optimization comparison...")

    # Step 1: Define one shared problem
    problem = make_problem()

    print(f"Timesteps: {problem.N}")
    print(f"Timestep duration: {problem.dt} seconds")
    print(f"Total duration: {problem.N * problem.dt} seconds")
    print(f"Number of obstacles: {len(problem.obstacles)}")

    # Step 2: Define which solvers to run
    solvers = {
        "SCP": run_scp,
        "SQP": run_sqp,
        "MPPI": run_mppi
    }

    results = {}
    comparisons = {}

    # Step 3: Run the three solvers independently
    for name, solver in solvers.items():

        print(f"\nRunning {name}...", flush=True)

        try:
            result = run_timed(name, solver, problem)

            results[name] = result

            # Calculate common metrics
            comparisons[name] = evaluate(problem, result)
            
            # Print detailed constraint checks for this solver
            print_constraint_checks(problem, comparisons[name])

            print(f"{name} finished.")
            print(f"Status: {result.status}")
            print(f"Runtime: {result.runtime_s:.3f} seconds")

        except Exception as error:

            # Record which solver failed without stopping the others
            print(f"{name} failed: {error}")

    if len(results) == 0:
        raise RuntimeError("All three solvers failed.")

    # Step 4: Print comparison table
    print_comparison(comparisons)

    # Step 5: Save numerical results
    save_comparison(comparisons)

    # Step 6: Generate plots using visualizer.py
    print("\nGenerating comparison graphs...")

    plot_results(
        problem,
        results,
        comparisons,
        SAFETY_MARGIN,
        output_dir="results"
    )

    print("\nComparison complete.")


# This is required to execute main() when running python main.py
if __name__ == "__main__":
    main()



