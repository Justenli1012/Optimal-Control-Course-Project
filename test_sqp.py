import numpy as np
import matplotlib.pyplot as plt

from Problem import Problem
from SQP import SQPSolver


# --------------------------------------------------
# Problem parameters
# --------------------------------------------------

x0 = np.array([10.0, 10.0, 0.0, 0.0])
goal = np.array([290.0, 290.0, 0.0, 0.0])

N = 30
dt = 40.0
orbital_radius = 6871e3

eps = 1e-3
samples_per_step = 5

use_workspace = False

if use_workspace:
    position_min = np.array([0.0, 0.0])
    position_max = np.array([300.0, 300.0])
else:
    position_min = np.array([-np.inf, -np.inf])
    position_max = np.array([np.inf, np.inf])   

# --------------------------------------------------
# Define unobstructed problem
# --------------------------------------------------

problem_free = Problem(
    x0=x0,
    goal=goal,
    N=N,
    dt=dt,
    orbital_radius=orbital_radius,
    position_min=position_min,
    position_max=position_max
)


# --------------------------------------------------
# Initialize SQP solver
# --------------------------------------------------

solver = SQPSolver(
    max_iter=500,
    tol=1e-5,
    verbose=True,
    qp_solver="clarabel"
)


# --------------------------------------------------
# Solve without obstacles
# --------------------------------------------------

print("\nSolving unobstructed problem...")

result_free = solver.solve(
    problem_free,
    eps=eps,
    samples_per_step=samples_per_step
)

X_free = result_free["X"]
U_free = result_free["U"]

if not result_free["success"]:
    raise RuntimeError(
        "Baseline solver failed: " + result_free["message"]
    )


# --------------------------------------------------
# Obstacle parameters
# --------------------------------------------------

interior_centers = np.array([
    [40, 90],
    [120, 50],
    [220, 60],
    [100, 150],
    [200, 140],
    [40, 230],
    [150, 240],
    [240, 230]
])

interior_radii = np.array([
    25, 30, 30, 30,
    30, 30, 25, 25
])

# Generate exterior obstacles
coords = np.arange(-50, 351, 80)

perimeter_centers = np.array(
    [[-50, y] for y in coords]
    + [[350, y] for y in coords]
    + [[x, -50] for x in coords[1:-1]]
    + [[x, 350] for x in coords[1:-1]]
)

perimeter_radii = np.full(
    len(perimeter_centers), 35.0
)

obstacle_centers = np.vstack([
    interior_centers,
    perimeter_centers
])

obstacle_radii = np.concatenate([
    interior_radii,
    perimeter_radii
])

safety_margin = 5.0

print("\nObstacle Centers:")
print(obstacle_centers)


# --------------------------------------------------
# Define obstacle avoidance problem
# --------------------------------------------------

problem_obs = Problem(
    x0=x0,
    goal=goal,
    N=N,
    dt=dt,
    orbital_radius=orbital_radius,
    obstacle_centers=obstacle_centers,
    obstacle_radii=obstacle_radii,
    safety_margin=safety_margin,
    position_min=position_min,
    position_max=position_max
)


# --------------------------------------------------
# Solve with obstacles
# --------------------------------------------------

print("\nSolving obstacle avoidance problem...")

U_init = U_free.copy()

result = solver.solve(
    problem_obs,
    U_init=U_init,
    eps=eps,
    samples_per_step=samples_per_step
)

X = result["X"]
U = result["U"]

if not result["success"]:
    print("\nWARNING: Obstacle solver did not converge.")
    print(result["message"])

# --------------------------------------------------
# Print results
# --------------------------------------------------

def print_results(name, result, problem):

    print(f"\n--- {name} ---")

    print("Success:", result["success"])
    print("Feasible:", result["feasible"])
    print("Message:", result["message"])
    print("Iterations:", result["iterations"])
    print("Runtime:", result["runtime"])
    print("Total Delta-V:", result["cost"])
    print("Final State:", result["X"][-1])
    print("Goal State:", problem.goal)
    print("Terminal Error:", result["terminal_error"])

    print(
        "Rollout Consistency:",
        np.allclose(
            result["X"],
            problem.rollout(result["U"])
        )
    )


print_results(
    "Unobstructed SQP",
    result_free,
    problem_free
)

print_results(
    "Obstacle Avoidance SQP",
    result,
    problem_obs
)


# --------------------------------------------------
# Delta-v comparison
# --------------------------------------------------

delta_v_free = result_free["cost"]
delta_v_obs = result["cost"]

print("\n--- Delta-V Comparison ---")

print("Without Obstacles:", delta_v_free)
print("With Obstacles:", delta_v_obs)
print("Additional Delta-V:", delta_v_obs - delta_v_free)

if delta_v_free > 0:

    percent_increase = (
        (delta_v_obs - delta_v_free)
        / delta_v_free * 100
    )

    print("Percent Increase:", percent_increase)


# --------------------------------------------------
# Obstacle clearance verification
# --------------------------------------------------

print("\n--- Obstacle Clearance ---")

for i, (center, radius) in enumerate(zip(
    obstacle_centers,
    obstacle_radii
)):

    distances_free = np.linalg.norm(
        X_free[:, :2] - center,
        axis=1
    )

    distances = np.linalg.norm(
        X[:, :2] - center,
        axis=1
    )

    clearance_free = (
        np.min(distances_free)
        - radius
        - safety_margin
    )

    clearance = (
        np.min(distances)
        - radius
        - safety_margin
    )

    print(f"\nObstacle {i + 1}")

    print("Baseline Clearance:", clearance_free)
    print("Optimized Clearance:", clearance)
    print("Constraint Satisfied:", clearance >= -1e-6)


# --------------------------------------------------
# Convergence metrics
# --------------------------------------------------

history = result["history"]

print("\n--- Final Convergence Metrics ---")

for key in ["step_norm", "stationarity", "violation"]:

    if history[key]:
        print(f"{key}: {history[key][-1]}")

if history["alpha"]:
    print("Last Step Size:", history["alpha"][-1])


# --------------------------------------------------
# Plot 1: Spacecraft trajectory
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 8))

from matplotlib.patches import Rectangle

if use_workspace:

    workspace = Rectangle(
        position_min,
        position_max[0] - position_min[0],
        position_max[1] - position_min[1],
        fill=False,
        edgecolor="black",
        linewidth=2,
        label="Workspace Boundary"
    )

    ax.add_patch(workspace)

ax.plot(
    X_free[:, 0],
    X_free[:, 1],
    "--",
    color="gray",
    label="Without Obstacles"
)

ax.plot(
    X[:, 0],
    X[:, 1],
    "o-",
    color="blue",
    label="With Obstacles"
)

ax.scatter(
    x0[0],
    x0[1],
    color="green",
    s=80,
    label="Start",
    zorder=5
)

ax.scatter(
    goal[0],
    goal[1],
    color="red",
    s=80,
    label="Goal",
    zorder=5
)

# Draw obstacles
for i, (center, radius) in enumerate(zip(
    obstacle_centers,
    obstacle_radii
)):

    obstacle = plt.Circle(
        center,
        radius,
        color="red",
        alpha=0.3,
        label="Obstacle" if i == 0 else None
    )

    safety_boundary = plt.Circle(
        center,
        radius + safety_margin,
        color="red",
        fill=False,
        linestyle="--",
        label="Safety Boundary" if i == 0 else None
    )

    ax.add_patch(obstacle)
    ax.add_patch(safety_boundary)

ax.set_xlabel("Radial Position (m)")
ax.set_ylabel("Along-Track Position (m)")
ax.set_title("SQP Spacecraft Obstacle Avoidance")
ax.set_aspect("equal")
ax.legend()
ax.grid()

plt.tight_layout()


# --------------------------------------------------
# Plot 2: Delta-v impulses
# --------------------------------------------------

t = np.arange(N) * dt

plt.figure(figsize=(10, 5))

plt.stem(
    t,
    np.linalg.norm(U_free, axis=1),
    linefmt="gray",
    markerfmt="o",
    basefmt=" ",
    label="Without Obstacles"
)

plt.stem(
    t,
    np.linalg.norm(U, axis=1),
    linefmt="b-",
    markerfmt="bo",
    basefmt=" ",
    label="With Obstacles"
)

plt.xlabel("Time (s)")
plt.ylabel("Delta-V (m/s)")
plt.title("SQP Control Impulses")
plt.legend()
plt.grid()
plt.tight_layout()


# --------------------------------------------------
# Plot 3: Convergence history
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.semilogy(
    np.maximum(history["step_norm"], 1e-16),
    label="Step Norm"
)

plt.semilogy(
    np.maximum(history["stationarity"], 1e-16),
    label="Stationarity"
)

plt.semilogy(
    np.maximum(history["violation"], 1e-16),
    label="Constraint Violation"
)

plt.axhline(
    solver.tol,
    linestyle="--",
    color="red",
    label="Tolerance"
)

plt.xlabel("SQP Iteration")
plt.ylabel("Residual")
plt.title("SQP Convergence History")
plt.legend()
plt.grid()
plt.tight_layout()


# --------------------------------------------------
# Plot 4: Objective convergence
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    result_free["history"]["cost"],
    label="Without Obstacles"
)

plt.plot(
    history["cost"],
    label="With Obstacles"
)

plt.xlabel("SQP Iteration")
plt.ylabel("Smoothed Objective")
plt.title("SQP Objective Convergence")
plt.legend()
plt.grid()
plt.tight_layout()

from scipy.linalg import expm

X_dense = []

samples_per_step = 5

for k in range(N):

    state_after_burn = X[k] + problem_obs.G @ U[k]

    for tau in np.linspace(
        0, dt, samples_per_step, endpoint=False
    ):

        x_dense = (
            expm(problem_obs.Ac * tau)
            @ state_after_burn
        )

        X_dense.append(x_dense)

X_dense.append(X[-1])

X_dense = np.asarray(X_dense)

print("\nDense Trajectory Clearance")

for center, radius in zip(
    obstacle_centers,
    obstacle_radii
):

    distances = np.linalg.norm(
        X_dense[:, :2] - center,
        axis=1
    )

    clearance = (
        np.min(distances)
        - radius
        - safety_margin
    )

    print("Minimum clearance:", clearance)

if use_workspace:

    positions = X_dense[:, :2]

    lower_clearance = np.min(
        positions - position_min
    )

    upper_clearance = np.min(
        position_max - positions
    )

    workspace_clearance = min(
        lower_clearance,
        upper_clearance
    )

    print("\nWorkspace Verification")

    print("Minimum position:", np.min(positions, axis=0))
    print("Maximum position:", np.max(positions, axis=0))

    print("Workspace clearance:", workspace_clearance)

    print(
        "Workspace satisfied:",
        workspace_clearance >= -1e-6
    )

else:
    
    print("\nNo workspace constraints applied.")

plt.show()
