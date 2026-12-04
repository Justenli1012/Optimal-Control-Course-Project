from MPPI import MPPI
from Problem import Problem, Obstacle
import numpy as np
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt




def cost_func(problem,X,U):
    fuel_cost = np.sum(np.linalg.norm(U, axis=1))
    position_error = np.linalg.norm(X[-1,:2]-problem.goal[:2])
    velocity_error = np.linalg.norm(X[-1,2:]-problem.goal[2:])
    running_cost = np.sum(np.linalg.norm(X[:,:2]-problem.goal[:2],axis=1))

    return (fuel_cost+1000 * position_error+100 * velocity_error+0.1 * running_cost)

# Elliptical keep-out zone

safety_margin = 10.0 #meters
obstacle1 = Obstacle(
    center=np.array([145.0, 40.0]),
    axes=np.array([35.0, 50.0]) + safety_margin
)

obstacle2 = Obstacle(
    center=np.array([-75.0, 40.0]),
    axes=np.array([35.0, 50.0]) + safety_margin
)

obstacles = [obstacle1, obstacle2]

# Initial and goal states: [x, y, vx, vy]
x0 = np.array([-100.0, -40.0, 0.0, 0.0])
goal = np.array([100.0, 40.0, 0.0, 0.0])

problem = Problem(
    x0=x0,                         # Initial state [x, y, vx, vy] (m, m, m/s, m/s)
    goal=goal,                     # Goal state [x, y, vx, vy] (m, m, m/s, m/s)
    N=40,                          # Number of timesteps (unitless)
    dt=15,                       # Time per timestep (s)
    orbital_radius=6_771_000.0,    # Reference orbital radius from Earth's center (m)
    u_max=0.2,                     # Maximum delta-v per impulse (m/s)
    v_max=1.0,                     # Maximum spacecraft speed (m/s)
    max_range=250.0,               # Maximum distance from goal position (m)
    obstacles=obstacles,          # List of keep-out zones (center and axes in m)
    epsilon_p=3.0,                 # Terminal position tolerance (m)
    epsilon_v=0.4                  # Terminal velocity tolerance (m/s)
)



mppi = MPPI(
    problem,
    cost_func,
    K=2000,
    num_iterations=30,
    temperature=5.0,
    noise_sigma=0.05
    )


mppi_results = mppi.solve()


metrics = problem.metrics(mppi_results.U)

print("\MPPI Results")
print("Status:", mppi_results.status)
print("Iterations:", mppi_results.iterations)
print("Runtime:", mppi_results.runtime_s, "seconds")

print("Total delta-v:", metrics["fuel_cost"], "m/s")
print("Position error:", metrics["position_error"], "m")
print("Velocity error:", metrics["velocity_error"], "m/s")
print("Obstacle violation:", metrics["obstacle_violation"])



# 4. Visualize spacecraft trajectory
# ---------------------------------------------

fig, ax = plt.subplots(figsize=(8, 6))

for obstacle in obstacles:
    # Plot original elliptical obstacle (35m x 50m)
    original_obstacle = Ellipse(
        xy=obstacle.center,
        width=2 * 35.0,
        height=2 * 50.0,
        color="red",
        alpha=0.4,
        label="Original obstacle"
    )

    ax.add_patch(original_obstacle)

    # Plot expanded keep-out zone with safety margin
    safety_zone = Ellipse(
        xy=obstacle.center,
        width=2 * obstacle.axes[0],
        height=2 * obstacle.axes[1],
        edgecolor="red",
        facecolor="none",
        linestyle="--",
        linewidth=2,
        label="Safety margin (10m)"
    )

    ax.add_patch(safety_zone)

# Plot spacecraft trajectory
ax.plot(
    mppi_results.X[:, 0],
    mppi_results.X[:, 1],
    "b-o",
    markersize=3,
    label="MPPI trajectory"
)

# Plot start and goal
ax.scatter(x0[0], x0[1], color="green", s=80, label="Start")
ax.scatter(goal[0], goal[1], color="red", s=80, label="Goal")

ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_title("2D Spacecraft Trajectory - MPPI")

ax.axis("equal")
ax.grid(True)
ax.legend()

plt.show()
