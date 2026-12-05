
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from Problem import Problem, Obstacle
from SCP import solve

# 1. Define the spacecraft environment
# ---------------------------------------------

# Elliptical keep-out zone

safety_margin = 10.0 #meters

#3 objects, traj goes around all 3
# obstacle = [
#                 Obstacle(
#                     center=np.array([0.0, 0.0]),
#                     axes=np.array([35.0, 50.0]) + safety_margin
#                 ),
#                 Obstacle(
#                     center=np.array([-60.0, -20.0]),
#                     axes=np.array([15.0, 20.0]) + safety_margin
#                 ),
#                 Obstacle(
#                     center=np.array([60.0, 25.0]),
#                     axes=np.array([20.0, 15.0]) + safety_margin
#                 )
#             ]

# 5 objects, with trajectory going between all 5
obstacle = [
    # Obstacle 1: Upper-left
    Obstacle(
        center=np.array([-60.0, 15.0]),
        axes=np.array([12.0, 14.0]) + safety_margin
    ),

    # Obstacle 2: Lower-left
    Obstacle(
        center=np.array([-55.0, -55.0]),
        axes=np.array([15.0, 12.0]) + safety_margin
    ),

    # Obstacle 3: Upper-center
    Obstacle(
        center=np.array([0.0, 38.0]),
        axes=np.array([15.0, 12.0]) + safety_margin
    ),

    # Obstacle 4: Lower-center
    Obstacle(
        center=np.array([5.0, -40.0]),
        axes=np.array([14.0, 13.0]) + safety_margin
    ),

    # Obstacle 5: Lower-right
    Obstacle(
        center=np.array([60.0, -18.0]),
        axes=np.array([13.0, 12.0]) + safety_margin
    )
]

# Initial and goal states: [x, y, vx, vy]
x0 = np.array([-100.0, -40.0, 0.0, 0.0])
goal = np.array([100.0, 40.0, 0.0, 0.0])

# Define the optimization problem
problem = Problem(
    x0=x0,                         # Initial state [x, y, vx, vy] (m, m, m/s, m/s)
    goal=goal,                     # Goal state [x, y, vx, vy] (m, m, m/s, m/s)
    N=40,                          # Number of timesteps (unitless)
    dt=15,                       # Time per timestep (s)
    orbital_radius=6_771_000.0,    # Reference orbital radius from Earth's center (m)
    u_max=0.2,                     # Maximum delta-v per impulse (m/s)
    v_max=1.0,                     # Maximum spacecraft speed (m/s)
    max_range=250.0,               # Maximum distance from goal position (m)
    obstacles=obstacle,          # List of keep-out zones (center and axes in m)
    epsilon_p=3.0,                 # Terminal position tolerance (m)
    epsilon_v=0.1                  # Terminal velocity tolerance (m/s)
)

# 2. Run SCP solver
# ---------------------------------------------

result = solve(
    problem,
    max_iterations=50,
    trust_radius=50.0,
    penalty=10000.0,
    verbose=True
)


# 3. Print results
# ---------------------------------------------

metrics = problem.metrics(result.U)

print("\nSCP Results")
print("Status:", result.status)
print("Iterations:", result.iterations)
print("Runtime:", result.runtime_s, "seconds")

print("Total delta-v:", metrics["fuel_cost"], "m/s")
print("Position error:", metrics["position_error"], "m")
print("Velocity error:", metrics["velocity_error"], "m/s")
print("Obstacle violation:", metrics["obstacle_violation"])



# 4. Visualize spacecraft trajectory
# ---------------------------------------------

fig, ax = plt.subplots(figsize=(8, 6))

# Plot all original obstacles and expanded safety zones
for i, obs in enumerate(obstacle):

    # Original obstacle dimensions before adding safety margin
    original_axes = obs.axes - safety_margin

    # Plot original elliptical obstacle
    original_obstacle = Ellipse(
        xy=obs.center,
        width=2 * original_axes[0],
        height=2 * original_axes[1],
        color="red",
        alpha=0.4,
        label="Original obstacle" if i == 0 else None
    )
    ax.add_patch(original_obstacle)
    # Plot expanded keep-out zone with safety margin
    safety_zone = Ellipse(
        xy=obs.center,
        width=2 * obs.axes[0],
        height=2 * obs.axes[1],
        edgecolor="red",
        facecolor="none",
        linestyle="--",
        linewidth=2,
        label="Safety margin (10m)" if i == 0 else None
    )
    ax.add_patch(safety_zone)


# Plot spacecraft trajectory
ax.plot(
    result.X[:, 0],
    result.X[:, 1],
    "b-o",
    markersize=3,
    label="SCP trajectory"
)

# Plot start and goal
ax.scatter(x0[0], x0[1], color="green", s=80, label="Start")
ax.scatter(goal[0], goal[1], color="red", s=80, label="Goal")

ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_title("2D Spacecraft Trajectory - SCP")

ax.axis("equal")
ax.grid(True)
ax.legend()

plt.show()
