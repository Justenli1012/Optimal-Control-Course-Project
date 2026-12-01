
import numpy as np
import matplotlib.pyplot as plt

from Problem import Problem
from SQP import SQPSolver


x0 = np.array([0.0, 0.0, 0.0, 0.0])
goal = np.array([100.0, 100.0, 0.0, 0.0])

N = 20
dt = 30.0
orbital_radius = 6871e3

problem = Problem(
    x0=x0,
    goal=goal,
    N=N,
    dt=dt,
    orbital_radius=orbital_radius
)

solver = SQPSolver(
    max_iter=500,
    tol=1e-5,
    verbose=True
)

result = solver.solve(problem)

X = result["X"]
U = result["U"]

print("\nSQP Results")
print("Success:", result["success"])
print("Feasible:", result["feasible"])
print("Message:", result["message"])
print("Iterations:", result["iterations"])
print("Runtime:", result["runtime"])
print("Total Delta-V:", result["cost"])
print("Final State:", X[-1])
print("Goal State:", goal)
print("Terminal Error:", result["terminal_error"])

# Check consistency with shared problem rollout
print(
    "Rollout consistency:",
    np.allclose(X, problem.rollout(U))
)

# Trajectory
plt.figure()
plt.plot(X[:, 0], X[:, 1], "o-", label="SQP")
plt.scatter(x0[0], x0[1], label="Start")
plt.scatter(goal[0], goal[1], label="Goal")

plt.xlabel("Radial Position (m)")
plt.ylabel("Along-Track Position (m)")
plt.title("SQP Spacecraft Trajectory")
plt.legend()
plt.axis("equal")
plt.grid()

# Control impulses
plt.figure()
plt.stem(
    np.arange(N) * dt,
    np.linalg.norm(U, axis=1)
)

plt.xlabel("Time (s)")
plt.ylabel("Delta-V (m/s)")
plt.title("SQP Control Impulses")
plt.grid()

history = result["history"]

print("\nFinal convergence metrics:")
print("Step norm:", history["step_norm"][-1])
print("Stationarity:", history["stationarity"][-1])
print("Constraint violation:", history["violation"][-1])
print("Final step size:", history["alpha"][-1])

plt.figure(figsize=(10, 6))

plt.semilogy(
    np.maximum(history["step_norm"], 1e-16),
    label="Step norm"
)

plt.semilogy(
    np.maximum(history["stationarity"], 1e-16),
    label="Stationarity"
)

plt.semilogy(
    np.maximum(history["violation"], 1e-16),
    label="Constraint violation"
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

plt.show()
