import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
from scipy.linalg import expm
from Problem import Problem, Obstacle
from SQP import SQPSolver

# Problem parameters
x0 = np.array([10., 10., 0., 0.])
goal = np.array([290., 290., 0., 0.])
N = 30
dt = 40.0
orbital_radius = 6871e3
eps = 1e-3

# Example limits: replace with the group's agreed benchmark values.
u_max = 0.5
v_max = 2.0
max_range = 500.0
epsilon_p = 3.0
epsilon_v = 0.1
safety_margin = 5.0

obstacles = [
    Obstacle(
        center=[40.0, 230.0],
        axes=[35.0, 35.0]
    ),
    Obstacle(
        center=[-50.0, 110.0],
        axes=[40.0, 40.0]
    )
]

common = dict(x0=x0, goal=goal, N=N, dt=dt,
              orbital_radius=orbital_radius, u_max=u_max,
              v_max=v_max, max_range=max_range,
              epsilon_p=epsilon_p, epsilon_v=epsilon_v)
problem_free = Problem(**common, obstacles=[])
problem_obs = Problem(**common, obstacles=obstacles)
solver = SQPSolver(max_iter=500, tol=1e-4, max_line_search=40, verbose=True, 
                   qp_solver="clarabel")

print("\nSolving unobstructed problem...")
result_free = solver.solve(problem_free, eps=eps)
X_free, U_free = result_free['X'], result_free['U']

print("\n--- Baseline Convergence Diagnostics ---")
print("Success:", result_free["success"])
print("Feasible:", result_free["feasible"])
print("Iterations:", result_free["iterations"])
print("Message:", result_free["message"])

for key, values in result_free["history"].items():
    if len(values) > 0:
        print(f"{key}: {values[-1]}")

if not result_free["feasible"]:
    raise RuntimeError(
        "Baseline solver infeasible: "
        + result_free["message"]
    )

elif not result_free["success"]:
    print(
        "WARNING: Baseline is feasible "
        "but has not formally converged."
    )

print("\nSolving obstacle avoidance problem...")
result = solver.solve(problem_obs, U_init=U_free.copy(), eps=eps)
X, U = result['X'], result['U']
obs_label = 'With Obstacles' if result['success'] else 'With Obstacles (failed)'


def print_results(name, res, problem):
    print(f'\n--- {name} ---')
    for key in ['success', 'feasible', 'message', 'iterations', 'runtime']:
        print(f'{key}: {res[key]}')
    print('Final state:', res['X'][-1])
    print('Goal state:', problem.goal)
    print('Rollout consistency:', np.allclose(res['X'], problem.rollout(res['U'])))
    m = problem.metrics(res['U'])
    for key, value in m.items():
        print(f'{key}: {value:.8g}')
    checks = {
        'position': m['position_error'] <= problem.epsilon_p + 1e-5,
        'velocity': m['velocity_error'] <= problem.epsilon_v + 1e-5,
        'obstacles': m['obstacle_violation'] <= 1e-5,
        'impulse': m['max_impulse'] <= problem.u_max + 1e-5,
        'speed': m['max_speed'] <= problem.v_max + 1e-5,
        'range': m['max_range'] <= problem.max_range + 1e-5,
    }
    print('Shared metric checks:', checks)
    return all(checks.values())

free_ok = print_results('Unobstructed SQP', result_free, problem_free)
obs_ok = print_results('Obstacle Avoidance SQP', result, problem_obs)
print('Obstacle solve runtime:', result['runtime'])
print('Total reported solver runtime including warm start:', result_free['runtime'] + result['runtime'])
if result_free['success'] and result['success'] and free_ok and obs_ok:
    delta_v_free = problem_free.cost(U_free)
    delta_v_obs = problem_obs.cost(U)
    print('\nAdditional delta-v:', delta_v_obs - delta_v_free)
    if delta_v_free > 0:
        print('Percent increase:', 100*(delta_v_obs-delta_v_free)/delta_v_free)
else:
    print('\nDelta-v comparison: N/A (failed convergence or feasibility check)')

# Normalized clearance: zero on ellipse, negative inside, positive outside.
def clearance(X, obstacle):
    return np.min(np.linalg.norm((X[:, :2]-obstacle.center)/obstacle.axes, axis=1))-1

print('\n--- Node clearance (dimensionless) ---')
for i, obstacle in enumerate(obstacles, 1):
    print(f'Obstacle {i}: baseline={clearance(X_free, obstacle):.6g}, SQP={clearance(X, obstacle):.6g}')

# Independent inter-node verification (not enforced by node-only SQP).
verification_samples = 50
A_samples = np.stack([expm(problem_obs.Ac*tau) for tau in
                      np.linspace(0, dt, verification_samples, endpoint=False)])
def dense_rollout(X, U, problem):
    X_burn = X[:-1] + U @ problem.G.T
    samples = np.einsum('sij,kj->ksi', A_samples, X_burn)
    return np.vstack([samples.reshape(-1, 4), X[-1]])

X_dense = dense_rollout(X, U, problem_obs)
X_free_dense = dense_rollout(X_free, U_free, problem_free)
print('\n--- Dense verification (diagnostic only) ---')
min_clearance = min(clearance(X_dense, o) for o in obstacles) if obstacles else np.inf
print('Minimum normalized obstacle clearance:', min_clearance)
print('Dense obstacle check:', min_clearance >= -1e-5)
print('Maximum dense speed:', np.max(np.linalg.norm(X_dense[:, 2:], axis=1)))
print('Maximum dense range:', np.max(np.linalg.norm(X_dense[:, :2]-goal[:2], axis=1)))

history = result['history']
print('\n--- Final convergence metrics ---')
for key in ['step_norm', 'stationarity', 'violation', 'alpha']:
    if history[key]:
        print(f'{key}: {history[key][-1]:.8g}')

# Plot 1: trajectory with actual keep-out ellipses.
fig, ax = plt.subplots(figsize=(9, 8))
if np.isfinite(max_range):
    ax.add_patch(Circle(goal[:2], max_range, fill=False, linestyle=':',
                        edgecolor='black', label='Range limit'))
for i, obstacle in enumerate(obstacles):
    ax.add_patch(Ellipse(obstacle.center, 2*obstacle.axes[0], 2*obstacle.axes[1],
                         color='red', alpha=0.25, label='Keep-out zone' if i == 0 else None))
ax.plot(X_free_dense[:, 0], X_free_dense[:, 1], '--', color='gray', label='Without Obstacles')
ax.plot(X_dense[:, 0], X_dense[:, 1], 'b-', label=obs_label)
ax.plot(X[:, 0], X[:, 1], 'bo', markersize=3)
ax.scatter(*x0[:2], color='green', label='Start', zorder=5)
ax.scatter(*goal[:2], color='red', label='Goal', zorder=5)
ax.add_patch(Circle(goal[:2], epsilon_p, fill=False, edgecolor='green', label='Terminal tolerance'))
ax.set(xlabel='Radial Position (m)', ylabel='Along-Track Position (m)', title='SQP Spacecraft Obstacle Avoidance')
# Keep view focused on trajectories and obstacles, not the full range circle.
if obstacles:
    lower = np.min([o.center-o.axes for o in obstacles], axis=0)
    upper = np.max([o.center+o.axes for o in obstacles], axis=0)
    points = np.vstack([X_dense[:, :2], X_free_dense[:, :2], lower, upper, x0[:2], goal[:2]])
else:
    points = np.vstack([X_dense[:, :2], X_free_dense[:, :2], x0[:2], goal[:2]])
ax.set_xlim(points[:, 0].min()-15, points[:, 0].max()+15)
ax.set_ylim(points[:, 1].min()-15, points[:, 1].max()+15)
ax.set_aspect('equal'); ax.legend(); ax.grid(); fig.tight_layout()

# Plot 2: impulse magnitudes.
t = np.arange(N)*dt
plt.figure(figsize=(10, 5))
plt.stem(t, np.linalg.norm(U_free, axis=1), linefmt='gray', markerfmt='o', basefmt=' ', label='Without Obstacles')
plt.stem(t, np.linalg.norm(U, axis=1), linefmt='b-', markerfmt='bo', basefmt=' ', label=obs_label)
if np.isfinite(u_max):
    plt.axhline(u_max, linestyle='--', label='Impulse limit')
plt.xlabel('Time (s)'); plt.ylabel('Delta-v (m/s)'); plt.title('SQP Control Impulses')
plt.legend(); plt.grid(); plt.tight_layout()

# Plot 3: convergence.
plt.figure(figsize=(10, 6))
for key, label in [('step_norm', 'Step norm'), ('stationarity', 'Stationarity'), ('violation', 'Constraint violation')]:
    plt.semilogy(np.arange(1, len(history[key])+1), np.maximum(history[key], 1e-16), label=label)
plt.axhline(solver.tol, linestyle='--', color='red', label='Tolerance')
plt.xlabel('SQP iteration'); plt.ylabel('Residual'); plt.title('SQP Convergence History')
plt.legend(); plt.grid(); plt.tight_layout()

# Plot 4: smoothed objective history.
plt.figure(figsize=(10, 5))
plt.plot(result_free['history']['cost'], label='Without Obstacles')
plt.plot(history['cost'], label=obs_label)
plt.xlabel('SQP iteration'); plt.ylabel('Smoothed objective'); plt.title('SQP Objective Convergence')
plt.legend(); plt.grid(); plt.tight_layout()
plt.show()