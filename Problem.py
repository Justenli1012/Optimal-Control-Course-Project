
import numpy as np
from scipy.linalg import expm
from dataclasses import dataclass


@dataclass
class Obstacle:
    center: np.ndarray
    axes: np.ndarray

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=float)
        self.axes = np.asarray(self.axes, dtype=float)

        if self.center.shape != (2,) or self.axes.shape != (2,):
            raise ValueError("Obstacle center and axes must be 2D.")

        if np.any(self.axes <= 0):
            raise ValueError("Obstacle axes must be positive.")


@dataclass
class Result:
    name: str
    X: np.ndarray
    U: np.ndarray
    runtime_s: float
    iterations: int
    status: str


class Problem:

    def __init__(
        self,
        x0,
        goal,
        N,
        dt,
        orbital_radius,
        u_max,
        v_max,
        max_range,
        obstacles,
        epsilon_p=3.0,
        epsilon_v=0.1,
        mu=3.986004418e14
    ):

        self.x0 = np.asarray(x0, dtype=float)
        self.goal = np.asarray(goal, dtype=float)

        self.N = N
        self.dt = dt

        # Reference orbit parameters (SI units)
        self.mu = mu
        self.orbital_radius = orbital_radius

        # Constraints
        self.u_max = u_max
        self.v_max = v_max
        self.max_range = max_range

        self.epsilon_p = epsilon_p
        self.epsilon_v = epsilon_v

        self.obstacles = obstacles

        if self.x0.shape != (4,) or self.goal.shape != (4,):
            raise ValueError("Initial and goal states must have 4 elements.")

        if N < 1 or dt <= 0 or orbital_radius <= 0:
            raise ValueError("N, dt, and orbital radius must be positive.")

        # Orbital mean motion
        self.n = np.sqrt(mu / orbital_radius**3)

        # Continuous CWH dynamics
        n = self.n

        self.Ac = np.array([
            [0,      0,   1,    0],
            [0,      0,   0,    1],
            [3*n**2, 0,   0,  2*n],
            [0,      0, -2*n,   0]
        ])

        # Discrete CWH dynamics
        self.Ad = expm(self.Ac * self.dt)

        # Impulsive control matrix
        self.G = np.array([
            [0, 0],
            [0, 0],
            [1, 0],
            [0, 1]
        ])


    def rollout(self, U):
        """Simulate the spacecraft trajectory.
        Given a sequence of control impulses, it calculates the spacecraft's position and velocity at every timestep."""

        X = np.zeros((self.N + 1, 4))
        X[0] = self.x0

        for k in range(self.N):

            # Apply delta-v impulse and propogate motion forward
            X[k+1] = self.Ad @ ( X[k] + self.G @ U[k])

        return X

    def cost(self, U):
        """Calculate total delta-v expenditure."""

        total_delta_v = 0.0

        for k in range(self.N):
            total_delta_v += np.linalg.norm(U[k])

        return total_delta_v

    def obstacle_violation(self, X):
        """Calculate violations of the elliptical keep-out zones."""

        total_violation = 0.0
        max_violation = 0.0

        for obstacle in self.obstacles:

            for k in range(self.N + 1):

                position = X[k, :2]

                # d = Sqrt( (px - cx) / a^2 ) + (py - cy) / b^2 ) )
                # Normalize position using the ellipse axes
                relative_position = position - obstacle.center
                normalized_position = relative_position / obstacle.axes
                distance = np.linalg.norm(normalized_position)

                # A normalized distance below 1 is inside the ellipse
                violation = max(0.0, 1.0 - distance)

                total_violation += violation
                max_violation = max(max_violation, violation)

        #total violation along entire trajectory
        #max_violation to see if there are any points in trajectory that is inside boundary
        return total_violation, max_violation


    def metrics(self, U):
        """Evaluate the trajectory using the original problem."""

        X = self.rollout(U)

        total_violation, max_violation = self.obstacle_violation(X)

        position_error = np.linalg.norm(
            X[-1, :2] - self.goal[:2]
        )

        velocity_error = np.linalg.norm(
            X[-1, 2:4] - self.goal[2:4]
        )

        # Check spacecraft speed before and after each burn
        speeds = np.linalg.norm(X[:, 2:4], axis=1)
        speeds_after_burn = np.linalg.norm(
            X[:-1, 2:4] + U,
            axis=1
        )

        max_speed = max(
            np.max(speeds),
            np.max(speeds_after_burn)
        )

        # Maximum distance from the goal position
        distances = np.linalg.norm(
            X[:, :2] - self.goal[:2],
            axis=1
        )

        return {
            "fuel_cost": self.cost(U),
            "position_error": position_error,
            "velocity_error": velocity_error,
            "obstacle_violation": max_violation,
            "total_obstacle_violation": total_violation,
            "max_impulse": np.max(np.linalg.norm(U, axis=1)),
            "max_speed": max_speed,
            "max_range": np.max(distances)
        }
