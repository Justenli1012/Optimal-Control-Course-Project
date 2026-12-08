import time
import numpy as np
from Problem import Result
from numba import njit

class MPPI:

    def __init__(
        self,
        problem,
        cost_function=None,
        K = 1000,
        num_iterations = 200,
        temperature = 100,
        noise_sigma = 0.02,
        alpha=0.2
    ):
        self.problem = problem
        self.cost_function = cost_function

        self.K = K
        self.num_iterations = num_iterations
        self.temperature = temperature
        self.noise_sigma = noise_sigma
        self.alpha = alpha


    def rollout_batch(self, x0, U_samples, Ad, G):

        K, N, nu = U_samples.shape
        nx = x0.shape[0]

        X = np.zeros((K, N+1, nx))

        X[:,0,:] = x0

        for k in range(N):
            X[:,k+1,:] = (
                X[:,k,:] @ Ad.T
                + U_samples[:,k,:] @ G.T
            )

        return X

    def MPPI_Cost(self,X,U,fuel_weight = 200, obstacle_weight=10000.0,terminal_weight=300.0):

        problem = self.problem
        fuel_cost = problem.cost(U)
        running_cost = 0.0

        for k in range(problem.N):
            running_cost += 0.01 * np.linalg.norm(X[k,:2] - problem.goal[:2])**2
        total_violation, max_violation = (problem.obstacle_violation(X))
        obstacle_cost = (total_violation+ 10.0 * max_violation)
        position_error = np.linalg.norm(X[-1,:2] - problem.goal[:2])
        velocity_error = np.linalg.norm(X[-1,2:] - problem.goal[2:])
        # position_violation = max(0.0,position_error - problem.epsilon_p)
        # velocity_violation = max(0.0,velocity_error - problem.epsilon_v)
        terminal_cost = ((position_error / problem.epsilon_p) ** 2+ (velocity_error / problem.epsilon_v) ** 2)

        return (fuel_weight*fuel_cost + running_cost + obstacle_weight*obstacle_cost + terminal_weight*terminal_cost)


    # Limit the magnitude of each 2D control impulse
    def clip_impulses(self, U, u_max):
        magnitudes = np.linalg.norm(U, axis=-1, keepdims=True)
        scale = np.minimum(1.0, u_max / np.maximum(magnitudes, 1e-12))
        return U * scale

    def inital_trajectory(self, problem, u_max):
        pos_error = problem.goal[:2] - problem.x0[:2]

        if np.linalg.norm(pos_error) > 1e-8:
            direction = pos_error / np.linalg.norm(pos_error)
        else:
            direction = np.zeros(2)

        U = np.zeros((problem.N,2))

        for k in range(problem.N):

            if k < problem.N//2:
                U[k] = 0.1 * u_max * direction
            else:
                U[k] = -0.1 * u_max * direction
        return U
        

    def solve(self):
        problem = self.problem
        u_max = problem.u_max

        U = self.inital_trajectory(problem, u_max)
        
        start_time = time.perf_counter()


        for iteration in range(self.num_iterations):
            perturbations = np.random.normal(0,self.noise_sigma,size=(self.K,problem.N,2))
            U_samples = U[None, :, :] + perturbations

            # Enforce impulse limits for all sampled trajectories
            U_samples = self.clip_impulses(U_samples, u_max)
            X_samples = self.rollout_batch(
                problem.x0,
                U_samples,
                problem.Ad,
                problem.G
            )
            costs = np.zeros(self.K)

            # for k in range(self.K):
            #     X = problem.rollout(U_samples[k])
            #     costs[k] = self.MPPI_Cost(X,U_samples[k])
            for k in range(self.K):
                costs[k] = self.MPPI_Cost(
                    X_samples[k],
                    U_samples[k]
                )
            beta = np.min(costs)

            # Calculate normalized weights for sampled trajectories
            weights = np.exp(-(costs - beta) / max(self.temperature, 1e-6))
            weights /= np.sum(weights)

            # Calculate actual perturbations after impulse clipping
            actual_perturbations = U_samples - U[None, :, :]

            # Compute weighted average of feasible perturbations
            weighted_noise = np.sum(
                weights[:, None, None] * actual_perturbations,
                axis=0
            )
            # Update controls and enforce maximum impulse magnitude
            U += self.alpha * weighted_noise
            U = self.clip_impulses(U, u_max)
            X_nominal = problem.rollout(U)
            nominal_cost = self.MPPI_Cost(X_nominal, U)

            
            metrics = problem.metrics(U)          
            # print(
            #     f"Iter {iteration:3d} | "
            #     f"Cost={nominal_cost:.2f} | "
            #     f"PosErr={metrics['position_error']:.2f} | "
            #     f"VelErr={metrics['velocity_error']:.4f} | "
            #     f"Fuel={metrics['fuel_cost']:.4f}"
            # )
        
            # Stop once the trajectory satisfies the constraints
            feasible = (
                metrics["position_error"] <= problem.epsilon_p
                and metrics["velocity_error"] <= problem.epsilon_v
                and metrics["obstacle_violation"] <= 1e-6
                and metrics["max_impulse"] <= problem.u_max + 1e-6
                and metrics["max_speed"] <= problem.v_max + 1e-6
                and metrics["max_range"] <= problem.max_range + 1e-6
            )
            if feasible:
                # print(f"Feasible at iter {iteration}, "f"fuel={metrics['fuel_cost']:.3f}")
                break

        runtime = (
            time.perf_counter()
            - start_time
        )

        # # Return the best feasible solution rather than the last iteration
        # if best_U is not None:
        #     U = best_U

        X_final = problem.rollout(U)

        metrics = problem.metrics(U)     
        # u_mag = np.linalg.norm(U, axis=1)
        # print(np.round(u_mag,4))     
        if (
            metrics["position_error"]
            <= problem.epsilon_p
            and
            metrics["velocity_error"]
            <= problem.epsilon_v
            and
            metrics["obstacle_violation"]
            <= 1e-6
        ):
            status = "converged"
        else:
            status = "completed"

        final_error = np.linalg.norm(X_final[-1] - problem.goal)

        # print("Final error:", final_error)
        return Result(
            name="MPPI",
            X=X_final,
            U=U,
            runtime_s=runtime,
            iterations=iteration,
            status=status
        )