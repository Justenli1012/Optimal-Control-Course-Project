import time
import numpy as np
from Problem import Result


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


    def MPPI_Cost(self,X,U,obstacle_weight=10000.0,terminal_weight=100.0):

        problem = self.problem
        fuel_cost = problem.cost(U)
        total_violation, max_violation = (problem.obstacle_violation(X))
        obstacle_cost = (total_violation+ 10.0 * max_violation)
        position_error = np.linalg.norm(X[-1,:2] - problem.goal[:2])
        velocity_error = np.linalg.norm(X[-1,2:] - problem.goal[2:])
        terminal_cost = (position_error**2+ 200.0 * velocity_error**2)

        return (fuel_cost+ obstacle_weight * obstacle_cost+ terminal_weight * terminal_cost)


    def solve(self):
        problem = self.problem

        U = np.random.normal(0,0.01,(problem.N,2))
        
        u_max = problem.u_max
        U = np.clip(U, -u_max, u_max)
        start_time = time.perf_counter()
        for iteration in range(self.num_iterations):
            perturbations = np.random.normal(0,self.noise_sigma,size=(self.K,problem.N,2))
            U_samples = U[None, :, :] + perturbations

            U_samples = np.clip(U_samples,-u_max,u_max)
            costs = np.zeros(self.K)
            for k in range(self.K):
                X = problem.rollout(U_samples[k])
                costs[k] = self.MPPI_Cost(X,U_samples[k],obstacle_weight=10000.0,terminal_weight=100.0)
            beta = np.min(costs)
            weights = np.exp(-(costs - beta)/ max(self.temperature, 1e-6))
            weights /= np.sum(weights)
            weighted_noise = np.sum(weights[:, None, None]*perturbations,axis=0)
            U += self.alpha * weighted_noise
            U = np.clip(U, -u_max, u_max)
            X_nominal = problem.rollout(U)
            nominal_cost = self.MPPI_Cost(X_nominal,U)    


            
            metrics = problem.metrics(U)          
            print(
                f"Iter {iteration:3d} | "
                f"Cost={nominal_cost:.2f} | "
                f"PosErr={metrics['position_error']:.2f} | "
                f"VelErr={metrics['velocity_error']:.4f} | "
                f"Fuel={metrics['fuel_cost']:.4f}"
            )
            if (
                metrics["position_error"] <= problem.epsilon_p
                and
                metrics["velocity_error"] <= problem.epsilon_v
                and
                metrics["obstacle_violation"] <= 1e-6
            ):
                print(
                    f"Converged at iteration {iteration}"
                )
                break
        runtime = (
            time.perf_counter()
            - start_time
        )


        X_final = problem.rollout(U)
        metrics = problem.metrics(U)          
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

        print("Final error:", final_error)
        return Result(
            name="MPPI",
            X=X_final,
            U=U,
            runtime_s=runtime,
            iterations=iteration,
            status=status
        )