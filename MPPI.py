import time
import numpy as np


class MPPI:

    def __init__(
        self,
        problem,
        cost_function=None,
        K=500,
        num_iterations=100,
        temperature=10,
        noise_sigma=0.001,
        alpha=0.2
    ):
        self.problem = problem
        self.cost_function = cost_function

        self.K = K
        self.num_iterations = num_iterations
        self.temperature = temperature
        self.noise_sigma = noise_sigma
        self.alpha = alpha



    def solve(self):
        problem = self.problem
        U = np.random.normal(0,0.01,(problem.N,2))
        u_max = 0.5
        start_time = time.perf_counter()
        for iteration in range(self.num_iterations):
            perturbations = np.random.normal(0,self.noise_sigma,size=(self.K,problem.N,2))
            U_samples = U[None, :, :] + perturbations

            U_samples = np.clip(U_samples,-u_max,u_max)
            costs = np.zeros(self.K)
            for k in range(self.K):

                X = problem.rollout(
                    U_samples[k]
                )

                costs[k] = self.cost_function(
                    problem,
                    X,
                    U_samples[k]
                )

            beta = np.min(costs)
            weights = np.exp(-(costs - beta)/self.temperature)
            weights /= np.sum(weights)
            weighted_noise = np.sum(weights[:, None, None]*perturbations,axis=0)
            U += self.alpha * weighted_noise
            U = np.clip(U, -u_max, u_max)
            X_nominal = problem.rollout(U)
            nominal_cost = self.cost_function(problem,X_nominal,U)                
            print(
                f"Iter {iteration}: "
                f"Nominal Cost = {nominal_cost}"
            )
            print(
                np.max(np.abs(U))
            )
        runtime = (
            time.perf_counter()
            - start_time
        )


        X_final = problem.rollout(U)
        final_error = np.linalg.norm(X_final[-1] - problem.goal)

        print("Final error:", final_error)
        return X_final, U, runtime

