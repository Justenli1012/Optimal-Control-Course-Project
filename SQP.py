#   NONLINEAR OPTIMIZATION PROBLEM
#   min_z J(z)
#   s.t. g(z) <= 0
#        h(z) = 0
#        zmin <= z <= zmax

#   QUADRATIC SUBPROBLEM
#   min_d 1/2 * d.T * B_k * d + grad(J(z_k)).T * d
#   s.t grad(g(z_k)) * d <= -g(z_k)
#       grad(h(z_k)) * d = -h(z_k)
#       zmin - z_k <= d <= zmax - z_k

import numpy as np
import jax
import jax.numpy as jnp
import scipy.sparse as sp
import osqp
import clarabel

from scipy.linalg import expm
from time import perf_counter

jax.config.update("jax_enable_x64", True)

class SQPSolver:

    def __init__(
            self,
            max_iter = 500,
            tol = 1e-5,
            rho = 10.0,
            beta = 0.5,
            c1 = 1e-4,
            max_line_search = 25,
            verbose = False,
            qp_solver="clarabel"
    ):
        self.max_iter = max_iter
        self.tol = tol
        self.rho = rho
        self.beta = beta
        self.c1 = c1
        self.max_line_search = max_line_search
        self.verbose = verbose
        self.qp_solver = qp_solver

    def solve_qp(self, H, grad, g, G, h, E, z, lb, ub):

        n = len(z)

        A = np.vstack([G, E, np.eye(n)])

        lower = np.concatenate([np.full(len(g), -np.inf), -h, lb - z])

        upper = np.concatenate([-g, -h, ub - z])

        qp = osqp.OSQP()

        qp.setup(
            P = sp.csc_matrix(np.triu(H)),
            q = grad,
            A = sp.csc_matrix(A),
            l = lower,
            u = upper,
            verbose = False,
            eps_abs = 1e-7,
            eps_rel = 1e-7,
            max_iter = 100000,
            polishing = True,
            adaptive_rho = True
        )

        result = qp.solve()

        if self.verbose and (result.info.status_val != 1 or result.info.iter > 10000):
            print(
                f"QP Status: {result.info.status} | "
                f"Iterations: {result.info.iter} | "
                f"Primal: {result.info.prim_res:.3e} | "
                f"Dual: {result.info.dual_res:.3e}"
            )

        status = result.info.status_val

        if status == 2:
            if (result.info.prim_res <= 1e-6 and result.info.dual_res <= 1e-6):
                return result.x, result.y, result.info.status
            if status != 1:
               print("\nQP Failure Diagnostics")
               print("Status:", result.info.status)
               print("Iterations:", result.info.iter)
               print("Primal residual:", result.info.prim_res)
               print("Dual residual:", result.info.dual_res)
               
               return None, None, result.info.status 

        if result.info.status_val != 1:
            return None, None, result.info.status

        return result.x, result.y, result.info.status

    def solve_qp_clarabel(self, H, grad, g, G, h, E, z, lb, ub):

        n = len(z)
        m = len(g)
        p = len(h)

        P = sp.csc_matrix(np.triu(H))
        q = np.asarray(grad, dtype=float)

        A_blocks = []
        b_blocks = []
        cones = []

        if p > 0:

            A_blocks.append(E)
            b_blocks.append(-h)
            cones.append(clarabel.ZeroConeT(p))

        if m > 0:
            A_blocks.append(G)
            b_blocks.append(-g)
            cones.append(clarabel.NonnegativeConeT(m))

        upper_idx = np.where(np.isfinite(ub))[0]
        lower_idx = np.where(np.isfinite(lb))[0]

        I = np.eye(n)

        if len(upper_idx) > 0:

            A_blocks.append(I[upper_idx])

            b_blocks.append(
                ub[upper_idx] - z[upper_idx]
            )

            cones.append(
                clarabel.NonnegativeConeT(len(upper_idx))
            )

        # Lower bounds: -d <= z - lb
        if len(lower_idx) > 0:

            A_blocks.append(-I[lower_idx])

            b_blocks.append(
                z[lower_idx] - lb[lower_idx]
            )

            cones.append(
                clarabel.NonnegativeConeT(len(lower_idx))
            )

        if len(A_blocks) > 0:

            A = sp.csc_matrix(np.vstack(A_blocks))
            b = np.concatenate(b_blocks)

        else:

            A = sp.csc_matrix((0, n))
            b = np.zeros(0)

        # Solver settings
        settings = clarabel.DefaultSettings()

        settings.verbose = False
        settings.max_iter = 200
        settings.tol_gap_abs = 1e-9
        settings.tol_gap_rel = 1e-9
        settings.tol_feas = 1e-9

        qp = clarabel.DefaultSolver(
            P, q, A, b, cones, settings
        )

        result = qp.solve()

        status = str(result.status)

        if self.verbose and (status != "Solved" or result.iterations > 30):

            print(
                f"QP Status: {status} | "
                f"Iterations: {result.iterations}"
            )

        if status != "Solved":

            return None, None, status

        d = np.asarray(result.x)
        dual = np.asarray(result.z)

        # Extract multipliers
        lambda_h = dual[:p]
        lambda_g = dual[p:p + m]

        offset = p + m

        lambda_bounds = np.zeros(n)

        if len(upper_idx) > 0:

            lambda_bounds[upper_idx] += dual[
                offset:offset + len(upper_idx)
            ]

            offset += len(upper_idx)

        if len(lower_idx) > 0:

            lambda_bounds[lower_idx] -= dual[
                offset:offset + len(lower_idx)
            ]

        # Match original OSQP multiplier format
        multipliers = np.concatenate([
            lambda_g,
            lambda_h,
            lambda_bounds
        ])

        return d, multipliers, status


    def violation(self, g, h):

        ineq_violation = np.sum(np.maximum(g, 0.0))

        eq_violation = np.sum(np.abs(h))

        return ineq_violation + eq_violation

    def merit(self, z, objective, inequality, equality, rho):

        cost = float(objective(z))
        g = np.asarray(inequality(z))
        h = np.asarray(equality(z))

        return cost + rho * self.violation(g, h)

    def line_search(self, z, d, objective, inequality, equality, grad, g, G, h, E, rho):

        alpha = 1.0

        merit_current = self.merit(z, objective, inequality, equality, rho)

        predicted_change = (grad @ d + rho * (self.violation(g + G @ d, h+ E @ d) - self.violation(g, h)))

        if predicted_change >= 0:
            return 0.0

        for _ in range(self.max_line_search):

            z_trial = z + alpha * d

            merit_trial = self.merit(z_trial, objective, inequality, equality, rho)

            if merit_trial <= (merit_current + self.c1 * alpha * predicted_change):
                return alpha

            alpha *= self.beta

        return 0.0

    def update_hessian(self, H, s, y):

        if np.linalg.norm(s) < 1e-12:
            return H

        Hs = H @ s

        sHs = s @ Hs
        sy = s @ y

        if sHs <= 1e-12:
            return np.eye(len(s))

        if sy >= 0.2 * sHs:
            theta = 1.0
        else:
            theta = 0.8 * sHs / (sHs - sy)

        r = theta * y + (1.0 - theta) * Hs

        sr = s @ r

        if sr <= 1e-12:
            return H

        H_new = (H - np.outer(Hs, Hs) / sHs + np.outer(r, r) / sr)

        H_new = 0.5 * (H_new + H_new.T)

        eig_min = np.min(np.linalg.eigvalsh(H_new))

        if eig_min < 1e-8:
            H_new += (1e-8 - eig_min) * np.eye(len(s))

        return H_new

    def solve_nlp(self, objective, z_init, inequality = None, equality = None, lb = None, ub = None):

        start = perf_counter()

        z = np.asarray(z_init, dtype=float).copy()
        n = len(z)

        if inequality is None:
            inequality = lambda z: jnp.zeros(0)

        if equality is None:
            equality = lambda z: jnp.zeros(0)

        if lb is None:
            lb = np.full(n, -np.inf)
        else:
            lb = np.broadcast_to(lb, (n,)).astype(float)

        if ub is None:
            ub = np.full(n, np.inf)
        else:
            ub = np.broadcast_to(ub, (n,)).astype(float)

        if np.any(lb > ub):
            raise ValueError("Invalid Variable Bounds.")

        z = np.clip(z, lb, ub)

        grad_f = jax.grad(objective)
        jac_g = jax.jacfwd(inequality)
        jac_h = jax.jacfwd(equality)

        H = np.eye(n)

        rho = self.rho

        history = {
            "cost": [],
            "violation": [],
            "step_norm": [],
            "stationarity": [],
            "alpha": []
            }

        success = False
        message = "Maximum Iterations Reached."
        iterations = 0

        for k in range(self.max_iter):

            iterations = k+1

            grad = np.asarray(grad_f(z))
            g = np.asarray(inequality(z))
            h = np.asarray(equality(z))

            G = np.asarray(jac_g(z))
            E = np.asarray(jac_h(z))

            if self.qp_solver == "clarabel":
                d, multipliers, status = self.solve_qp_clarabel(H, grad, g, G, h, E, z, lb, ub)
            elif self.qp_solver == "osqp":
                d, multipliers, status = self.solve_qp(H, grad, g, G, h, E, z, lb, ub)
            else:
                raise ValueError("Invalid QP Solver.")  

            if d is None:
                message = f"QP Solver Failed: {status}"
                break

            lambda_g = multipliers[:len(g)]
            lambda_h = multipliers[len(g):len(g) + len(h)]
            lambda_bounds = multipliers[len(g) + len(h):]

            grad_L = (grad + G.T @ lambda_g + E.T @ lambda_h + lambda_bounds)

            stationarity = np.linalg.norm(grad_L, ord=np.inf)

            violation = self.violation(g, h)
            step_norm = np.linalg.norm(d, ord=np.inf)

            complementarity = np.max(np.abs(lambda_g * g), initial=0.0)

            history["cost"].append(float(objective(z)))
            history["violation"].append(violation)
            history["step_norm"].append(step_norm)
            history["stationarity"].append(stationarity)

            if (step_norm <= self.tol and violation <= self.tol and stationarity <= self.tol and complementarity <= self.tol):
                success = True
                message = "SQP Convergence."
                break

            constraint_multipliers = np.concatenate([lambda_g, lambda_h])

            if constraint_multipliers.size > 0:
                rho = max(rho, 1.5 * np.max(np.abs(constraint_multipliers)))

            alpha = self.line_search(z, d, objective, inequality, equality, grad, g, G, h, E, rho)

            history["alpha"].append(alpha)

            if alpha == 0.0:
                message = "Line Search Failed."
                break

            z_new = z + alpha * d

            grad_new = np.asarray(grad_f(z_new))
            G_new = np.asarray(jac_g(z_new))
            E_new = np.asarray(jac_h(z_new))

            grad_L_new = (grad_new + G_new.T @ lambda_g + E_new.T @ lambda_h + lambda_bounds)

            s = z_new - z
            y = grad_L_new - grad_L

            H = self.update_hessian(H, s, y)

            z = z_new

        g_final = np.asarray(inequality(z))
        h_final = np.asarray(equality(z))

        final_violation = self.violation(g_final, h_final)

        bound_violation = max(np.max(lb - z, initial = 0.0), np.max( z - ub, initial = 0.0))

        feasible = (final_violation <= self.tol and bound_violation <= self.tol)

        runtime = perf_counter() - start

        return {
            'z': z,
            'cost': float(objective(z)),
            'runtime': runtime,
            'iterations': iterations,
            'success': success and feasible,
            'feasible': feasible,
            'violation': final_violation,
            'message': message,
            'history': history
        }

    def rollout(self, problem, U):

        x = jnp.asarray(problem.x0)
        states = [x]

        Ad = jnp.asarray(problem.Ad)
        G = jnp.asarray(problem.G)

        for k in range(problem.N):

            state_after_burn = x + G @ U[k]

            x = Ad @ state_after_burn

            states.append(x)

        return jnp.stack(states)

    def solve(self, problem, U_init=None, eps=1e-3):

        N = problem.N
        nu = problem.G.shape[1]

        goal = jnp.asarray(problem.goal)

        if U_init is None:

            A = problem.Ad
            B = problem.Ad @ problem.G

            C = np.hstack([
                np.linalg.matrix_power(A, N - 1 - k) @ B for k in range(N)
            ])

            target = (problem.goal - np.linalg.matrix_power(A,N) @ problem.x0)

            U_init = np.linalg.lstsq(C, target, rcond=None)[0].reshape(N, nu)

        def objective(z):

            U = z.reshape(N, nu)

            cost = jnp.sum(jnp.sqrt(jnp.sum(U**2, axis=1) + eps**2) - eps)

            return cost

        samples_per_step = 5

        sample_times = np.linspace(0, problem.dt, samples_per_step, endpoint=False)

        A_samples = jnp.asarray(np.stack([
            expm(problem.Ac * tau)
            for tau in sample_times
        ]))

        G = jnp.asarray(problem.G)

        def inequality(z):

            U = z.reshape(N, nu)
            X = self.rollout(problem, U)

            X_burn = X[:-1] + U @ G.T

            X_samples = jnp.einsum(
                "sij,kj->ksi", A_samples, X_burn
            )

            X_dense = jnp.concatenate([
                X_samples.reshape(-1, 4),
                X[-1:]
            ], axis=0)

            constraints = []

            for obstacle in problem.obstacles:

                center = jnp.asarray(obstacle.center)

                clearance = 0.1

                axes = jnp.asarray(obstacle.axes) + clearance

                normalized_position = ((X_dense[:, :2] - center) / axes)

                distance_squared = jnp.sum(normalized_position**2, axis=1)

                constraints.append(1.0 - distance_squared)

            if np.isfinite(problem.u_max):

                constraints.append(jnp.sum(U**2, axis=1) / problem.u_max**2 - 1.0)

            if np.isfinite(problem.v_max):

                velocity_before = X[:, 2:4]
                velocity_after = X[:-1, 2:4] + U

                constraints.append(jnp.sum(velocity_before**2, axis=1) / problem.v_max**2 - 1.0)

                constraints.append(jnp.sum(velocity_after**2, axis=1) / problem.v_max**2 - 1.0)

            if np.isfinite(problem.max_range):

                relative_position = X[:, :2] - goal[:2]

                constraints.append(jnp.sum(relative_position**2, axis=1) / problem.max_range**2 - 1.0)

            # Use a 1 mm numerical margin to help satisfy the original 3 m limit
            position_limit = problem.epsilon_p - 1e-3

            position_error = X[-1, :2] - goal[:2]
            constraints.append(jnp.atleast_1d(jnp.sum(position_error**2) / position_limit**2 - 1.0))
            
            velocity_error = X[-1, 2:4] - goal[2:4]

            constraints.append(jnp.atleast_1d(jnp.sum(velocity_error**2) / problem.epsilon_v**2 - 1.0))

            return jnp.concatenate(constraints)
        
        def equality(z):

            return jnp.zeros(0)

        lb = np.full(N * nu, -np.inf)
        ub = np.full(N * nu, np.inf)

        result = self.solve_nlp(
            objective=objective,
            z_init=np.asarray(U_init).reshape(-1),
            inequality=inequality,
            equality=equality,
            lb=lb,
            ub=ub
        )

        U_opt = result['z'].reshape(N, nu)

        X_opt = np.asarray(self.rollout(problem, U_opt))

        result['X'] = X_opt
        result['U'] = U_opt

        result['smoothed_cost'] = result['cost']
        result['cost'] = float(problem.cost(U_opt))

        result['metrics'] = problem.metrics(U_opt)

        result['position_error'] = result['metrics']['position_error']
        result['velocity_error'] = result['metrics']['velocity_error']

        return result