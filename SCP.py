
#Justen Part
# Take in nonconvex problem: approximate nonconvex constraints, repeatedely solve convex optimization problem using cvxpy+clarabel

# Initialize trajectroy: X_ref, U_ref
# Linearize obstacle constraints: build convex approximations near X_ref
# solve with cvxpy+clarabel: X*, U*
# evaluate original cost and constraints: accept/reject candidates, adjust trust region
# Repeat until convergence


# CVXPY - inputs: objective function, dynamics, constraints, variables
# CLARABEL - solves the convex problem formulated by cvxpy

# own algo: repeatedly updates trajectory and calls cvxpy+clarabel

# Clohessy-Wiltshire (CW) dynamics:
# x_k+1 = Ad * (x_k + G * delta_v_k)

# Ad: discrete spacecraft dynamics
# G: impulsive control input matrix
# x_0, x_goal, N (timesteps), u_max, v_max, max_range
# obstacle center [2x1 vector], obstacle axes = [a, b]
# reference trajectory: (N+1) x 4: current SCP trajectory estimate
# trust region radius (scalar): max change from reference trajectory

# x_k = [x y vx vy].T
# u_k = [delta_vx delta_vy].T

import time
import numpy as np
import cvxpy as cp

from Problem import Result
from scipy.linalg import expm


# An impulse changes velocity, but not position.
G = np.zeros((4, 2))
G[2:4, :] = np.eye(2)

#Parameters to tune
trust_radius_factor = 0.5 #for trust_radius decreasing factor 
#Edit tolerance value too

def intermediate_matrices(problem):
    """Calculate CWH transition matrices between timesteps."""

    # Four additional samples per 15-second interval
    sample_times = np.linspace(
        0.0, problem.dt, 5, endpoint=False
    )[1:]

    # State transition matrix at each sampled time
    return [expm(problem.Ac * t) for t in sample_times]

def rollout(problem, controls):
    """
    Simulate the spacecraft using discrete CWH dynamics.
    Given a control sequence U, it calculates the position and velocity at every timestep.
    """

    X = np.zeros((problem.N + 1, 4))
    X[0] = problem.x0

    for k in range(problem.N):

        x_current_state = X[k]
        delta_v = controls[k]

        #x_k+1 = A * (x_k + G*delta_v)
        # Apply the impulse at the start of the interval:
        x_next_state = problem.Ad @ (x_current_state + G @ delta_v)
        X[k + 1] = x_next_state

    return X


def initialize_reference(problem):
    """
    Finds an initial trajectory from the starting state to the goal using CVXPY and Clarabel.
    It satisfies the spacecraft dynamics, terminal tolerances, and physical constraints, but does not account for obstacles yet. This provides the starting trajectory for SCP.
    """

    N = problem.N
    X = cp.Variable((N + 1, 4))
    U = cp.Variable((N, 2))
    constraints = []

    # Initial and final states
    constraints.append(X[0] == problem.x0)

    # Append Terminal Position condition
    constraints.append( cp.norm( X[N, :2] - problem.goal[:2] , 2) <= problem.epsilon_p )

    # Append Terminal Velocity condition
    constraints.append( cp.norm( X[N, 2:4] - problem.goal[2:4] , 2) <= problem.epsilon_v)

    # Spacecraft dynamics and impulse limits
    for k in range(N):

        #append x_k+1 = A_d @ (x_k + G*delta_v)
        next_state = problem.Ad @ (X[k] + G @ U[k])
        constraints.append(X[k + 1] == next_state)

        #append u if less than u_max
        constraints.append(cp.norm(U[k], 2) <= problem.u_max)
        # append v if less than v_max
        constraints.append(cp.norm(X[k, 2:4], 2) <= problem.v_max)

        # append v_k + delta_v <= u_max
        constraints.append(cp.norm(X[k, 2:4] + U[k], 2) <= problem.v_max)

    #Append: Ensure spacecraft is always within a max distance from goal (distance_to_goal <= max_range)
    for k in range(N + 1):
        distance_to_goal = X[k, :2] - problem.goal[:2]
        constraints.append( cp.norm(distance_to_goal, 2) <= problem.max_range )

    # Append: ensure v_final <= v_max
    constraints.append( cp.norm(X[N, 2:4], 2) <= problem.v_max )

    # Find a reasonable starting control sequence and solves for a simple starting problem
    cost = cp.sum_squares(U)
    optimization = cp.Problem( cp.Minimize(cost), constraints)
    optimization.solve(solver=cp.CLARABEL)

    if optimization.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError("Could not find an initial trajectory.")

    controls_ref = np.array(U.value, copy=True)
    states_ref = rollout(problem, controls_ref)

    return states_ref, controls_ref #return initialized X_ref, U_ref


def evaluate_trajectory(problem, controls, penalty):
    """
    Evaluate the original fuel cost and obstacle violations.
    Calculates the fuel cost and obstacle violations of a given trajectory.
    J_merit = J_fuel + rho * V_fuel ; rho= penalty, V_fuel= total_violation

    This determines whether a new trajectory is better than the previous one. It also returns the maximum obstacle violation to assess feasibility.
    """

    X = rollout(problem, controls) #Gives X for all states

    # Finds total J_fuel for entire trajectory 
    fuel_cost = 0.0
    for k in range(problem.N):
        fuel_cost = fuel_cost + np.linalg.norm(controls[k])

    # Check each obstacle at each discrete state
    total_violation = 0.0
    max_violation = 0.0
    for obstacle in problem.obstacles:
        for k in range(problem.N + 1):
            position = X[k, :2]
            # d = Sqrt( (px - cx) / a^2 ) + (py - cy) / b^2 ) ) >= 1
            # Position relative to the center of the ellipse
            relative_position = position - obstacle.center
            normalized_position = relative_position / obstacle.axes
            distance = np.linalg.norm(normalized_position)

            # Violation when d >= 1 is false
            violation = max(0.0, 1.0 - distance)

            total_violation += violation #updates total_violation
            max_violation = max(max_violation, violation) #stores max violation


    # Check obstacle violations between timesteps
    A_intermediate = intermediate_matrices(problem)
    for obstacle in problem.obstacles:
        for k in range(problem.N):

            # Apply impulse at the beginning of the interval
            state_after_burn = X[k] + G @ controls[k]

            for A_tau in A_intermediate:
                # Propagate to intermediate position
                position = (A_tau @ state_after_burn)[:2]

                # Calculate normalized elliptical distance
                relative_position = position - obstacle.center
                distance = np.linalg.norm(
                    relative_position / obstacle.axes
                )

                # Calculate original obstacle violation
                violation = max(0.0, 1.0 - distance)

                total_violation += violation
                max_violation = max(max_violation, violation)


    # Accept/Reject SCP steps: J_merit = J_fuel + rho*V_total
    merit = fuel_cost + (penalty * total_violation)

    return merit, max_violation


def build_subproblem(problem, X_ref, U_ref, trust_radius, penalty):
    """
    Build one convex approximation of the trajectory problem.
    It does three important things:
    - Enforces dynamics, terminal conditions, and physical constraints.
    - Linearizes the elliptical obstacle constraints around the reference trajectory, using slack variables for temporary violations.
    - Adds a trust region to limit how far the new trajectory can move from the reference.
    CVXPY then formulates this convex problem for Clarabel to solve.
    """

    N = problem.N
    X = cp.Variable((N + 1, 4))
    U = cp.Variable((N, 2))
    constraints = []

    # Initial and final state constraints
    constraints.append(X[0] == problem.x0)
    # Terminal position and velocity tolerances
    constraints.append( cp.norm(X[N, :2] - problem.goal[:2], 2) <= problem.epsilon_p )
    constraints.append( cp.norm(X[N, 2:4] - problem.goal[2:4], 2) <= problem.epsilon_v )

    # Dynamics and maximum impulse constraints
    for k in range(N):
        #x_k+1 = A @ (x_k + G*delta_v)
        next_state = problem.Ad @ (X[k] + G @ U[k])
        constraints.append(X[k + 1] == next_state)

        #append u_k <= u_max
        constraints.append(cp.norm(U[k], 2) <= problem.u_max)

        # Maximum v_k <= v_max
        constraints.append( cp.norm(X[k, 2:4], 2) <= problem.v_max )

        # Maximum velocity immediately after impulse: v+delta_v <= v_max
        constraints.append( cp.norm(X[k, 2:4] + U[k], 2) <= problem.v_max )

    # Maximum final velocity: v_N <= v_max
    constraints.append( cp.norm(X[N, 2:4], 2) <= problem.v_max )
    # Maximum distance from goal position
    for k in range(N + 1):
        distance_to_goal = X[k, :2] - problem.goal[:2]
        constraints.append( cp.norm(distance_to_goal, 2) <= problem.max_range )

    # Trust region: restrict changes from reference positions
    for k in range(N + 1):
        position_change = X[k, :2] - X_ref[k, :2]
        constraints.append( cp.norm(position_change, 2) <= trust_radius )

    # Objective: minimize the sum of delta-v magnitudes
    fuel_cost = 0
    for k in range(N):
        fuel_cost = fuel_cost + cp.norm(U[k], 2) #total J_fuel cost

    cost = fuel_cost

    # Linearize the obstacle constraints
    num_obstacles = len(problem.obstacles)
    if num_obstacles > 0:
        # Slack allows temporary obstacle violations
        slack = cp.Variable( (num_obstacles, N + 1), nonneg=True )

        for j, obstacle in enumerate(problem.obstacles):
            for k in range(N + 1):
                reference_position = X_ref[k, :2]
                obstacle_center = obstacle.center

                # Direction from obstacle to reference point
                direction = reference_position - obstacle_center

                # Normalize using elliptical obstacle axes
                normalized_direction = direction / obstacle.axes
                distance = np.linalg.norm(normalized_direction)

                # Gradient of the elliptical distance function
                if distance > 1e-9:
                    grad = direction / (obstacle.axes**2 * distance)
                else:
                    grad = np.array([
                        1.0 / obstacle.axes[0],
                        0.0
                    ])

                # Linearized obstacle avoidance constraint
                new_position = X[k, :2]
                #Taylor series expansion to linearize: d(linearized) = d(p_ref) + gradient.T * (p_new - p_ref) + slack_j,k
                distance_linearized = distance + grad @ (new_position - reference_position)
                constraints.append(distance_linearized + slack[j, k] >= 1.0)

        # Linearize obstacle constraints between timesteps
        A_intermediate = intermediate_matrices(problem)
        num_samples = len(A_intermediate)

        # Slack for intermediate obstacle constraints
        slack_between = cp.Variable(
            (num_obstacles, N * num_samples),
            nonneg=True
        )

        for j, obstacle in enumerate(problem.obstacles):
            for k in range(N):

                # Reference spacecraft state after applying impulse
                ref_burn_state = X_ref[k] + G @ U_ref[k]

                # New spacecraft state being optimized
                new_burn_state = X[k] + G @ U[k]

                for s, A_tau in enumerate(A_intermediate):

                    # Reference position at intermediate time
                    ref_position = (A_tau @ ref_burn_state)[:2]

                    # Optimized position at intermediate time
                    new_position = (A_tau @ new_burn_state)[:2]

                    # Calculate normalized distance from obstacle
                    direction = ref_position - obstacle.center
                    distance = np.linalg.norm(
                        direction / obstacle.axes
                    )

                    # Gradient of elliptical distance function
                    if distance > 1e-9:
                        grad = direction / (
                            obstacle.axes**2 * distance
                        )
                    else:
                        grad = np.array([
                            1.0 / obstacle.axes[0],
                            0.0
                        ])

                    # First-order Taylor linearization
                    distance_linearized = distance + grad @ (new_position - ref_position)

                    # Add intermediate obstacle constraint
                    index = k * num_samples + s

                    constraints.append( distance_linearized + slack_between[j, index] >= 1.0 )

        # Penalize both node and intermediate obstacle violations
        obstacle_cost = penalty * (cp.sum(slack) + cp.sum(slack_between))

        cost += obstacle_cost
        
    #cost = fuel_cost + obstacle_cost
    optimization = cp.Problem( cp.Minimize(cost), constraints)
    return optimization, X, U

def solve(
    problem,
    max_iterations=30,
    trust_radius=10.0,
    penalty=1000.0,
    tolerance=1e-4,
    verbose=False
):
    """
    Solve the spacecraft trajectory problem using SCP.
    This is the main SCP algorithm, which calls the other functions.
    It repeatedly constructs and solves convex subproblems, evaluates the results, and accepts or rejects new trajectories. 
    It adjusts the trust radius and stops when the convergence conditions are satisfied or an iteration/failure limit is reached.
    It returns the final trajectory, control inputs, runtime, iteration count, and solver status.
    """

    start_time = time.perf_counter()

    # Step 1: Find the starting trajectory
    X_ref, U_ref = initialize_reference(problem)
    current_merit, current_violation = evaluate_trajectory(problem, U_ref, penalty)
    status = "max_iterations"
    iterations = 0

    #Repeatedly solve convex approximations until conditions are met
    for iteration in range(max_iterations):
        iterations += 1

        # Step 2. Build a convex problem using reference states and controls
        optimization, X, U = build_subproblem(problem, X_ref, U_ref, trust_radius, penalty)

        # Step 3: Solve using Clarabel, edge cases if solver fails
        try:
            optimization.solve(solver=cp.CLARABEL)
        except cp.error.SolverError: # Reduce trust region and try again
            trust_radius = trust_radius * trust_radius_factor
            if trust_radius < 1e-5:
                status = "solver_failed"
                break
            continue

        if optimization.status not in ( cp.OPTIMAL, cp.OPTIMAL_INACCURATE ):
            # Reduce trust region and try again
            trust_radius = trust_radius * trust_radius_factor
            if trust_radius < 1e-5:
                status = "solver_failed"
                break
            continue
        if U.value is None:
            status = "solver_failed"
            break

        # Step 4: Extract the optimized control sequence
        U_new = np.array(U.value, copy=True)

        if not np.all(np.isfinite(U_new)):
            status = "invalid_solution"
            break

        # Step 5: Evaluate the original problem
        X_new = rollout(problem, U_new) #Finds all X states
        new_merit, new_violation = evaluate_trajectory( problem, U_new, penalty )
        delta_J_improvement = new_merit - current_merit #change in J_merit

        if verbose:
            print(f"Iteration: {iterations}")
            print(f"Merit cost: {new_merit:.6f}")
            print(f"Obstacle violation: {new_violation:.6f}")
            print(f"Trust radius: {trust_radius:.4f}")
            print()

        # Step 5: Decide whether to accept the new trajectory: #delta_J < Threshold
        if delta_J_improvement > 1e-7:
            # Reject: merit cost increased from prev
            trust_radius = trust_radius * trust_radius_factor

        else: #Accept new merit cost
            # Measure how much the trajectory changed
            position_changes = X_new[:, :2] - X_ref[:, :2]
            step_size = np.max( np.linalg.norm(position_changes, axis=1) )

            # Accept the new trajectory
            X_ref = X_new
            U_ref = U_new
            current_merit = new_merit
            current_violation = new_violation

            # Check convergence
            if abs(delta_J_improvement) < tolerance and step_size < tolerance:
                if current_violation < tolerance:
                    status = "converged"
                else:
                    status = "stalled_with_obstacle_violation"
                break

            # Expand trust region after accepting a step
            trust_radius = min(trust_radius * 1.2,  100.0)

        if trust_radius < 1e-5:
            if current_violation < tolerance:
                status = "stalled"
            else:
                status = "stalled_with_obstacle_violation"
            break

    # Check the 'final' obstacle feasibility
    if current_violation >= tolerance and status == "max_iterations":
        status = "obstacle_violation"

    # Step 7: Return the solution
    runtime = time.perf_counter() - start_time
    result = Result(
        name="SCP",
        X=X_ref,
        U=U_ref,
        runtime_s=runtime,
        iterations=iterations,
        status=status
    )

    return result
