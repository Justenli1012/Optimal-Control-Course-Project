from MPPI import MPPI
from Problem import Problem
import numpy as np


def scp_style_cost(problem,X,U):
    fuel_cost = np.sum(np.linalg.norm(U, axis=1))
    position_error = np.linalg.norm(X[-1,:2]-problem.goal[:2])
    velocity_error = np.linalg.norm(X[-1,2:]-problem.goal[2:])
    running_cost = np.sum(np.linalg.norm(X[:,:2]-problem.goal[:2],axis=1))

    return (fuel_cost+1000 * position_error+100 * velocity_error+0.1 * running_cost)


problem = Problem(

    x0=[100, 0, 0, 0],

    goal=[0, 0, 0, 0],

    N=50,

    dt=60,

    orbital_radius=6771000
)



mppi = MPPI(
    problem,
    scp_style_cost,
    K=2000,
    num_iterations=100,
    temperature=5.0,
    noise_sigma=0.05
    )

X, U, runtime = mppi.solve()

print(X[-1])


import matplotlib.pyplot as plt

plt.plot(X[:,0], X[:,1], 'o-')
plt.scatter(
    problem.x0[0],
    problem.x0[1],
    color='green',
    label='Start'
)
plt.scatter(
    problem.goal[0],
    problem.goal[1],
    color='red',
    label='Goal'
)

plt.axis('equal')
plt.legend()
plt.show()