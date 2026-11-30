from MPPI import MPPI
from Problem import Problem


problem = Problem(

    x0=[100, 0, 0, 0],

    goal=[0, 0, 0, 0],

    N=50,

    dt=60,

    orbital_radius=6771000
)



mppi = MPPI(
    problem,
    K=2000,
    num_iterations=100,
    temperature=5.0,
    noise_sigma=0.05
)

X, U = mppi.solve()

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