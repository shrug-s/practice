import numpy as np
import math
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm

# normalizing factor of distribution


def dirpdf(x, alpha):
    s = 0.0
    for i in range(len(alpha)):
        s = s+math.lgamma(alpha[i])
    factor = np.exp(math.lgamma(sum(alpha)) - s)
    c = np.ones(x.shape[0])
    for j in range(x.shape[0]):
        for i in range(len(alpha)):
            c[j] = c[j] * x[j, i]**(alpha[i] - 1.0)
    return c*factor


# simplex
X = np.arange(0, 1.1, 0.01)
Y = np.arange(0, 1.1, 0.01)
xx, yy = np.meshgrid(X, Y)
nx = X.size
ny = Y.size
Z = np.ones((nx, ny)) - xx - yy
Zout = Z <= 0
Z[Zout] = np.nan

# alpha parameter
a = [5, 5, 2]
x = xx.reshape((nx*nx, 1))
x = np.append(x, yy.reshape((ny*ny, 1)), axis=1)
x = np.append(x, Z.reshape((nx*ny, 1)), axis=1)
c = dirpdf(x, a)
c = c.reshape((nx, ny))


# illustrate density function on flat triangle
h = plt.contourf(X, Y, c)
plt.axis('scaled')
plt.colorbar()
plt.show()
