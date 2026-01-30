import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
np.random.seed(1)

x, y = make_blobs(n_samples=300, centers=2, cluster_std=1.2)
w = np.zeros(x.shape[1])
b = 0.0
lr = 0.02
losses = []


def sigmoid(z): return 1/(1+np.exp(-z))


for _ in range(300):
    z = x.dot(w)+b
    p = sigmoid(z)
    loss = -(y*np.log(p+1e-12)+(1-y) * np.log(1-p+1e-12)).mean()
    losses.append(loss)
    dz = p - y
    dw = x.T.dot(dz) / len(x)
    db = dz.mean()
    w -= lr * dw
    b -= lr * db

plt.figure()
plt.plot(losses, color="blue")
plt.title("Logistic Regression — Loss (Cross-Entropy)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

xx, yy = np.meshgrid(
    np.linspace(x[:, 0].min()-1, x[:, 0].max()+1, 200),
    np.linspace(x[:, 1].min()-1, x[:, 1].max()+1, 200)
)
grid = np.c_[xx.ravel(), yy.ravel()]
probs = sigmoid(grid.dot(w) + b).reshape(xx.shape)

plt.figure()
plt.contourf(xx, yy, probs, levels=25, cmap="Blues", alpha=0.8)
plt.scatter(x[:, 0], x[:, 1], c=y, edgecolors='k', cmap="coolwarm")
plt.title("Logistic Regression — Decision Boundary")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)
plt.show()
