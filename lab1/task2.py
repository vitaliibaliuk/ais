import numpy as np
import matplotlib.pyplot as plt

N = 300

x1 = np.random.rand(N)
x2 = np.random.rand(N)

def xor(x1, x2):
    return (x1 > 0.5) ^ (x2 > 0.5)

y = xor(x1, x2)

x0 = x1[y == 0]
y0 = x2[y == 0]

x1_ = x1[y == 1]
y1_ = x2[y == 1]

plt.scatter(x0, y0, s=20, label="XOR = 0", alpha=0.6)
plt.scatter(x1_, y1_, s=20, label="XOR = 1", alpha=0.6)

x = np.linspace(-0.2, 1.2, 200)
plt.plot(x, 0.5 - x, '--', label="x1 + x2 = 0.5 (OR)")
plt.plot(x, 1.5 - x, '--', label="x1 + x2 = 1.5 (AND)")

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Двошаровий персептрон для XOR (випадкові точки)")
plt.legend()
plt.grid(True)
plt.xlim(-0.2, 1.2)
plt.ylim(-0.2, 1.2)

plt.show()
