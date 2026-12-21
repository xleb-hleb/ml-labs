import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib import cm

N = 25
X1, X2 = np.meshgrid(np.linspace(0.2, 2.9, N), np.linspace(-1, 2, N))
df = pd.DataFrame({'x1': X1.ravel(), 'x2': X2.ravel()})
df['y'] = (1 / np.tan(df.x1)) / (2 + np.exp(-2 * df.x2))
assert len(df) > 400 and np.isfinite(df.y).all()
df.to_csv('lab02_data.csv', index=False)

df = pd.read_csv('lab02_data.csv')
x2_const = df.x2.unique()[N // 2]
x1_const = df.x1.unique()[N // 4]
cut_x2 = df[df.x2 == x2_const]
cut_x1 = df[df.x1 == x1_const]
assert len(cut_x2) == N and len(cut_x1) == N

plt.figure(figsize=(10, 4))
plt.subplot(121)
plt.plot(cut_x2.x1, cut_x2.y, 'o-')
plt.xlabel('x1')
plt.ylabel('y')
plt.title('y(x1) при x2 = {:.2f}'.format(x2_const))
plt.subplot(122)
plt.plot(cut_x1.x2, cut_x1.y, 'o-')
plt.xlabel('x2')
plt.ylabel('y')
plt.title('y(x2) при x1 = {:.2f}'.format(x1_const))

print(df.agg(['mean', 'min', 'max']))
filtered = df[(df.x1 < df.x1.mean()) | (df.x2 < df.x2.mean())]
filtered.to_csv('lab02_filtered.csv', index=False)
print(len(filtered))

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
surf = ax.plot_surface(df.x1.values.reshape(N, N), df.x2.values.reshape(N, N),
                       df.y.values.reshape(N, N), cmap=cm.coolwarm)
fig.colorbar(surf, shrink=0.5, aspect=5)
ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
plt.show()
