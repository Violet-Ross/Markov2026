import numpy as np
import pandas as pd
import networkx as nx
import random

import matplotlib.pyplot as plt

from scipy.optimize import brentq
from scipy.special import gammaincc 

def diffusion(G, phi, seed):
    active = set([seed])

    something_changed = True
    while something_changed:
        something_changed = False

        nodes = list(G.nodes)
        random.shuffle(nodes)

        for node in nodes:
            if node in active:
                continue

            neighbors = list(G.neighbors(node))
            if len(neighbors) == 0:
                continue

            active_neighbors = [n for n in neighbors if n in active]
            fraction_active = len(active_neighbors) / len(neighbors)

            if fraction_active >= phi:
                active.add(node)
                something_changed = True

    return active

n = 10000
state_matrix = np.zeros((len(np.arange(0, 16, step = 0.5)) * len(np.arange(0.1, 0.26, 0.01)),3))
ind = 0

for z in np.arange(0, 16, step = 0.5):
    print(z)
    for phi in np.arange(0.1, 0.26, 0.01):
        state = 0
        for iter in range(100):
            G = nx.fast_gnp_random_graph(n, z/n)
            seed = random.randint(0, n - 1)
            active = diffusion(G, phi, seed)
            if len(active) > 0.1 * n:
                state = 1
                break
        state_matrix[ind] = np.array([z, phi, state])
        ind += 1

df = pd.DataFrame(state_matrix, columns=["z", "phi", "global_cascade"])
df.to_csv("state_matrix.csv", index=False)

df = pd.read_csv("state_matrix.csv")
z_values = np.sort(df["z"].unique())
phi_values = np.sort(df["phi"].unique())
grid = df["global_cascade"].to_numpy().reshape(len(z_values), len(phi_values))

for column, phi in enumerate(phi_values):
    z_with_cascades = z_values[grid[:, column] == 1]
    if len(z_with_cascades) > 0:
        plt.plot([phi, phi], [z_with_cascades.min(), z_with_cascades.max()],
                 "o", color="black", linestyle="none")

def window_edges(phi):
    K = int(np.floor(1 / phi + 1e-9))
    condition = lambda z: z * gammaincc(K - 1, z) - 1
    lower = brentq(condition, 1, K - 1)
    upper = brentq(condition, K - 1, 50)
    return lower, upper

fine_phi = np.linspace(0.10, 0.25, 1000)
edges = np.array([window_edges(phi) for phi in fine_phi])
plt.plot(fine_phi, edges[:, 0], "--", color="black")
plt.plot(fine_phi, edges[:, 1], "--", color="black")
plt.plot([0.25, 0.25], edges[-1], "--", color="black")

plt.xlabel(r"$\phi_*$")
plt.ylabel(r"$z$")
plt.xlim(0.1, 0.26)
plt.ylim(0, 16)

plt.text(0.20, 11, "No Global Cascades", ha="center", va="center", fontweight="bold")
plt.text(0.145, 4, "Global Cascades", ha="center", va="center", fontweight="bold")

plt.savefig("fig_replicate.png", dpi=500, bbox_inches="tight")