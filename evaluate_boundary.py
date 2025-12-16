import numpy as np
from matplotlib import pyplot as plt

import utils
from mc_handler import get_exemplar




if __name__ == "__main__":
    xnames = ["circle", "filled", "point", "long", "bone", "multi", "lopside", "square"]
    for xname in xnames:
        X = get_exemplar(xname, 1000, seed=1)
        print(xname)
        print(X)
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        dists = utils.distance_calc(mean, X, "euclidean")
        radius = max(dists)
        mean_dist = np.mean(dists)
        print("mean:", mean, ", std:", std, ", radius:", radius, ", mean_dist:", mean_dist, ", size:", len(X))
        plt.figure(figsize=(8,8))
        plt.scatter(x=X[:,0], y=X[:,1], alpha=1)
        plt.xlim([-1.2,1.2])
        plt.ylim([-1.2,1.2])
        plt.show()
        plt.close()