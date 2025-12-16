import copy
import numpy as np
import sklearn
from matplotlib import pyplot as plt
from sklearn.datasets import make_circles
import utils
from numpy.random import PCG64


def symmetrize(X, axis=0.):
    mirror = np.array(X)
    if axis == 0 or axis == 1:
        mirror[:,axis] = mirror[:,axis]*-1
    elif axis == 0.5:
        mirror[:,0] = mirror[:,1]
        mirror[:,1] = np.array(X)[:,0]
    X.extend(mirror.tolist())
    return X


def get_exemplar(name, num, seed):
    generator = np.random.Generator(PCG64(seed))
    if name == "circle":
        #http://extremelearning.com.au/how-to-generate-uniformly-random-points-on-n-spheres-and-n-balls/
        u = generator.normal(0, 1, (num, 2))  # an array of d normally distributed random variables
        norm = np.sqrt(np.sum(u**2, 1))
        X = np.divide(u, norm[:, None])
    elif name == "filled":
        #http://extremelearning.com.au/how-to-generate-uniformly-random-points-on-n-spheres-and-n-balls/
        u = generator.normal(0, 1, (num, 2))  # an array of d normally distributed random variables
        norm = np.sqrt(np.sum(u**2, 1))
        r = generator.random(num) ** (1.0 / 2)
        normed = np.divide(u, norm[:, None])
        X = r[:, None] * normed
    elif name == "point":
        X = [[0,0]*num]
    elif name == "square":
        X = generator.uniform(low=-1, high=1, size=(num, 2))
    elif name == "long":
        a = 8
        b = 1.5
        X = []
        while len(X) < num:
            u = generator.uniform(low=-1, high=1, size=2)
            if (u[0]**2 / a**2) + (u[1]**2 / b**2) < (1/a**2):
                X.append(u)
    elif name == "multi":
        #http://extremelearning.com.au/how-to-generate-uniformly-random-points-on-n-spheres-and-n-balls/
        u = generator.normal(0, 1, (num, 2))  # an array of d normally distributed random variables
        norm = np.sqrt(np.sum(u**2, 1))
        r = generator.random(num) ** (1.0 / 2)
        normed = np.divide(u, norm[:, None])
        X = r[:, None] * normed * 0.25
        X[:int(num/2), 0] += 0.5
        X[int(num/2):, 0] -= 0.5
    elif name == "lopside":
        a = 8
        b = 1.5
        c = 0.25
        X = []
        while len(X) < num:
            u = generator.uniform(low=-1, high=1, size=2)
            if (u[0]**2 / a**2) + (u[1]**2 / b**2) < (1/a**2) or (((u[0]-0.25)**2 / c**2) + (u[1]**2 / c**2) < 8 and u[0] > 0.4):
                X.append(u)
    elif name == "bone":
        a = 8
        b = 1.5
        c = 0.25
        X = []
        while len(X) < num:
            u = generator.uniform(low=-1, high=1, size=2)
            if ((u[0]**2 < 0.81 and u[1]**2 < 0.04) or
                    ((u[0]-0.75)**2 / c**2) + ((u[1]+0.25)**2 / c**2) < 1 or
                    ((u[0] + 0.75) ** 2 / c ** 2) + ((u[1] + 0.25) ** 2 / c ** 2) < 1 or
                    ((u[0] + 0.75) ** 2 / c ** 2) + ((u[1] - 0.25) ** 2 / c ** 2) < 1 or
                    ((u[0] - 0.75) ** 2 / c ** 2) + ((u[1] - 0.25) ** 2 / c ** 2) < 1
            ):
                X.append(u)
                print(u)


    return np.array(X)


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


