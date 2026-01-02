import copy
from pprint import pprint

import numpy as np
import sklearn
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_circles
from sklearn.preprocessing import MinMaxScaler

import utils
from numpy.random import PCG64

from datahandler import load_data


def symmetrize(X, axis=0.):
    mirror = np.array(X)
    if axis == 0 or axis == 1:
        mirror[:,axis] = mirror[:,axis]*-1
    elif axis == 0.5:
        mirror[:,0] = mirror[:,1]
        mirror[:,1] = np.array(X)[:,0]
    X.extend(mirror.tolist())
    return X


def make_exemplar(name, num, seed):
    generator = np.random.Generator(PCG64(seed))
    if name == "ring":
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
        X = np.zeros((num, 2))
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
    elif name == "long_angle":
        a = 8
        b = 1.5
        X = []
        while len(X) < num:
            u = generator.uniform(low=-1, high=1, size=2)
            if (u[0]**2 / a**2) + (u[1]**2 / b**2) < (1/a**2):
                u[1] = u[1] + u[0]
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
                #print(u)
    X = np.array(X)
    X = X/2
    X = X + np.array([0.5, 0.5])
    X = X * 100
    return X


def make_data_segmentation(data_name, batch_size, mc_num, seed):
    data, _ = load_data(data_name)
    data_len = len(data)
    storage = {}

    i = 0
    for batch_start in range(0, data_len, batch_size):
        upper = min(batch_start + batch_size, data_len)
        #print(batch_start, upper)
        batch = data[batch_start:upper]
        #print(len(batch))

        if len(batch) > mc_num:
            kmeans = KMeans(n_clusters=mc_num, random_state=seed)
            clusters = kmeans.fit_predict(batch)

            storage[i] = {}
            #print(clusters)
            #print(np.unique(clusters, return_index=True))

            for cluid in np.unique(clusters):
                idx = np.where(clusters == cluid)[0]
                actual_ids = batch_start + idx
                for j in range(len(idx)):
                    for d in range(len(data[0])):
                        assert data[actual_ids[j]][d] == batch[idx[j]][d]
                storage[i][cluid] = actual_ids
                #print(np.mean(batch[idx], axis=0))

        i += 1
    return storage

def process_data_segmentation(data_name, storage):
    for batch_id, batch_storage in storage.items():
        batch_mcs = []
        for clu_id, clu_indices in batch_storage.items():
            mc = FakeMC(data_name, batch_id, clu_indices)
            batch_mcs.append(mc)


class FakeMC:
    def __init__(self, data_name, batch_id, data_indices):
        data, _ = load_data(data_name)
        self.t = batch_id
        self.data_indices = data_indices
        own_data = data[self.data_indices]
        self.center = np.mean(own_data, axis=0)

        #print(self.center)

if __name__ == "__main__":
    data_name = "complex9"
    storage = make_data_segmentation(data_name, 1000, 100, 0)
    process_data_segmentation(data_name, storage)



    # xnames = ["ring", "filled", "point", "long", "long_angle", "bone", "multi", "lopside", "square"]
    # for xname in xnames:
    #     X = make_exemplar(xname, 1000, seed=1)
    #     print(xname)
    #     #print(X)
    #     mean = np.mean(X, axis=0)
    #     std = np.std(X, axis=0)
    #     dists = utils.distance_calc(mean, X, "euclidean")
    #     radius = max(dists)
    #     mean_dist = np.mean(dists)
    #     print("mean:", mean, ", std:", std, ", radius:", radius, ", mean_dist:", mean_dist, ", size:", len(X))
    #     plt.figure(figsize=(8,8))
    #     plt.scatter(x=X[:,0], y=X[:,1], alpha=1)
    #     plt.xlim([-0.2,1.2])
    #     plt.ylim([-0.2,1.2])
    #     plt.show()
    #     plt.close()


