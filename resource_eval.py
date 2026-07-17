import argparse
import copy
import os
import pickle
import time
import tracemalloc

import numpy as np
import sklearn.datasets
from sklearn.preprocessing import minmax_scale
import utils
from boundary_handler import get_average_deviation, get_unweighted_avg_distance, get_max_deviation, \
    clean_up_instability, get_normed_feature_boundary


class SimpleMC:
    def __init__(self, cf1, w):
        self.cf1 = cf1
        self.w = w

    def get_center(self):
        return self.cf1 / self.w

    def insert(self, instance):
        self.cf1, self.w = self.virtual_insert(instance)

    def virtual_insert(self, instance):
        cf1_new = self.cf1 + instance
        w_new = self.w + 1
        return cf1_new, w_new

    def get_boundary(self):
        pass


class NormedDeviationMC(SimpleMC):
    def __init__(self, cf1, w):
        super().__init__(cf1, w)
        self.cf2 = np.linalg.norm(cf1) ** 2

    def insert(self, instance):
        self.cf1, self.cf2, self.w = self.virtual_insert(instance)

    def virtual_insert(self, instance):
        cf1_new, w_new = super().virtual_insert(instance)
        cf2_new = self.cf2 + np.linalg.norm(instance) ** 2
        return cf1_new, cf2_new, w_new

    def get_boundary(self):
        return (self.cf2 / self.w - (np.dot(self.cf1, self.cf1) / (self.w ** 2))) ** 0.5


class AverageDeviationMC(SimpleMC):
    def __init__(self, cf1, w):
        super().__init__(cf1, w)
        self.cf2 = cf1 ** 2

    def insert(self, instance):
        self.cf1, self.cf2, self.w = self.virtual_insert(instance)

    def virtual_insert(self, instance):
        cf1_new, w_new = super().virtual_insert(instance)
        cf2_new = self.cf2 + instance ** 2
        return cf1_new, cf2_new, w_new

    def get_boundary(self):
        return get_average_deviation(self.cf2, self.cf1, self.w)


class MaximumDeviationMC(SimpleMC):
    def __init__(self, cf1, w):
        super().__init__(cf1, w)
        self.cf2 = cf1 ** 2

    def insert(self, instance):
        self.cf1, self.cf2, self.w = self.virtual_insert(instance)

    def virtual_insert(self, instance):
        cf1_new, w_new = super().virtual_insert(instance)
        cf2_new = self.cf2 + instance ** 2
        return cf1_new, cf2_new, w_new

    def get_boundary(self):
        return get_max_deviation(self.cf2, self.cf1, self.w)


class NormedFeaturesMC(SimpleMC):
    def __init__(self, cf1, w):
        super().__init__(cf1, w)
        self.cf2 = cf1 ** 2

    def insert(self, instance):
        self.cf1, self.cf2, self.w = self.virtual_insert(instance)

    def virtual_insert(self, instance):
        cf1_new, w_new = super().virtual_insert(instance)
        cf2_new = self.cf2 + instance ** 2
        return cf1_new, cf2_new, w_new

    def get_boundary(self):
        return get_normed_feature_boundary(self.cf2, self.cf1, self.w)


class ClosestMCMC(SimpleMC):
    def __init__(self, cf1, w):
        super().__init__(cf1, w)

    def get_boundary(self, other_poss):
        if len(other_poss) == 0:
            return 0
        else:
            _, distance = sklearn.neighbors.NearestNeighbors(n_neighbors=1).fit(other_poss).kneighbors(
                self.get_center().reshape(1, -1), return_distance=True)
            return distance


class AverageDistanceMC(SimpleMC):
    def __init__(self, cf1, w, c):
        super().__init__(cf1, w)
        self.c = c
        self.storage = [cf1]

    def insert(self, instance):
        self.cf1, self.storage, self.w = self.virtual_insert(instance)

    def set_storage(self, storage):
        self.storage = storage

    def get_storage(self):
        return self.storage

    def virtual_insert(self, instance):
        cf1_new, w_new = super().virtual_insert(instance)
        if len(self.storage) >= self.c:
            storage = self.storage[1:]
        else:
            storage = self.storage
        storage.append(instance)
        return cf1_new, storage, w_new

    def get_boundary(self):
        return get_unweighted_avg_distance(self.get_center(), np.array(self.storage))

class IncrementalAverageMC(SimpleMC):
    def __init__(self, cf1, w):
        super().__init__(cf1, w)
        self.dist_sum = 0

    def insert(self, instance):
        self.cf1, self.dist_sum, self.w = self.virtual_insert(instance)

    def virtual_insert(self, instance):
        cf1_new, w_new = super().virtual_insert(instance)
        dist_sum = self.dist_sum + utils.distance_calc(instance, self.get_center(), "euclidean")
        return cf1_new, dist_sum, w_new

    def get_boundary(self):
        return self.dist_sum / self.w

class IncrementalAverageReuseMC(SimpleMC):
    def __init__(self, cf1, w):
        super().__init__(cf1, w)
        self.dist_sum = 0

    def insert(self, instance, new_distance):
        self.cf1, self.dist_sum, self.w = self.virtual_insert(instance, new_distance)

    def virtual_insert(self, instance, new_distance):
        cf1_new, w_new = super().virtual_insert(instance)
        dist_sum = self.dist_sum + new_distance
        return cf1_new, dist_sum, w_new

    def get_boundary(self):
        return self.dist_sum / self.w


class WeightedUpdateMC(SimpleMC):
    def __init__(self, cf1, w):
        super().__init__(cf1, w)
        self.wu_bound = 0.001
        self.growth = 0.001

    def insert(self, instance):
        self.cf1, self.wu_bound, self.w = self.virtual_insert(instance)

    def virtual_insert(self, instance):
        cf1_new, w_new = super().virtual_insert(instance)
        instance_dist = utils.distance_calc(instance, self.get_center(), "euclidean")
        wu_bound = max(self.growth, self.wu_bound + (
                ((2 * instance_dist / self.wu_bound) - 1) * self.growth))
        return cf1_new, wu_bound, w_new

    def get_boundary(self):
        return self.wu_bound

class WeightedUpdateReuseMC(SimpleMC):
    def __init__(self, cf1, w):
        super().__init__(cf1, w)
        self.wu_bound = 0.001
        self.growth = 0.001

    def insert(self, instance, new_distance):
        self.cf1, self.wu_bound, self.w = self.virtual_insert(instance, new_distance)

    def virtual_insert(self, instance, new_distance):
        cf1_new, w_new = super().virtual_insert(instance)
        wu_bound = max(self.growth, self.wu_bound + (
                ((2 * new_distance / self.wu_bound) - 1) * self.growth))
        return cf1_new, wu_bound, w_new

    def get_boundary(self):
        return self.wu_bound


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--boundary_type', default='weighted_update_reuse', type=str, help='Boundary Type')
    parser.add_argument('--max_N', default=10, type=int, help='Maximum N of MC')
    parser.add_argument('--q', default=5, type=int, help='Number of MCs')
    parser.add_argument('--d', default=2, type=int, help='Dimensionality of data')
    parser.add_argument('--seed', default=1, type=int, help='Random state for data generation (blob)')
    args = parser.parse_args()

    blobs = sklearn.datasets.make_blobs(n_samples=args.max_N + args.q - 1, centers=1, n_features=args.d,
                                        random_state=args.seed)[0]
    blobs = minmax_scale(blobs)
    other_mc_pos = blobs[:args.q - 1] - 5
    data = blobs[args.q - 1:]
    data = np.array(data)

    x_matrix = np.array([[0, 1], [0, 1]])
    x_vector = np.array([[0, 1]])
    utils.distance_calc(x_vector, x_vector, "euclidean")
    utils.distance_calc(x_matrix, x_vector, "euclidean")
    utils.distance_calc(x_matrix, x_matrix, "euclidean")

    virtual_ns_1 = np.linspace(start=2, stop=10, num=9).tolist()
    virtual_ns_2 = np.linspace(start=20, stop=100, num=9).tolist()
    virtual_ns_3 = np.linspace(start=200, stop=1000, num=9).tolist()
    virtual_ns_4 = np.linspace(start=2e3, stop=1e4, num=9).tolist()
    virtual_ns_5 = np.linspace(start=2e4, stop=1e5, num=9).tolist()
    virtual_ns_6 = np.linspace(start=2e5, stop=1e6, num=9).tolist()
    virtual_ns_7 = np.linspace(start=2e6, stop=1e7, num=9).tolist()

    virtual_ns = virtual_ns_1
    virtual_ns.extend(virtual_ns_2)
    virtual_ns.extend(virtual_ns_3)
    virtual_ns.extend(virtual_ns_4)
    virtual_ns.extend(virtual_ns_5)
    virtual_ns.extend(virtual_ns_6)
    virtual_ns.extend(virtual_ns_7)
    print(virtual_ns, len(virtual_ns))

    reset_storage = False
    if args.boundary_type == 'normed_deviation':
        mc = NormedDeviationMC(data[0], 1)
    elif args.boundary_type == 'average_deviation':
        mc = AverageDeviationMC(data[0], 1)
    elif args.boundary_type == 'max_deviation':
        mc = MaximumDeviationMC(data[0], 1)
    elif args.boundary_type == 'normed_features':
        mc = NormedFeaturesMC(data[0], 1)
    elif args.boundary_type == 'closest_mc':
        mc = ClosestMCMC(data[0], 1)
    elif args.boundary_type == 'fixed':
        mc = SimpleMC(data[0], 1)
    elif args.boundary_type == 'average_distance':
        mc = AverageDistanceMC(data[0], 1, np.inf)
        reset_storage = True
    elif args.boundary_type == 'average_distance_1000':
        mc = AverageDistanceMC(data[0], 1, 1000)
        reset_storage = True
    elif args.boundary_type == 'average_distance_100':
        mc = AverageDistanceMC(data[0], 1, 100)
        reset_storage = True
    elif args.boundary_type == 'average_distance_10':
        mc = AverageDistanceMC(data[0], 1, 10)
        reset_storage = True
    elif args.boundary_type == 'latest_avg':
        mc = IncrementalAverageMC(data[0], 1)
    elif args.boundary_type == 'latest_avg_reuse':
        mc = IncrementalAverageReuseMC(data[0], 1)
    elif args.boundary_type == 'weighted_update':
        mc = WeightedUpdateMC(data[0], 1)
    elif args.boundary_type == 'weighted_update_reuse':
        mc = WeightedUpdateReuseMC(data[0], 1)

    mems = {}
    runtimes = {}
    sum_ws = {}

    for i in range(args.max_N-1):
        cur_data = data[i+1]
        if i + 2 in virtual_ns:
            print(i + 2)
            if reset_storage:
                storages = []
                for j in range(1001):
                    storages.append(copy.deepcopy(mc.get_storage()))
            start = time.time()
            positions = other_mc_pos.tolist()
            positions.append(mc.get_center())
            sum_w = 0
            for j in range(1000):
                if reset_storage:
                    mc.set_storage(storages[j])
                    #print(mc.get_storage())
                if args.q > 1:
                    closest_mc, distance = (sklearn.neighbors.NearestNeighbors(n_neighbors=1).fit(positions).
                                            kneighbors(cur_data.reshape(1, -1), return_distance=True))
                else:
                    distance = utils.distance_calc(cur_data, mc.get_center(), "euclidean")
                if args.boundary_type == "closest_mc":
                    bound = mc.get_boundary(other_mc_pos)
                elif args.boundary_type == "fixed":
                    bound = 0
                else:
                    bound = mc.get_boundary()
                if args.boundary_type == "latest_avg_reuse" or args.boundary_type == "weighted_update_reuse":
                    bound = mc.virtual_insert(cur_data, distance)
                else:
                    mc.virtual_insert(cur_data)
            if reset_storage:
                mc.set_storage(storages[1000])
            stop = time.time()
            runtime = stop - start
            runtimes[i + 2] = runtime
            sum_ws[i + 2] = sum_w

        if args.boundary_type == "latest_avg_reuse" or args.boundary_type == "weighted_update_reuse":
            distance = utils.distance_calc(cur_data, mc.get_center(), "euclidean")
            bound = mc.insert(cur_data, distance)
        else:
            mc.insert(cur_data)
        if i + 2 in virtual_ns:
            #mems[i + 1] = asizeof.asizeof(mc)
            mems[i + 2] = len(pickle.dumps(mc))
            # tracemalloc.start()
            # mc = copy.deepcopy(mc)
            # mem = tracemalloc.get_traced_memory()
            # tracemalloc.stop()
            # mems[i+1] = mem[1]
            print(mems[i + 2], runtimes[i + 2])

            if not os.path.exists(f"resource_eval/"):
                os.makedirs(f"resource_eval/", exist_ok=True)
            np.save(f"resource_eval/mems_{args.boundary_type}_{args.q}_{args.d}_{args.max_N}_{args.seed}.npy", mems)
            np.save(f"resource_eval/runtimes_{args.boundary_type}_{args.q}_{args.d}_{args.max_N}_{args.seed}.npy", runtimes)

    print(mems)
    print(runtimes)
