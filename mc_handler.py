import argparse
import math
import os

import numpy as np
from sklearn.cluster import KMeans

import utils
from numpy.random import PCG64

from boundary_handler import get_boundary, get_unweighted_avg_distance, get_true_max_distance, get_inc_average_distance, \
    get_inc_average_distance_post, get_inc_max_distance, get_inc_max_distance_post, get_average_deviation, \
    get_max_deviation, get_normed_deviation, get_rootd_normed_deviation, get_normed_feature_boundary, \
    get_squared_normed_feature_boundary, get_summed_feature_boundary, get_squared_summed_feature_boundary, \
    extract_features, get_weight_update_boundary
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
    elif name == "long2":
        a = 2
        b = 8
        X = []
        while len(X) < num:
            u = generator.uniform(low=-1, high=1, size=2)
            if (u[0]**2 / a**2) + (u[1]**2 / b**2) < (1/b**2):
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


def make_mc_population(data_name, batch_size, mc_num, seed):
    data, _ = load_data(data_name)
    data_len = len(data)
    storage = {}

    i = 0
    for batch_start in range(0, data_len, batch_size):
        upper = batch_start + batch_size

        if upper < data_len: # only use full batches
            batch = data[batch_start:upper]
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

def process_mc_population(data_name, storage, mc_num):
    print(len(storage))

    dists = {}
    dists["tmax"] = []
    dists["tavg"] = []
    dists["10max"] = []
    dists["10avg"] = []
    dists["avg_dev"] = []
    dists["max_dev"] = []
    dists["norm_dev"] = []
    dists["dnorm_dev"] = []
    dists["norm_feature"] = []
    dists["sq_norm_feature"] = []
    dists["sum_feature"] = []
    dists["sq_sum_feature"] = []
    dists["closest_mc"] = []
    dists["half_closest_mc"] = []
    dists["closest_mc_insert"] = []
    dists["half_closest_mc_insert"] = []
    dists["inc_avg"] = []
    dists["inc_avg_post"] = []
    dists["inc_max"] = []
    dists["inc_max_post"] = []

    dists["weight_update_0.16"] = []
    dists["weight_update_1.22"] = []
    dists["weight_update_2.49"] = []
    dists["weight_update_0.17"] = []
    dists["weight_update_2.01"] = []
    dists["weight_update_0.56"] = []
    dists["weight_update_0.05"] = []
    dists["weight_update_min"] = []


    dists["tavgcos"] = []
    dists["tavgman"] = []
    dists["tavgcheb"] = []
    dists["inc_avgcos"] = []
    dists["inc_avgman"] = []
    dists["inc_avgcheb"] = []

    diffs = {}
    diffs["tmax"] = []
    diffs["tavg"] = []
    diffs["10max"] = []
    diffs["10avg"] = []
    diffs["avg_dev"] = []
    diffs["max_dev"] = []
    diffs["norm_dev"] = []
    diffs["dnorm_dev"] = []
    diffs["norm_feature"] = []
    diffs["sq_norm_feature"] = []
    diffs["sum_feature"] = []
    diffs["sq_sum_feature"] = []
    diffs["closest_mc"] = []
    diffs["half_closest_mc"] = []
    diffs["closest_mc_insert"] = []
    diffs["half_closest_mc_insert"] = []
    diffs["inc_avg"] = []
    diffs["inc_avg_post"] = []
    diffs["inc_max"] = []
    diffs["inc_max_post"] = []

    diffs["weight_update_0.16"] = []
    diffs["weight_update_1.22"] = []
    diffs["weight_update_2.49"] = []
    diffs["weight_update_0.17"] = []
    diffs["weight_update_2.01"] = []
    diffs["weight_update_0.56"] = []
    diffs["weight_update_0.05"] = []
    diffs["weight_update_min"] = []

    diffs["tavgcos"] = []
    diffs["tavgman"] = []
    diffs["tavgcheb"] = []
    diffs["inc_avgcos"] = []
    diffs["inc_avgman"] = []
    diffs["inc_avgcheb"] = []


    diffs["fixed"] = []
    dists["fixed"] = []
    dists["weight_update_avg"] = []
    diffs["weight_update_avg"] = []

    avgs = {}

    avgs["complex9_10"] = 0.10281959834313914
    avgs["pendigits_10"] = 0.6309152585800631
    avgs["har_10"] = 1.8559420642042803
    avgs["electricity_10"] = 0.18557032029347095
    avgs["adult_10"] = 1.520333820927416
    avgs["kddcup100k_10"] = 0.2072422610531228

    avgs["complex9_5"] = 0.15259412907890585
    avgs["pendigits_5"] = 0.7861185662573061
    avgs["har_5"] = 2.03865057439487
    avgs["electricity_5"] = 0.25258997194669247
    avgs["adult_5"] = 1.6391918795828535
    avgs["kddcup100k_5"] = 0.2632375219259396

    avgs["complex9_25"] = 0.05504716069618273
    avgs["pendigits_25"] = 0.4922866918315205
    avgs["har_25"] = 1.6500463964979664
    avgs["electricity_25"] = 0.12570351405006883
    avgs["adult_25"] = 1.3661005704060614
    avgs["kddcup100k_25"] = 0.1354993265296087

    avg = avgs[data_name + "_" + str(mc_num)]

    for batch_id, batch_storage in storage.items():
        print(batch_id)
        batch_mcs = {}
        for clu_id, clu_indices in batch_storage.items():
            mc = PopMC(data_name, batch_id, clu_indices)
            batch_mcs[clu_id] = mc
        centers = {mc_id:mc.center for mc_id, mc in batch_mcs.items()}

        for mc_id in batch_mcs.keys():
            mc = batch_mcs[mc_id]
            cf1 = mc.cf1
            cf2 = mc.cf2
            w = mc.w
            center = mc.center
            mc_data = mc.own_data

            var = (cf2 / w - (cf1 / w) ** 2)

            #print(var)

            dists["tavg"].append(get_unweighted_avg_distance(mc_data, center))
            dists["tmax"].append(get_true_max_distance(mc_data, center))
            dists["fixed"].append(avg)

            if len(mc_data) > 10:
                dists["10avg"].append(get_unweighted_avg_distance(mc_data[-10:], center))
                dists["10max"].append(get_true_max_distance(mc_data[-10:], center))
            else:
                dists["10avg"].append(get_unweighted_avg_distance(mc_data, center))
                dists["10max"].append(get_true_max_distance(mc_data, center))

            dists["inc_avg"].append(get_inc_average_distance(mc_data))
            dists["inc_avg_post"].append(get_inc_average_distance_post(mc_data))
            dists["inc_max"].append(get_inc_max_distance(mc_data))
            dists["inc_max_post"].append(get_inc_max_distance_post(mc_data))
            dists["weight_update_avg"].append(get_weight_update_boundary(mc_data, avg, 0.001))
            dists["weight_update_0.16"].append(get_weight_update_boundary(mc_data, 0.16, 0.001))
            dists["weight_update_0.05"].append(get_weight_update_boundary(mc_data, 0.05, 0.001))
            dists["weight_update_0.56"].append(get_weight_update_boundary(mc_data, 0.56, 0.001))
            dists["weight_update_2.01"].append(get_weight_update_boundary(mc_data, 2.01, 0.001))
            dists["weight_update_0.17"].append(get_weight_update_boundary(mc_data, 0.17, 0.001))
            dists["weight_update_2.49"].append(get_weight_update_boundary(mc_data, 2.49, 0.001))
            dists["weight_update_1.22"].append(get_weight_update_boundary(mc_data, 1.22, 0.001))
            dists["weight_update_min"].append(get_weight_update_boundary(mc_data, 0.001, 0.001))
            closest_mc = get_boundary("closest_mc", direction="expansive", mc_id=mc_id, mc_pos=centers)
            dists["closest_mc"].append(closest_mc)
            dists["half_closest_mc"].append(closest_mc/2)
            if closest_mc == np.inf:
                dists["closest_mc_insert"].append(0)
                dists["half_closest_mc_insert"].append(0)
            else:
                dists["closest_mc_insert"].append(closest_mc)
                dists["half_closest_mc_insert"].append(closest_mc/2)
            dists["avg_dev"].append(get_average_deviation(cf2, cf1, w))
            dists["max_dev"].append(get_max_deviation(cf2, cf1, w))
            dists["norm_dev"].append(get_normed_deviation(cf2, cf1, w))
            dists["dnorm_dev"].append(get_rootd_normed_deviation(cf2, cf1, w))

            normed_feature_boundary = get_normed_feature_boundary(cf2, cf1, w)
            if math.isnan(normed_feature_boundary):
                normed_feature_boundary = 0
            dists["norm_feature"].append(normed_feature_boundary)
            dists["sq_norm_feature"].append(get_squared_normed_feature_boundary(cf2, cf1, w))
            summed_feature_boundary = get_summed_feature_boundary(cf2, cf1, w)
            if math.isnan(summed_feature_boundary):
                summed_feature_boundary = 0
            dists["sum_feature"].append(summed_feature_boundary)
            dists["sq_sum_feature"].append(get_squared_summed_feature_boundary(cf2, cf1, w))

            for key in dists.keys():
                if key not in ["tavgcos", "tavgman", "tavgcheb", "inc_avgcos", "inc_avgman", "inc_avgcheb"]:
                    #print(key)
                    diffs[key].append(abs(np.array(dists[key][-1]-dists["tavg"][-1])))

            dists["tavgcos"].append(get_unweighted_avg_distance(mc_data, center, dist="cosine"))
            diffs["tavgcos"].append(abs(np.array(dists["tavgcos"][-1]-dists["tavgcos"][-1])))

            dists["tavgman"].append(get_unweighted_avg_distance(mc_data, center, dist="manhattan"))
            diffs["tavgman"].append(abs(np.array(dists["tavgman"][-1]-dists["tavgman"][-1])))

            dists["tavgcheb"].append(get_unweighted_avg_distance(mc_data, center, dist="chebyshev"))
            diffs["tavgcheb"].append(abs(np.array(dists["tavgcheb"][-1]-dists["tavgcheb"][-1])))

            dists["inc_avgcos"].append(get_inc_average_distance(mc_data, dist="cosine"))
            dists["inc_avgman"].append(get_inc_average_distance(mc_data, dist="manhattan"))
            dists["inc_avgcheb"].append(get_inc_average_distance(mc_data, dist="chebyshev"))

            diffs["inc_avgcos"].append(abs(np.array(dists["inc_avgcos"][-1]-dists["tavgcos"][-1])))
            diffs["inc_avgman"].append(abs(np.array(dists["inc_avgman"][-1]-dists["tavgman"][-1])))
            diffs["inc_avgcheb"].append(abs(np.array(dists["inc_avgcheb"][-1]-dists["tavgcheb"][-1])))

    #print(np.std(diffs["fixed"]))

    #print("euc", np.mean(diffs["inc_avg"]), "cos", np.mean(diffs["inc_avgcos"]), "man", np.mean(diffs["inc_avgman"]), "cheb", np.mean(diffs["inc_avgcheb"]))

    return dists, diffs

class PopMC:
    def __init__(self, data_name, batch_id, data_indices):
        data, _ = load_data(data_name)
        self.t = batch_id
        self.data_indices = data_indices
        self.own_data = data[self.data_indices]

        self.cf2, self.cf1, self.w = extract_features(self.own_data)

        #self.cf1 = np.sum(self.own_data, axis=0)
        #self.cf2 = np.sum(self.own_data**2, axis=0)
        #self.w = len(self.own_data)

        self.center = self.cf1/self.w




if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="complex9", type=str, help='Dataset')
    parser.add_argument('--seed', default=0, type=int, help='Seed')
    parser.add_argument('--mc_num', default=10, type=int, help='MC Num')
    parser.add_argument('--batch_size', default=1000, type=int, help='Batch Size')
    args = parser.parse_args()

    storage = make_mc_population(args.ds, args.batch_size, args.mc_num, args.seed)
    dists, diffs = process_mc_population(args.ds, storage, args.mc_num)

    if not os.path.exists("population_results"):
        os.makedirs("population_results", exist_ok=True)
    np.save(f"population_results/dists_{args.ds}_{args.batch_size}_{args.mc_num}_{args.seed}.npy", dists)
    np.save(f"population_results/diffs_{args.ds}_{args.batch_size}_{args.mc_num}_{args.seed}.npy", diffs)

    print("done")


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


