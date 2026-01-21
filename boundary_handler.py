import numpy as np
from matplotlib import pyplot as plt
import matplotlib.patches as ptc
import utils
from mc_handler import make_exemplar


def get_true_mean(X):
    return np.mean(X, axis=0)


def get_true_std(X):
    return np.std(X, axis=0)


def get_true_distance(X, center, dist="euclidean"):
    return utils.distance_calc(center, X, dist)


def get_true_avg_distance(X, center, dist="euclidean"):
    return np.mean(get_true_distance(X, center, dist))


def get_true_max_distance(X, center, dist="euclidean"):
    return np.max(get_true_distance(X, center, dist))


def extract_features(X):
    n = len(X)
    cf2 = np.zeros(len(X[0]))
    cf1 = np.zeros(len(X[0]))
    for d in range(len(X[0])):
        cf2[d] = np.sum(X[:, d] ** 2)
        cf1[d] = np.sum(X[:, d])
    return cf2, cf1, n


def get_average_deviation(cf2, cf1, n):
    deviation = (cf2 / n - (cf1 / n) ** 2) ** 0.5
    average_deviation = np.mean(deviation)
    return average_deviation


def get_max_deviation(cf2, cf1, n):
    deviation = (cf2 / n - (cf1 / n) ** 2) ** 0.5
    average_deviation = np.max(deviation)
    return average_deviation


def get_normed_deviation(cf2, cf1, n):
    normed_deviation = (np.sum(cf2 / n - (cf1 / n) ** 2)) ** 0.5
    return normed_deviation


def get_rootd_normed_deviation(cf2, cf1, n):
    normed_deviation = (np.sum(cf2 / n - (cf1 / n) ** 2) / len(cf2)) ** 0.5
    return normed_deviation


def get_normed_feature_boundary(cf2, cf1, n):
    cf2_norm = np.sum(cf2 ** 2) ** 0.5
    cf1_norm = np.sum(cf1 ** 2) ** 0.5
    boundary = (cf2_norm / n - (cf1_norm / n) ** 2) ** 0.5
    return boundary


def get_squared_normed_feature_boundary(cf2, cf1, n):
    cf2_norm = np.sum(cf2 ** 2) ** 0.5
    cf1_norm = np.sum(cf1 ** 2) ** 0.5
    boundary = cf2_norm / n - (cf1_norm / n) ** 2
    return boundary


def get_summed_feature_boundary(cf2, cf1, n):
    boundary = (np.sum(cf2) / n - (np.sum(cf1) / n) ** 2) ** 0.5
    return boundary


def get_squared_summed_feature_boundary(cf2, cf1, n):
    boundary = (np.sum(cf2) / n - (np.sum(cf1) / n) ** 2)
    return boundary


# if __name__ == "__main__":
#     X = np.array([[18,5], [6, 18], [5, 9]])
#     print(get_average_deviation(X))
#     print(get_max_deviation(X))
#     print(get_normed_deviation(X))
#     print(get_rootd_normed_deviation(X))
#     print(get_normed_feature_boundary(X))
#     print(get_squared_normed_feature_boundary(X))
#     print(get_summed_feature_boundary(X))
#     print(get_squared_summed_feature_boundary(X))

def get_boundary_features(boundary_type, cf2, cf1, n, bypass=False):
    if cf2 is None or cf1 is None or n is None:
        if bypass:
            return np.nan
        else:
            raise ValueError
    if boundary_type == "average_deviation":
        return get_average_deviation(cf2, cf1, n)
    elif boundary_type == "max_deviation":
        return get_max_deviation(cf2, cf1, n)
    elif boundary_type == "normed_deviation":
        return get_normed_deviation(cf2, cf1, n)
    elif boundary_type == "rootd_normed_deviation":
        return get_rootd_normed_deviation(cf2, cf1, n)
    elif boundary_type == "normed_features":
        return get_normed_feature_boundary(cf2, cf1, n)
    elif boundary_type == "squared_normed_features":
        return get_squared_normed_feature_boundary(cf2, cf1, n)
    elif boundary_type == "summed_feature":
        return get_summed_feature_boundary(cf2, cf1, n)
    elif boundary_type == "squared_summed_feature":
        return get_squared_summed_feature_boundary(cf2, cf1, n)
    else:
        raise NotImplementedError


def get_boundary_mcs(boundary_type, mc_id, mc_pos, distance, bypass, direction):
    if mc_id is None or mc_pos is None:
        if bypass:
            return np.nan
        else:
            raise ValueError
    #print(mc_pos)
    own_pos = mc_pos[mc_id]
    other_pos = []
    for mc_id2, mc_mean in mc_pos.items():
        if mc_id != mc_id2:
            other_pos.append(mc_mean)
    if boundary_type == "closest_mc":
        if len(other_pos) < 1:
            if direction == "inclusive": # if inclusion, nothing gets included
                return 0
            else:
                return np.inf # if expansive, already too large
        distances = utils.distance_calc(own_pos, other_pos, distance)
        return min(distances)
    else:
        raise NotImplementedError

def get_boundary_data(boundary_type, data, center, bypass, distance):
    if data is None:
        if bypass:
            return np.nan
        else:
            raise ValueError
    if boundary_type == "max_distance":
        return get_true_max_distance(data, center, distance)
    elif boundary_type == "avg_distance":
        return get_true_avg_distance(data, center, distance)

def get_boundary_fixed(value, bypass):
    if value is None:
        if bypass:
            return np.nan
        else:
            raise ValueError
    else:
        return value


def get_boundary(boundary_type, direction, mc_id=None, data=None, cf2=None, cf1=None, n=None, mc_pos=None, eps=None, dist_sum =None, max_dist=None, bypass=False,
                      distance="euclidean"):
    feature_boundaries = ["average_deviation", "max_deviation", "normed_deviation", "rootd_normed_deviation",
                          "normed_features", "squared_normed_features", "summed_feature", "squared_summed_feature"]
    mc_boundaries = ["closest_mc"]
    data_boundaries = ["max_distance", "avg_distance"]
    fixed_boundaries = ["eps"]

    boundary_dist = None
    if boundary_type in feature_boundaries:
        if cf2 is None and data is not None:
            cf2, cf1, n = extract_features(data)
        boundary_dist = get_boundary_features(boundary_type, cf2, cf1, n, bypass)
    elif boundary_type in mc_boundaries:
        boundary_dist = get_boundary_mcs(boundary_type, mc_id, mc_pos, distance, bypass, direction)
    elif boundary_type in data_boundaries:
        if cf1 is None and data is not None:
            cf2, cf1, n = extract_features(data)
        center = cf1/n
        boundary_dist = get_boundary_data(boundary_type, data, center, bypass, distance)
    elif boundary_type in fixed_boundaries:
        if boundary_type == "eps":
            boundary_dist = get_boundary_fixed(eps, bypass)
        else:
            raise NotImplementedError
    elif boundary_type == "latest_max":
        if max_dist is not None:
            print(max_dist)
            boundary_dist = max_dist
        elif bypass is None:
            boundary_dist = np.nan
        else:
            raise ValueError
    elif boundary_type == "latest_avg":
        if dist_sum is not None:
            #avg_dist = get_boundary_data("avg_distance", data, bypass, distance)
            #print(avg_dist, dist_sum/n, n)
            boundary_dist = dist_sum/n
        elif bypass is None:
            boundary_dist = np.nan
        else:
            raise ValueError
    else:
        raise NotImplementedError
    center = cf1/n
    print(boundary_dist, ", avg: ", get_boundary_data("avg_distance", data, center, bypass, distance))
    return boundary_dist
