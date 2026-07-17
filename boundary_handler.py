import numpy as np
from matplotlib import pyplot as plt
import matplotlib.patches as ptc
import utils
from datahandler import load_data

# mean of data
def get_true_mean(X):
    return np.mean(X, axis=0)

# standard deviation of data
def get_true_std(X):
    return np.std(X, axis=0)

# distance to sample
def get_true_distance(X, center, dist="euclidean"):
    return utils.distance_calc(center, X, dist)

# ADB but no weights
def get_unweighted_avg_distance(X, center, dist="euclidean"):
    return np.mean(get_true_distance(X, center, dist))

# ADB
def get_weighted_avg_distance(X, center, weights, dist="euclidean"):
    return np.average(get_true_distance(X, center, dist), weights=weights)

# MDB
def get_true_max_distance(X, center, dist="euclidean"):
    return np.max(get_true_distance(X, center, dist))

# IADB
def get_inc_average_distance(data, dist="euclidean"):
    dist_sum = 0
    cur_cf1 = np.array(data[0])
    num = 1
    #print(dist_sum / num, 0)
    for i in range(1,len(data)):
        datai = np.array(data[i])
        cur_center = cur_cf1 / num
        dist_sum += utils.distance_calc(cur_center, datai, dist=dist)
        num += 1
        cur_cf1 += datai
        #cur_center2 = cur_cf1 / num
        #print(dist_sum/num, get_unweighted_avg_distance(data[:i+1], cur_center2))
    return dist_sum/num

# IADB alt.
def get_inc_average_distance_post(data, dist="euclidean"):
    dist_sum = 0
    cur_cf1 = np.array(data[0])
    num = 1
    #print(dist_sum / num, 0)
    for i in range(1,len(data)):
        datai = np.array(data[i])
        num += 1
        cur_cf1 += datai
        cur_center = cur_cf1 / num
        dist_sum += utils.distance_calc(cur_center, datai, dist=dist)
        #cur_center2 = cur_cf1 / num
        #print(dist_sum/num, get_unweighted_avg_distance(data[:i+1], cur_center2))
    return dist_sum/num

# IMDB alt.
def get_inc_max_distance(data, dist="euclidean"):
    max_dist = 0
    cur_cf1 = np.array(data[0])
    num = 1
    for i in range(1,len(data)):
        datai = np.array(data[i])
        cur_center = cur_cf1 / num
        max_dist = max(max_dist, utils.distance_calc(cur_center, datai, dist=dist))
        num += 1
        cur_cf1 += datai
        #print(max_dist, max_dist2, get_true_max_distance(data[:i+1], cur_center2))
    return max_dist

# IMDB
def get_inc_max_distance_post(data, dist="euclidean"):
    max_dist = 0
    cur_cf1 = np.array(data[0])
    num = 1
    for i in range(1,len(data)):
        datai = np.array(data[i])
        num += 1
        cur_cf1 += datai
        cur_center = cur_cf1 / num
        max_dist = max(max_dist, utils.distance_calc(cur_center, datai, dist=dist))
        #print(max_dist, max_dist2, get_true_max_distance(data[:i+1], cur_center2))
    return max_dist

# WUB
def get_weight_update_boundary(data, init, growth, dist="euclidean"):
    cur_cf1 = np.array(data[0])
    num = 1
    cur_bound = init
    #print(dist_sum / num, 0)
    for i in range(1,len(data)):
        datai = np.array(data[i])
        num += 1
        cur_cf1 += datai
        cur_center = cur_cf1 / num
        dist_val = utils.distance_calc(cur_center, datai, dist=dist)
        prev_bound  = cur_bound
        cur_bound = max(growth, cur_bound + (((2 * dist_val / cur_bound) - 1) * growth))
        print(prev_bound, cur_bound, prev_bound-cur_bound)
    return cur_bound

# extract features from data
def extract_features(X):
    n = len(X)
    cf2 = np.zeros(len(X[0]))
    cf1 = np.zeros(len(X[0]))
    for d in range(len(X[0])):
        cf2[d] = np.sum(X[:, d] ** 2)
        cf1[d] = np.sum(X[:, d])
    return cf2, cf1, n

# Cleanup for numeric instability
def clean_up_instability(vector, atol=1e-08):
    #https://stackoverflow.com/questions/14419290/set-very-low-values-to-zero-in-numpy
    vector[np.abs(vector) < atol] = 0
    return vector

# Post-Average
def get_average_deviation(cf2, cf1, n):
    deviation = clean_up_instability((cf2 / n - (cf1 / n) ** 2)) ** 0.5
    average_deviation = np.mean(deviation)
    return average_deviation

# Post-Max
def get_max_deviation(cf2, cf1, n):
    deviation = clean_up_instability((cf2 / n - (cf1 / n) ** 2)) ** 0.5
    max_deviation = np.max(deviation)
    return max_deviation

# Post-Norm
def get_normed_deviation(cf2, cf1, n):
    normed_deviation = (np.sum(clean_up_instability((cf2 / n - (cf1 / n) ** 2)))) ** 0.5
    return normed_deviation

# Post-dNorm
def get_rootd_normed_deviation(cf2, cf1, n):
    normed_deviation = (np.sum(clean_up_instability((cf2 / n - (cf1 / n) ** 2)) / len(cf2))) ** 0.5
    return normed_deviation

# Pre-Norm
def get_normed_feature_boundary(cf2, cf1, n):
    boundary = get_squared_normed_feature_boundary(cf2, cf1, n) ** 0.5
    return boundary

# non-root Pre-Norm
def get_squared_normed_feature_boundary(cf2, cf1, n, atol=1e-08):
    cf2_norm = np.sum(cf2 ** 2) ** 0.5
    cf1_norm = np.sum(cf1 ** 2) ** 0.5
    boundary = cf2_norm / n - (cf1_norm / n) ** 2
    if abs(boundary) < atol:
        return 0
    else:
        return boundary

# Pre-Sum
def get_summed_feature_boundary(cf2, cf1, n):
    boundary = get_squared_summed_feature_boundary(cf2, cf1, n) ** 0.5
    return boundary


# non-root Pre-Sum
def get_squared_summed_feature_boundary(cf2, cf1, n, atol=1e-08):
    boundary = (np.sum(cf2) / n - (np.sum(cf1) / n) ** 2)
    if abs(boundary) < atol:
        return 0
    else:
        return boundary

# Post- and Pre-aggregation Methods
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

# micro-cluster distribution-based boundaries
def get_boundary_mcs(boundary_type, own_pos, mc_id, mc_pos, distance, bypass, direction):
    if mc_id is None or mc_pos is None:
        if bypass:
            return np.nan
        else:
            raise ValueError
    #print(mc_pos)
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
        distances = utils.distance_calc(own_pos, np.array(other_pos), distance)
        return min(distances)
    elif boundary_type == "half_closest_mc":
        if len(other_pos) < 1:
            if direction == "inclusive": # if inclusion, nothing gets included
                return 0
            else:
                return np.inf # if expansive, already too large
        distances = utils.distance_calc(own_pos, np.array(other_pos), distance)
        return min(distances)/2.0
    else:
        raise NotImplementedError

# data-based boundaries
def get_boundary_data(boundary_type, data, center, weights, bypass, distance):
    if data is None:
        if bypass:
            return np.nan
        else:
            raise ValueError
    if boundary_type == "max_distance":
        return get_true_max_distance(data, center, distance)
    elif boundary_type == "unweighted_avg_distance":
        return get_unweighted_avg_distance(data, center, distance)
    elif boundary_type == "weighted_avg_distance":
        return get_weighted_avg_distance(data, center, weights, distance)

# Fixed Value, defaults to epsilon
def get_boundary_fixed(value, bypass):
    if value is None:
        if bypass:
            return np.nan
        else:
            raise ValueError
    else:
        return value


def get_boundary(boundary_type, direction, mc_id=None, data=None, cf2=None, cf1=None, n=None, mc_pos=None, eps=None,
                 weights=None, dist_sum =None, max_dist=None, weight_update=None , bypass=False, distance="euclidean"):
    feature_boundaries = ["average_deviation", "max_deviation", "normed_deviation", "rootd_normed_deviation",
                          "normed_features", "squared_normed_features", "summed_feature", "squared_summed_feature"]
    mc_boundaries = ["closest_mc", "half_closest_mc"]
    data_boundaries = ["max_distance", "unweighted_avg_distance", "weighted_avg_distance"]
    fixed_boundaries = ["eps"]


    boundary_dist = None
    if boundary_type in feature_boundaries:
        if cf2 is None and data is not None:
            cf2, cf1, n = extract_features(data)
        boundary_dist = get_boundary_features(boundary_type, cf2, cf1, n, bypass)
    elif boundary_type in mc_boundaries:
        if cf1 is None and data is not None:
            cf2, cf1, n = extract_features(data)
        center = cf1/n
        boundary_dist = get_boundary_mcs(boundary_type, center, mc_id, mc_pos, distance, bypass, direction)
    elif boundary_type in data_boundaries:
        if cf1 is None and data is not None:
            cf2, cf1, n = extract_features(data)
        center = cf1/n
        boundary_dist = get_boundary_data(boundary_type, data, center, weights, bypass, distance)
    elif boundary_type in fixed_boundaries:
        if boundary_type == "eps":
            boundary_dist = get_boundary_fixed(eps, bypass)
        else:
            raise NotImplementedError
    elif boundary_type == "latest_max" or boundary_type == "latest_max_post":
        if max_dist is not None:
            #print(max_dist)
            boundary_dist = max_dist
        elif bypass is None and bypass:
            boundary_dist = np.nan
        else:
            raise ValueError
    elif boundary_type == "latest_avg" or boundary_type == "latest_avg_post":
        if dist_sum is not None:
            #avg_dist = get_boundary_data("avg_distance", data, bypass, distance)
            #print(avg_dist, dist_sum/n, n)
            boundary_dist = dist_sum/n
        elif bypass is None and bypass:
            boundary_dist = np.nan
        else:
            raise ValueError
    elif boundary_type == "last_10_avg" or boundary_type == "last_10_max":
        if data is None:
            if bypass:
                return np.nan
            else:
                raise ValueError
        if cf1 is None and data is not None:
            cf2, cf1, n = extract_features(data)
        center = cf1/n
        if boundary_type == "last_10_max":
            if len(data) <= 10:
                return get_true_max_distance(data, center, distance)
            else:
                return get_true_max_distance(data[-10:], center, distance)
        elif boundary_type == "last_10_avg":
            if len(data) <= 10:
                return get_weighted_avg_distance(data, center, weights, distance)
            else:
                return get_weighted_avg_distance(data[-10:], center, weights[-10:], distance)
    elif boundary_type == "update_weight" or boundary_type == "update_weight_min":
        if weight_update is None:
            if bypass:
                return np.nan
            else:
                raise ValueError
        else:
            return weight_update
    else:
        raise NotImplementedError

    #if cf2 is None and data is not None:
    #    cf2, cf1, n = extract_features(data)
    #if boundary_type == "latest_avg":
    #    center = cf1/n
    #    print(boundary_type, boundary_dist, ", avg:", get_boundary_data("weighted_avg_distance", data, center, weights, bypass, distance), ", inc:", get_inc_average_distance(data))
    return boundary_dist
