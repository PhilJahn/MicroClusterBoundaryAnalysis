import numpy as np

import utils

def get_true_mean(X):
    return np.mean(X, axis=0)

def get_true_std(X):
    return np.std(X, axis=0)

def get_true_distance(X, dist="euclidean"):
    return utils.distance_calc(get_true_mean(X), X, dist)

def get_true_avg_distance(X, dist="euclidean"):
    return np.mean(get_true_distance(X, dist))

def get_true_max_distance(X, dist="euclidean"):
    return np.max(get_true_distance(X, dist))

def extract_features(X):
    n = len(X)
    ss = np.zeros(len(X[0]))
    ls = np.zeros(len(X[0]))
    for d in range(len(X[0])):
        ss[d] = np.sum(X[:,d]**2)
        ls[d] = np.sum(X[:,d])
    return ss, ls, n

def get_average_deviation(X):
    ss, ls, n = extract_features(X)
    deviation = (ss/n - (ls/n)**2)**0.5
    average_deviation = np.mean(deviation)
    return average_deviation

def get_max_deviation(X):
    ss, ls, n = extract_features(X)
    deviation = (ss/n - (ls/n)**2)**0.5
    average_deviation = np.max(deviation)
    return average_deviation

def get_normed_deviation(X):
    ss, ls, n = extract_features(X)
    normed_deviation = (np.sum(ss/n - (ls/n)**2))**0.5
    return normed_deviation

def get_rootd_normed_deviation(X):
    ss, ls, n = extract_features(X)
    normed_deviation = (np.sum(ss/n - (ls/n)**2)/len(ss))**0.5
    return normed_deviation

def get_normed_feature_boundary(X):
    ss, ls, n = extract_features(X)
    ss_norm = np.sum(ss**2)**0.5
    ls_norm = np.sum(ls**2)**0.5
    boundary = (ss_norm/n - (ls_norm/n)**2)**0.5
    return boundary

def get_squared_normed_feature_boundary(X):
    ss, ls, n = extract_features(X)
    ss_norm = np.sum(ss**2)**0.5
    ls_norm = np.sum(ls**2)**0.5
    boundary = ss_norm/n - (ls_norm/n)**2
    return boundary

def get_summed_feature_boundary(X):
    ss, ls, n = extract_features(X)
    boundary = (np.sum(ss)/n - (np.sum(ls)/n)**2)**0.5
    return boundary

def get_squared_summed_feature_boundary(X):
    ss, ls, n = extract_features(X)
    boundary = (np.sum(ss)/n - (np.sum(ls)/n)**2)
    return boundary

if __name__ == "__main__":
    X = np.array([[18,5], [6, 18], [5, 9]])
    print(get_average_deviation(X))
    print(get_max_deviation(X))
    print(get_normed_deviation(X))
    print(get_rootd_normed_deviation(X))
    print(get_normed_feature_boundary(X))
    print(get_squared_normed_feature_boundary(X))
    print(get_summed_feature_boundary(X))
    print(get_squared_summed_feature_boundary(X))
