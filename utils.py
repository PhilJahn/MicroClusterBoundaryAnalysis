from pprint import pprint

import numpy as np
import itertools
import ast
import copy

from fastdist import fastdist
from sklearn.metrics import pairwise_distances

def get_noise_labels(labels):
    labels = copy.deepcopy(labels)
    min_label = -1
    for i in np.where(labels == -1)[0]:
        min_label -= 1
        labels[i] = min_label

    return labels

def get_data_properties(data_points, labels):
    d = len(data_points[0])
    all_lb = np.unique(labels)
    gt_cls = np.where(all_lb >= 0)[0]
    gt_cls_num = max(1,len(gt_cls))
    return d, gt_cls_num

def distance_calc(pos1, pos2, dist):

    # if dist == "euclidean":
    #     if len(pos1.shape) == 1 or len(pos2.shape) == 1:
    #         if pos1.shape[0] * pos2.shape[0] < 250000: # numpy is faster for smaller datasets
    #             return np.sqrt(np.sum(np.square(pos1 - pos2), axis=-1))
    #         else:
    #             if len(pos1.shape) == 1 and len(pos2.shape) == 1:
    #                 return pairwise_distances(pos1.reshape(1, -1), pos2.reshape(1, -1), dist)[0][0]
    #             elif len(pos1.shape) == 1:
    #                 return pairwise_distances(pos1.reshape(1, -1), pos2, dist)[0]
    #             elif len(pos2.shape) == 1:
    #                 return pairwise_distances(pos1, pos2.reshape(1, -1), dist).flatten()
    #     else:
    #         if pos1.shape[0] * pos1.shape[1] * pos2.shape[0] < 250000:  # numpy is faster for smaller datasets
    #             return np.sqrt(np.sum(np.square(pos1[:, None, :] - pos2[None, :, :]), axis=-1))
    #         else:
    #             return pairwise_distances(pos1, pos2, dist)
    if dist == "euclidean":
        if len(pos1.shape) == 1 and len(pos2.shape) == 1:
            return fastdist.euclidean(pos1, pos2)
        elif len(pos1.shape) == 1:
            return fastdist.vector_to_matrix_distance(pos1, pos2, fastdist.euclidean, "euclidean")
        elif len(pos2.shape) == 1:
            return fastdist.vector_to_matrix_distance(pos2, pos1, fastdist.euclidean, "euclidean")
        else:
            return fastdist.matrix_to_matrix_distance(pos1, pos2, fastdist.euclidean, "euclidean")
    else:
        if len(pos1.shape) == 1 and len(pos2.shape) == 1:
            return pairwise_distances(pos1.reshape(1, -1), pos2.reshape(1, -1), dist)[0][0]
        elif len(pos1.shape) == 1:
            return pairwise_distances(pos1.reshape(1, -1), pos2, dist)[0]
        elif len(pos2.shape) == 1:
            return pairwise_distances(pos1, pos2.reshape(1, -1), dist).flatten()
        else:
            return pairwise_distances(pos1, pos2, dist)