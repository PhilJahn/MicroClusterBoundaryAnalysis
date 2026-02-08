import math

from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

import utils
import numpy as np

# extract information on MCs from batch summary
def process_mcs(summary):
    mc_ids = []
    mc_weights = []
    mc_means = []
    mc_boundaries = []
    mc_extents = []
    mc_max_extents = []
    mc_data_indices = []
    for mc_id, mc in summary.items():
        mc_dict = mc.get_dict()
        if "w" in mc_dict.keys():
            mc_weights.append(mc_dict["w"])
        else:
            mc_weights.append(mc_dict["n"])
        mc_means.append(mc_dict["mean"])
        mc_boundaries.append(mc_dict["boundary"])
        mc_extents.append(mc.get_boundary("weighted_avg_distance"))
        mc_max_extents.append(mc.get_boundary("max_distance"))
        mc_data_indices.append(mc.mc_data_indices)
        mc_ids.append(mc_id)
    return mc_ids, mc_weights, mc_means, mc_boundaries, mc_extents, mc_max_extents, mc_data_indices

# run DenStream Offline phase
def get_connected_mcs(online, summary, min_pts):
    if online == "denstream":
        summary = summary["pmcs"]  # use only PMCs for offline phase for Denstream
    mc_ids, mc_weights, mc_means, mc_boundaries, _, _, _ = process_mcs(summary)
    mc_dists = utils.distance_calc(np.array(mc_means), np.array(mc_means), dist="euclidean")
    boundary_pair = np.array([np.array(mc_boundaries) + mc_boundaries[i] for i in range(len(mc_boundaries))])
    connected = np.where(mc_dists <= boundary_pair, True, False)

    partitions = np.arange(len(mc_ids))  # get connected
    for i in range(len(partitions)):
        dense_i = mc_weights[i] >= min_pts
        for j in range(i):
            if connected[i, j]:
                dense_j = mc_weights[j] >= min_pts
                if partitions[i] != partitions[j]:
                    if dense_i and dense_j:
                        key = min(partitions[i], partitions[j])
                        other_key = max(partitions[i], partitions[j])
                        partitions[np.where(partitions == other_key)[0]] = key
                    elif not dense_i and dense_j:
                        partitions[i] = partitions[j]
                    elif dense_i and not dense_j:
                        partitions[j] = partitions[i]
    for i in range(len(partitions)):
        dense_i = mc_weights[i] >= min_pts
        if not dense_i:
            if partitions[i] == i:  # not assigned to something else
                partitions[i] = -1
    return mc_ids, partitions

# run DBSCAN in offline phase, unused
def run_dbscan_offline(online, summary, epsilon, min_pts):
    if online == "denstream":
        summary = summary["pmcs"]  # use only PMCs for offline phase for Denstream
    mc_ids, mc_weights, mc_means, _, _, _, _ = process_mcs(summary)
    #print(mc_weights)
    dbscan = DBSCAN(eps=epsilon, min_samples=min_pts)
    if len(mc_means) >= min_pts:
        clustering = dbscan.fit_predict(mc_means, sample_weight=mc_weights)
    else:
        clustering = np.ones(len(mc_means)) * -1
    return mc_ids, clustering

# run k-Means in offline phase, unused
def run_kmeans_offline(online, summary, k, seed=42):
    if online == "denstream":
        summary = summary["pmcs"]  # use only PMCs for offline phase for denstream
    mc_ids, mc_weights, mc_means, _, _, _, _ = process_mcs(summary)
    #print(mc_weights)
    kmeans = KMeans(n_clusters=k, random_state=seed)
    if len(mc_means) >= k:
        clustering = kmeans.fit_predict(mc_means, sample_weight=mc_weights)
    else:
        clustering = list(range(len(mc_means)))
    return mc_ids, clustering


# get assignment of samples to MCs
def get_batch_assignment(online, summary, batch_start, batch_end, all_data, runtime_assignments):
    if online == "denstream":
        mcs_ids, mcs_weights, mcs_means, mcs_boundaries, mcs_extents, mcs_max_extents, mcs_data_indices = process_mcs(summary["pmcs"])
        omc_ids, omc_weights, omc_means, omcs_boundaries, omc_extents, omcs_max_extents, omc_data_indices = process_mcs(summary["omcs"])
        mcs_ids.extend(omc_ids)
        mcs_weights.extend(omc_weights)
        mcs_means.extend(omc_means)
        mcs_data_indices.extend(omc_data_indices)
        mcs_boundaries.extend(omcs_boundaries)
        mcs_extents.extend(omc_extents)
        mcs_max_extents.extend(omcs_max_extents)
    else:
        mcs_ids, mcs_weights, mcs_means, mcs_boundaries, mcs_extents, mcs_max_extents, mcs_data_indices = process_mcs(summary)

    batch = all_data[batch_start:batch_end]
    if len(mcs_means) >= 2:
        nn = NearestNeighbors(n_neighbors=2).fit(mcs_means)
    elif len(mcs_means) == 1:
        nn = NearestNeighbors(n_neighbors=1).fit(mcs_means)
    else:
        store = {"dists": [np.nan]*len(batch), "includeds": [False]*len(batch), "withins": [False]*len(batch), "outsides": [np.nan]*len(batch), "originals": [False]*len(batch),
                 "assignments": np.arange(-1, -1*len(batch)-1, -1), "mc_extents": {}, "mc_max_extents": {},
                 "mc_boundaries": {}, "mc_counts": {}, "mc_weights": {},
                 "mc_split_indices": {}}
        return store


    dists, neighbors = nn.kneighbors(batch, return_distance=True)

    included = []
    original = []
    withins = []
    outsides = []
    assignments = []

    mc_extents = {}
    mc_max_extents = {}
    mc_boundaries = {}
    mc_counts = {}
    mc_weights = {}
    mc_split_indices = {}

    used_mcs, counts = np.unique(neighbors[:,0], return_counts=True)

    for j in range(len(used_mcs)):
        closest_mc = used_mcs[j]
        closest_mc_id = mcs_ids[closest_mc]


        mc_extents[closest_mc_id] = mcs_extents[closest_mc]
        mc_max_extents[closest_mc_id] = mcs_max_extents[closest_mc]
        mc_boundaries[closest_mc_id] = mcs_boundaries[closest_mc]
        mc_counts[closest_mc_id] = counts[j]
        mc_weights[closest_mc_id] = mcs_weights[closest_mc]

        mc_data_indices = mcs_data_indices[used_mcs[j]]
        mc_data = all_data[mc_data_indices]

        within_data_dist = utils.distance_calc(mc_data, mc_data, "euclidean")
        if len(mc_data_indices) < 1:
            split_index = 0
        else:
            range_data = np.max(within_data_dist)
            data_mean = np.mean(mc_data, axis=0)
            data_dist = utils.distance_calc(data_mean, np.array(mc_data), dist="euclidean")
            mean_data_dist = np.mean(data_dist)
            mean_data_std = np.std(data_dist)
            if mean_data_dist > 0:
                split_index = 1 - math.e ** (-1 * (mean_data_std / mean_data_dist) * range_data)
            else:
                split_index = 0
        mc_split_indices[closest_mc_id] = split_index


    for i in range(len(batch)):

        pos = batch_start + i

        closest_mc = neighbors[i][0]
        closest_mc_id = mcs_ids[closest_mc]

        assignments.append(closest_mc_id)

        original_assignment = runtime_assignments[pos]
        if original_assignment != closest_mc_id:
            if original_assignment in mcs_ids:
                original.append(False)
                included.append(False)
            else:
                original.append(None)
                included.append(False)
        else:
            original.append(True)
            included.append(pos in mcs_data_indices[closest_mc])

        boundary = mcs_boundaries[closest_mc]
        if boundary == 0 and dists[i][0] < 0.0001:
            withins.append(np.all(np.allclose(batch[i]-mcs_means[closest_mc], np.zeros(len(batch[i])))))
        else:
            withins.append(boundary >= dists[i][0])
        outsides.append(max(0, dists[i][0]-boundary))

    store = {"dists": dists, "includeds": included, "withins": withins, "outsides": outsides, "originals": original,
             "assignments": assignments, "mc_extents": mc_extents, "mc_max_extents": mc_max_extents,
             "mc_boundaries": mc_boundaries, "mc_counts": mc_counts, "mc_weights": mc_weights,
             "mc_split_indices": mc_split_indices}
    return store

# turns MC assignments into cluster assignment
def get_clustering_assignment(assignments, clustering_dict):
    clustering_batch = []
    noise_id = -1
    for assignment in assignments:
        if assignment in clustering_dict.keys():
            clustering_batch.append(clustering_dict[assignment])
        else:
            clustering_batch.append(noise_id)
            noise_id -= 1
    return clustering_batch


# if __name__ == "__main__":
#     stream, labels = load_data("complex9")  # [[0],[1],[3],[7],[8],[9]]
#     stream = stream * 100
#     print(np.max(stream), np.min(stream))
#     method = "clustream"
#
#     denstream = DenStream(init_num=100, epsilon=16, boundary_type="normed_deviation")
#     denstream.learn(stream[:1000], list(range(1000)))
#     summary = denstream.get_summary()
#     print(summary)
#     store = get_batch_assignment(method, summary, 0, 1000,)
