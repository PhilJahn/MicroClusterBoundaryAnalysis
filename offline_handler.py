import copy

from matplotlib import pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import accuracy_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

import utils
from clustream import CluStream
from datahandler import load_data
import numpy as np

from denstream import DenStream


def process_mcs(summary):
    mc_ids = []
    mc_weights = []
    mc_means = []
    mc_boundaries = []
    mc_data = []
    for mc_id, mc in summary.items():
        mc_dict = mc.get_dict()
        if "w" in mc_dict.keys():
            mc_weights.append(mc_dict["w"])
        else:
            mc_weights.append(mc_dict["n"])
        mc_means.append(mc_dict["mean"])
        mc_boundaries.append(mc_dict["boundary"])
        mc_data.append(mc.mc_data)
        mc_ids.append(mc_id)
    return mc_ids, mc_weights, mc_means, mc_boundaries, mc_data



def get_connected_mcs(online, summary, min_pts):
    if online == "denstream":
        summary = summary["pmcs"] # use only PMCs for offline phase for Denstream
    mc_ids, mc_weights, mc_means, mc_boundaries, _ = process_mcs(summary)
    mc_dists = utils.distance_calc(np.array(mc_means), np.array(mc_means), dist="euclidean")
    #print(mc_boundaries)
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
    return mc_ids, partitions

def run_dbscan_offline(online, summary, epsilon, min_pts):
    if online == "denstream":
        summary = summary["pmcs"] # use only PMCs for offline phase for Denstream
    mc_ids, mc_weights, mc_means, _, _ = process_mcs(summary)
    #print(mc_weights)
    dbscan = DBSCAN(eps=epsilon, min_samples=min_pts)
    clustering = dbscan.fit_predict(mc_means, sample_weight=mc_weights)
    return mc_ids, clustering

def run_kmeans_offline(online, summary, k, seed=42):
    if online == "denstream":
        summary = summary["pmcs"] # use only PMCs for offline phase for denstream
    mc_ids, mc_weights, mc_means, _, _ = process_mcs(summary)
    #print(mc_weights)
    kmeans = KMeans(n_clusters=k, random_state=seed)
    clustering = kmeans.fit_predict(mc_means, sample_weight=mc_weights)
    return mc_ids, clustering

def get_batch_assignment(online, summary, batch):
    if online == "denstream":
        mc_ids, mc_weights, mc_means, mc_boundary, mc_data = process_mcs(summary["pmcs"])
        omc_ids, omc_weights, omc_means, omc_boundary, omc_data = process_mcs(summary["omcs"])
        mc_ids.extend(omc_ids)
        mc_weights.extend(omc_weights)
        mc_means.extend(omc_means)
        mc_data.extend(omc_data)
        mc_boundary.extend(omc_boundary)
    else:
        mc_ids, mc_weights, mc_means, mc_boundary, mc_data = process_mcs(summary)

    nn = NearestNeighbors(n_neighbors=2).fit(mc_means)

    dists, neighbors = nn.kneighbors(batch, return_distance=True)
    assignment = []
    withins = []
    assigned = []
    max_dist = {}
    max_dist_data = {}
    dist_sum = {}
    count = {}
    avg_dist_data = {}
    boundaries = {}
    for i in range(len(batch)):
        neighbor = neighbors[i][0]
        neighbor_id = mc_ids[neighbor]
        assignment.append(mc_ids[neighbor])
        is_included = False
        for mc_dat in mc_data[neighbor]:
            if not is_included:
                #print(mc_dat, batch[i])
                if np.allclose(mc_dat, batch[i]):
                    is_included = True
                    if neighbor_id in max_dist.keys():
                        max_dist[neighbor_id] = max(max_dist[neighbor_id], np.min(dists[i]))
                        dist_sum[neighbor_id] += np.min(dists[i])
                        count[neighbor_id] += 1
                    else:
                        max_dist[neighbor_id] = np.min(dists[i])
                        dist_sum[neighbor_id] = np.min(dists[i])
                        count[neighbor_id] = 1
                        data_dists = utils.distance_calc(np.array(mc_data[neighbor]), np.array(mc_means[neighbor]), "euclidean")
                        max_dist_data[neighbor_id] = np.max(data_dists)
                        avg_dist_data[neighbor_id] = np.mean(data_dists)
                        boundaries[neighbor_id] = mc_boundary[neighbor]
        assigned.append(is_included)
        within = np.min(dists[i]) <= mc_boundary[neighbor]

        #print(dists[i][0], mc_boundary[neighbor], within)
        withins.append(within)
    avg_dist = {}
    for mc in dist_sum.keys():
        avg_dist[mc] = dist_sum[mc] / count[mc]

    return assignment, withins, assigned, dists, boundaries, max_dist, max_dist_data, avg_dist, avg_dist_data, count



def get_clustering_assignment(assignments, clustering_dict):
    clustering_batch = []
    for assignment in assignments:
        if assignment in clustering_dict.keys():
            clustering_batch.append(clustering_dict[assignment])
        else:
            clustering_batch.append(-1)
    return clustering_batch

if __name__ == "__main__":
    stream, labels = load_data("complex9")  # [[0],[1],[3],[7],[8],[9]]
    stream = stream * 100
    print(np.max(stream), np.min(stream))
    method = "clustream"

    if method == "clustream":
        clustream = CluStream(max_mc=100, init_num=200, verbose=False, boundary_type="normed_deviation")
        clustream.learn(stream[:1000], list(range(1000)))
        summary = clustream.get_summary()
    elif method == "denstream":
        denstream = DenStream(init_num=100, epsilon=16, boundary_type="normed_deviation")
        denstream.learn(stream[:1000], list(range(1000)))
        summary = denstream.get_summary()
    print(summary)
    assignments, withins, assigned, dists, boundaries, max_dist, max_dist_data, avg_dist, avg_dist_data, count = get_batch_assignment(method, summary, stream[:1000])
    #print(withins)
    #print(assigned)

    mc_ids, clustering = run_dbscan_offline(method, summary, epsilon=8, min_pts=10)
    print(clustering)
    clustering_dict = dict(zip(mc_ids, clustering))
    batch_clustering = []
    for assignment in assignments:
        if assignment in clustering_dict.keys():
            batch_clustering.append(clustering_dict[assignment])
        else:
            batch_clustering.append(-1)
    print(adjusted_rand_score(batch_clustering, labels[:1000]))

    plt.figure(figsize=(8, 8))
    plt.scatter(x=np.array(stream)[:1000][:,0], y=np.array(stream)[:1000][:,1], c=batch_clustering, s=10,cmap=plt.get_cmap("jet"))
    plt.show()
    plt.close()

    mc_ids2, clustering2 = run_kmeans_offline(method, summary, len(np.unique(labels)))
    print(clustering2)
    clustering2_dict = dict(zip(mc_ids2, clustering2))
    batch_clustering2 = []
    for assignment in assignments:
        if assignment in clustering2_dict.keys():
            batch_clustering2.append(clustering2_dict[assignment])
        else:
            batch_clustering2.append(-1)
    print(adjusted_rand_score(batch_clustering2, labels[:1000]))

    plt.figure(figsize=(8, 8))
    plt.scatter(x=np.array(stream)[:1000][:, 0], y=np.array(stream)[:1000][:, 1], c=batch_clustering2, s=10, cmap=plt.get_cmap("jet"))
    plt.show()
    plt.close()

    mc_ids3, clustering3 = get_connected_mcs(method, summary, 10)
    print(clustering3)
    clustering3_dict = dict(zip(mc_ids3, clustering3))
    batch_clustering3 = []
    for assignment in assignments:
        if assignment in clustering3_dict.keys():
            batch_clustering3.append(clustering3_dict[assignment])
        else:
            batch_clustering3.append(-1)
    print(adjusted_rand_score(batch_clustering3, labels[:1000]))

    plt.figure(figsize=(8, 8))
    plt.scatter(x=np.array(stream)[:1000][:, 0], y=np.array(stream)[:1000][:, 1], c=batch_clustering3, s=10,
                cmap=plt.get_cmap("jet"))
    plt.show()
    plt.close()





