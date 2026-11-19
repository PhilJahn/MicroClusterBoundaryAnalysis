import argparse
import os

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, davies_bouldin_score, \
    adjusted_mutual_info_score
from sklearn.preprocessing import label_binarize

import utils
from datahandler import load_data
from metrics.TSindex import tempsil
from metrics.cmm import get_cmm
from clustpy.metrics import unsupervised_clustering_accuracy, purity

def get_connected_mcs(mc_ids, mc_weights, mc_means, mc_boundaries, min_pts):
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
    noise_label = -1
    for i in range(len(partitions)):
        dense_i = mc_weights[i] >= min_pts
        if not dense_i:
            if partitions[i] == i:  # not assigned to something else
                partitions[i] = noise_label
                noise_label = noise_label - 1
    #print(partitions)
    return dict(zip(mc_ids, partitions))


def load_mcs(name, args):
    batch_id = args.batch_id
    mcs_dict = np.load(f"batch_files/{name}/mcs_{name}_{batch_id}.npy", allow_pickle=True).item()
    return mcs_dict


def load_assignments(name, args):
    batch_id = args.batch_id
    assignments = np.load(f"batch_files/{name}/assignments_{name}_{batch_id}.npy")
    return assignments

def load_online_assignments(name, args):
    #summary = load_mcs(args)
    batch_id = args.batch_id
    online_assignments = np.load(f"batch_files/{name}/online_assignments_{name}_{batch_id}.npy")

    # if args.online == "clustream":
    #     relabel_function = {}
    #
    #     for online_label in np.unique(online_assignments):
    #         found = False
    #         for mc_new in summary.values():
    #             if online_label in mc_new["mc_history"]:
    #                 relabel_function[online_label] = mc_new.mc_id
    #                 found = True
    #                 break
    #         if not found:
    #             relabel_function[online_label] = online_label
    #     # print(np.unique(online_assignments))
    #     online_assignments = [relabel_function[online_label] for online_label in online_assignments]
    #     # print(np.unique(online_assignments))

    return online_assignments

def load_operations(name, args):
    batch_id = args.batch_id
    operations = np.load(f"batch_files/{name}/opctr_{name}_{batch_id}.npy", allow_pickle=True).item()
    return operations



def run_batch_evaluation(args):

    data, labels = load_data(args.ds)
    batch_start = args.batch * args.batch_id
    batch_end = min(args.batch * (args.batch_id + 1), len(data))
    data_batch = data[batch_start:batch_end]
    labels_batch = labels[batch_start:batch_end]

    if args.online == "denstream":
        name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_i{args.init_size}_e{args.eps}_m{args.mu}"
    elif args.online == "clustream":
        name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_q{args.max_mc}_m{args.mbf}_e{args.eps}_d{args.delta}"
    else:
        raise NotImplementedError

    mcs_dict = load_mcs(name, args)
    #print(mcs_dict)

    batch_result_dict = {}

    if args.processing == "online":
        clusters_batch = load_online_assignments(name, args)
        operations = load_operations(name, args)
        if operations["new"] + operations["insert"] > 0:
            batch_result_dict["insert_ratio"] = operations["insert"] / operations["all"]
            if operations["insert"] > 0:
                batch_result_dict["one_insert_ratio"] = operations["insert_one"] / operations["insert"]
            else:
                batch_result_dict["one_insert_ratio"] = np.nan
            if operations["new"] > 0:
                batch_result_dict["merge_ratio"] = operations["merge"] / operations["new"]
            else:
                batch_result_dict["merge_ratio"] = np.nan
        else:
            batch_result_dict["insert_ratio"] = np.nan
            batch_result_dict["one_insert_ratio"] = np.nan
            batch_result_dict["merge_ratio"] = np.nan



        avg_diffs = []
        non_one_avg_diffs = []
        non_one_avg_diff_scores = []
        non_one_avg_abs_diff_scores = []
        non_one_avg_max_diff_scores = []
        non_one_avg_max_abs_diff_scores = []
        #
        for mc_id, mc in mcs_dict.items():
            avg_diffs.append(abs(mc["avg_diff"]))

            if mc["count"] > 1:
                non_one_avg_diffs.append(abs(mc["avg_diff"]))
                if abs(mc["avg_extent"]) > 0 or abs(mc["boundary"]) > 0:
                    non_one_avg_diff_scores.append(mc["avg_diff"] / (mc["boundary"] + mc["avg_extent"]) * -1)
                    non_one_avg_abs_diff_scores.append(abs(mc["avg_diff"]) / (mc["boundary"] + mc["avg_extent"]))
                    non_one_avg_max_diff_scores.append(mc["avg_diff"] / max(mc["boundary"], mc["avg_extent"]) * -1)
                    non_one_avg_max_abs_diff_scores.append(abs(mc["avg_diff"]) / max(mc["boundary"], mc["avg_extent"]))


        #
        batch_result_dict["batch_mean_avg_difference"] = float(np.mean(avg_diffs))
        batch_result_dict["batch_std_avg_difference"] = float(np.std(avg_diffs))
        batch_result_dict["batch_median_avg_difference"] = float(np.median(avg_diffs))
        batch_result_dict["batch_mean_non_one_avg_difference"] = float(np.mean(non_one_avg_diffs))
        batch_result_dict["batch_std_non_one_avg_difference"] = float(np.std(non_one_avg_diffs))
        batch_result_dict["batch_median_non_one_avg_difference"] = float(np.median(non_one_avg_diffs))
        batch_result_dict["batch_mean_non_one_avg_score"] = float(np.mean(non_one_avg_diff_scores))
        batch_result_dict["batch_std_non_one_avg_score"] = float(np.std(non_one_avg_diff_scores))
        batch_result_dict["batch_median_non_one_avg_score"] = float(np.median(non_one_avg_diff_scores))
        batch_result_dict["batch_mean_non_one_avg_abs_score"] = float(np.mean(non_one_avg_abs_diff_scores))
        batch_result_dict["batch_std_non_one_avg_abs_score"] = float(np.std(non_one_avg_abs_diff_scores))
        batch_result_dict["batch_median_non_one_avg_abs_score"] = float(np.median(non_one_avg_abs_diff_scores))


        batch_result_dict["batch_mean_non_one_avg_max_score"] = float(np.mean(non_one_avg_max_diff_scores))
        batch_result_dict["batch_std_non_one_avg_max_score"] = float(np.std(non_one_avg_max_diff_scores))
        batch_result_dict["batch_median_non_one_avg_max_score"] = float(np.median(non_one_avg_max_diff_scores))

        batch_result_dict["batch_mean_non_one_avg_max_abs_score"] = float(np.mean(non_one_avg_max_abs_diff_scores))
        batch_result_dict["batch_std_non_one_avg_max_abs_score"] = float(np.std(non_one_avg_max_abs_diff_scores))
        batch_result_dict["batch_median_non_one_avg_max_abs_score"] = float(np.median(non_one_avg_max_abs_diff_scores))

        # batch_result_dict["mean_max_difference"] = float(np.mean(max_diffs))
        # batch_result_dict["std_max_difference"] = float(np.std(max_diffs))
        #
        # batch_result_dict["mean_nonone_avg_difference"] = float(np.mean(nonone_avg_diffs))
        # batch_result_dict["std_nonone_avg_difference"] = float(np.std(nonone_avg_diffs))
        # batch_result_dict["mean_nonone_max_difference"] = float(np.mean(nonone_max_diffs))
        # batch_result_dict["std_nonone_max_difference"] = float(np.std(nonone_max_diffs))
        #
        # batch_result_dict["mean_nonone_avg_difference_ratio"] = float(np.mean(nonone_ratio_avg_diffs))
        # batch_result_dict["std_nonone_avg_difference_ratio"] = float(np.std(nonone_ratio_avg_diffs))
        # batch_result_dict["mean_nonone_max_difference_ratio"] = float(np.mean(nonone_ratio_max_diffs))
        # batch_result_dict["std_nonone_max_difference_ratio"] = float(np.std(nonone_ratio_max_diffs))
    elif args.processing == "assignment":
        clusters_batch = load_assignments(name, args)
    elif args.processing == "offline":
        assignments = load_online_assignments(name, args)
        mc_ids = np.array([mc_dict["mc_id"] for mc_dict in mcs_dict.values()])
        mc_means = np.array([mc_dict["mean"] for mc_dict in mcs_dict.values()])
        mc_boundaries = np.array([mc_dict["boundary"] for mc_dict in mcs_dict.values()])
        if args.online == "denstream":
            mc_type = np.array([mc_dict["mc_type"] for mc_dict in mcs_dict.values()])
            mc_weights = np.array([mc_dict["w"] for mc_dict in mcs_dict.values()])
            pmc_indices = np.where(mc_type == "pmc")[0]

            mc_ids = mc_ids[pmc_indices]
            mc_means = mc_means[pmc_indices]
            mc_boundaries = mc_boundaries[pmc_indices]
            mc_weights = mc_weights[pmc_indices]

        elif args.online == "clustream":
            mc_weights = np.array([mc_dict["n"] for mc_dict in mcs_dict.values()])
        else:
            raise NotImplementedError
        #print(mc_ids, mc_weights)
        if len(mc_ids) > 0:
            offline_mapping = get_connected_mcs(mc_ids, mc_weights, mc_means, mc_boundaries, args.mu)
            #print(offline_mapping)
            noise_id = min(np.min(list(offline_mapping.values())) - 1, -1)
            for mc_id in np.unique(assignments):
                if mc_id not in offline_mapping.keys():
                    offline_mapping[mc_id] = noise_id
                    noise_id -= 1
            #print(offline_mapping)
            clusters_batch = [offline_mapping[a] for a in assignments]
        else:
            clusters_batch = assignments
    else:
        raise NotImplementedError

    _, clusters_batch = np.unique(clusters_batch, return_inverse=True)

    batch_cmm, batch_cmm_alternative = get_cmm(x=data_batch, gt=labels_batch, clu=clusters_batch,
                                               w=np.ones(len(labels_batch)), k=5,
                                               alternate=True)
    batch_result_dict["cmm"] = float(batch_cmm)
    batch_result_dict["cmm_alt"] = float(batch_cmm_alternative)
    _, _, batch_ts_score = tempsil(t=np.arange(len(data_batch)), x=data_batch, l=clusters_batch)

    batch_result_dict["temporal_silhouette"] = float(batch_ts_score)

    batch_ari = float(adjusted_rand_score(clusters_batch, labels_batch))
    batch_ami = float(adjusted_mutual_info_score(clusters_batch, labels_batch))
    batch_nmi = float(normalized_mutual_info_score(clusters_batch, labels_batch))
    batch_acc = float(unsupervised_clustering_accuracy(labels_batch, clusters_batch))
    batch_purity = float(purity(labels_batch, clusters_batch))
    if len(np.unique(clusters_batch)) > 1 and len(np.unique(clusters_batch)) < len(data_batch):
        batch_davies_bouldin = float(davies_bouldin_score(data_batch, np.array(clusters_batch)))
    else:
        batch_davies_bouldin = np.inf

    batch_result_dict["ari"] = batch_ari
    batch_result_dict["ami"] = batch_ami
    batch_result_dict["nmi"] = batch_nmi
    batch_result_dict["accuracy"] = batch_acc
    batch_result_dict["purity"] = batch_purity
    batch_result_dict["davies_bouldin"] = batch_davies_bouldin
    batch_result_dict["clunum"] = len(np.unique(clusters_batch))
    batch_result_dict["weight"] = len(clusters_batch)

    print(batch_result_dict)
    if not os.path.exists(f"eval_files/{name}/"):
        os.makedirs(f"eval_files/{name}", exist_ok=True)
    np.save(f"eval_files/{name}/{args.processing}_eval_{name}_{args.batch_id}.npy", batch_result_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="pendigits", type=str, help='Dataset')
    parser.add_argument('--online', default="denstream", type=str, help='Online Method')
    parser.add_argument('--batch', default=1000, type=int, help='Batch Size for Stream Evaluation')
    parser.add_argument('--init_size', default=1000, type=int, help='Initialization Size/Speed')
    parser.add_argument('--eps', default=0.16, type=float, help='Epsilon for DenStream')
    parser.add_argument('--mu', default=10.0, type=float, help='MinPts for DenStream')
    parser.add_argument('--mbf', default=2.0, type=float, help='MBF for CluStream')
    parser.add_argument('--max_mc', default=100, type=int, help='Maximum MC Count for CluStream')
    parser.add_argument('--delta', default=1000, type=float, help='Delta for CluStream')
    parser.add_argument('--boundary_type', default='normed_deviation', type=str, help='Boundary Type')
    parser.add_argument('--batch_id', default=0, type=int, help='Data batch to evaluate')
    parser.add_argument('--processing', default='online', type=str, help='Boundary Type')
    args = parser.parse_args()

    run_batch_evaluation(args)
