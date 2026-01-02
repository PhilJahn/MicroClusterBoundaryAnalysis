import argparse
import copy
from datetime import datetime
import os
import traceback
from pprint import pprint

import numpy as np
from clustpy.metrics import unsupervised_clustering_accuracy, purity
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, davies_bouldin_score

from clustream import CluStream
from datahandler import load_data
from denstream import DenStream
from offline_handler import get_batch_assignment, run_dbscan_offline, get_clustering_assignment, run_kmeans_offline, \
    get_connected_mcs

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="densired2", type=str, help='Dataset')
    parser.add_argument('--online', default="clustream", type=str, help='Online Method')
    parser.add_argument('--batch', default=1000, type=int, help='Batch Size for Stream Evaluation')
    parser.add_argument('--init_size', default=100, type=int, help='Initialization Size/Speed')
    parser.add_argument('--mc_num', default=100, type=int, help='Number of micro-clusters for CluStream')
    parser.add_argument('--eps', default=0.16, type=float, help='Epsilon for DBSCAN/DenStream')
    parser.add_argument('--mu', default=10.0, type=float, help='MinPts for DBSCAN/DenStream/Dense')
    parser.add_argument('--mbf', default=2.0, type=float, help='Maximum Boundary Factor for CluStream')
    parser.add_argument('--boundary_type', default='normed_features', type=str, help='Boundary Type')
    parser.add_argument('--one_boundary_type', default='closest_mc', type=str, help='Boundary Type for Singleton MCs (for CluStream)')
    args = parser.parse_args()

    stream, labels = load_data("complex9")
    args.k = len(np.unique(labels))
    print(args)


    if args.online == "clustream":
        if args.one_boundary_type != "closest_mc":
            one_mbf = args.mbf
        else:
            one_mbf = 1.0
        method = CluStream(init_num=args.init_size, max_mc=args.mc_num, verbose=False, boundary_type=args.boundary_type,
                           one_boundary_type=args.one_boundary_type, mbf=args.mbf, one_mbf=one_mbf)
    elif args.online == "denstream":
        method = DenStream(init_num=args.init_size, stream_speed=args.init_size, mu=args.mu, epsilon=args.eps, boundary_type=args.boundary_type)
    else:
        raise NotImplementedError

    ts = list(range(len(stream)))

    if not os.path.exists("experiment_results"):
        os.makedirs("experiment_results", exist_ok=True)
    try:
        file_name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_i{args.init_size}_e{args.eps}_m{args.mu}_mbf{args.mbf}_mc{args.mc_num}_obt{args.one_boundary_type}.txt"
        output_file = open("experiment_results/"+file_name, "w")
        batch_ids = np.arange(0, len(stream), step=args.batch).tolist()
        batch_ids.append(len(stream))
        timestamps = np.arange(len(stream))

        batch_result_dicts = []
        weights = []

        for batch in range(len(batch_ids)-1):
            stream_batch = stream[batch_ids[batch]:batch_ids[batch + 1]]
            weights.append(len(stream_batch))
            label_batch = labels[batch_ids[batch]:batch_ids[batch + 1]]
            timestamp_batch = timestamps[batch_ids[batch]:batch_ids[batch + 1]]
            batch_result_dict = {}

            for i in range(len(stream_batch)):
                nmc_id, event_log = method.learn_one(stream_batch[i], timestamp_batch[i])
                print(batch, i, event_log)
            summary = copy.deepcopy(method.get_summary())
            assignments, withins, assigned, dists, boundaries, max_dist, max_dist_data, avg_dist, avg_dist_data, count = get_batch_assignment(args.online, summary, stream_batch)

            sum_diff_max = 0
            sum_diff_data_max = 0
            sum_diff_avg = 0
            sum_diff_data_avg = 0
            sum_count = 0
            for mc_id in boundaries.keys():
                sum_diff_max += abs(boundaries[mc_id] - max_dist[mc_id])
                sum_diff_data_max += abs(boundaries[mc_id] - max_dist[mc_id])
                sum_diff_avg += abs(boundaries[mc_id] - avg_dist[mc_id])
                sum_diff_data_avg += abs(boundaries[mc_id] - avg_dist_data[mc_id])
                sum_count += count[mc_id]
            mean_diff_max = float(sum_diff_max / len(boundaries.keys()))
            mean_diff_data_max = float(sum_diff_data_max / len(boundaries.keys()))
            mean_diff_avg = float(sum_diff_avg / len(boundaries.keys()))
            mean_diff_data_avg = float(sum_diff_data_avg / len(boundaries.keys()))
            mean_count = float(sum_count / len(boundaries.keys()))

            batch_result_dict["mean_diff_max"] = mean_diff_max
            batch_result_dict["mean_diff_max_all"] = mean_diff_data_max
            batch_result_dict["mean_diff_avg"] = mean_diff_avg
            batch_result_dict["mean_diff_avg_all"] = mean_diff_data_avg
            batch_result_dict["mean_count"] = mean_count


            assignment_batch_ari = float(adjusted_rand_score(np.array(assignments), label_batch))
            assignment_batch_nmi = float(normalized_mutual_info_score(np.array(assignments), label_batch))
            assignment_batch_acc = float(unsupervised_clustering_accuracy(label_batch, np.array(assignments)))
            assignment_batch_purity = float(purity(label_batch, np.array(assignments)))
            if len(np.unique(assignments)) > 1:
                assignment_batch_davies_bouldin = float(davies_bouldin_score(stream_batch, np.array(assignments)))
            else:
                assignment_batch_davies_bouldin = np.inf

            batch_result_dict["assignment_batch_ari"] = assignment_batch_ari
            batch_result_dict["assignment_batch_nmi"] = assignment_batch_nmi
            batch_result_dict["assignment_batch_acc"] = assignment_batch_acc
            batch_result_dict["assignment_batch_purity"] = assignment_batch_purity
            batch_result_dict["assignment_batch_davies_bouldin"] = assignment_batch_davies_bouldin

            coverage_ratio = np.sum(withins) / len(withins)
            batch_result_dict["coverage_ratio"] = float(coverage_ratio)
            batch_result_dict["assigned_ratio"] = float(np.sum(assigned) / len(assigned))

            mc_silhouettes = (np.max(dists, axis=1) - np.min(dists, axis=1)) / np.max(dists, axis=1)
            mean_mc_silhouette = np.mean(mc_silhouettes)

            batch_result_dict["mc_silhouette"] = float(mean_mc_silhouette)

            mc_score = (2 * mean_mc_silhouette * coverage_ratio) / (coverage_ratio + mean_mc_silhouette)
            batch_result_dict["mc_score"] = float(mc_score)

            mc_ids, clustering_dbscan = run_dbscan_offline(args.online, summary, epsilon=args.eps, min_pts=int(args.mu))
            dbscan_dict = dict(zip(mc_ids, clustering_dbscan))
            dbscan_batch = get_clustering_assignment(assignments, dbscan_dict)
            dbscan_batch = np.array(dbscan_batch)
            dbscan_batch_ari = float(adjusted_rand_score(dbscan_batch, label_batch))
            dbscan_batch_nmi = float(normalized_mutual_info_score(dbscan_batch, label_batch))
            dbscan_batch_acc = float(unsupervised_clustering_accuracy(label_batch, dbscan_batch))
            dbscan_batch_purity = float(purity(label_batch, dbscan_batch))
            if len(np.unique(dbscan_batch)) > 1:
                dbscan_batch_davies_bouldin = float(davies_bouldin_score(stream_batch, np.array(dbscan_batch)))
            else:
                dbscan_batch_davies_bouldin = np.inf

            batch_result_dict["dbscan_batch_ari"] = dbscan_batch_ari
            batch_result_dict["dbscan_batch_nmi"] = dbscan_batch_nmi
            batch_result_dict["dbscan_batch_acc"] = dbscan_batch_acc
            batch_result_dict["dbscan_batch_purity"] = dbscan_batch_purity
            batch_result_dict["dbscan_batch_davies_bouldin"] = dbscan_batch_davies_bouldin


            kmeans_batch_ari = [-1]*5
            kmeans_batch_nmi = [-1]*5
            kmeans_batch_acc = [-1]*5
            kmeans_batch_purity = [-1]*5
            kmeans_batch_davies_bouldin = [-1]*5
            for j in range(5):
                mc_ids, clustering_kmeans = run_kmeans_offline(args.online, summary, args.k, seed=j)
                kmeans_dict = dict(zip(mc_ids, clustering_kmeans))
                kmeans_batch = get_clustering_assignment(assignments, kmeans_dict)
                kmeans_batch = np.array(kmeans_batch)
                kmeans_batch_ari[j] = float(adjusted_rand_score(kmeans_batch, label_batch))
                kmeans_batch_nmi[j] = float(normalized_mutual_info_score(kmeans_batch, label_batch))
                kmeans_batch_acc[j] = float(unsupervised_clustering_accuracy(label_batch, kmeans_batch))
                kmeans_batch_purity[j] = float(purity(label_batch, kmeans_batch))
                if len(np.unique(kmeans_batch)) > 1:
                    kmeans_batch_davies_bouldin[j] = float(davies_bouldin_score(stream_batch, np.array(kmeans_batch)))
                else:
                    kmeans_batch_davies_bouldin[j] = np.inf

            batch_result_dict["kmeans_batch_ari"] = kmeans_batch_ari
            batch_result_dict["kmeans_batch_nmi"] = kmeans_batch_nmi
            batch_result_dict["kmeans_batch_acc"] = kmeans_batch_acc
            batch_result_dict["kmeans_batch_purity"] = kmeans_batch_purity
            batch_result_dict["kmeans_batch_davies_bouldin"] = kmeans_batch_davies_bouldin

            kmeans_batch_ari_mean = float(np.mean(kmeans_batch_ari))
            kmeans_batch_nmi_mean = float(np.mean(kmeans_batch_nmi))
            kmeans_batch_acc_mean = float(np.mean(kmeans_batch_acc))
            kmeans_batch_purity_mean = float(np.mean(kmeans_batch_purity))
            kmeans_batch_davies_bouldin_mean = float(np.mean(kmeans_batch_davies_bouldin))

            batch_result_dict["kmeans_batch_ari_mean"] = kmeans_batch_ari_mean
            batch_result_dict["kmeans_batch_nmi_mean"] = kmeans_batch_nmi_mean
            batch_result_dict["kmeans_batch_acc_mean"] = kmeans_batch_acc_mean
            batch_result_dict["kmeans_batch_purity_mean"] = kmeans_batch_purity_mean
            batch_result_dict["kmeans_batch_davies_bouldin_mean"] = kmeans_batch_davies_bouldin_mean


            mc_ids, clustering_con = get_connected_mcs(args.online, summary, args.k)
            con_dict = dict(zip(mc_ids, clustering_con))
            con_batch = get_clustering_assignment(assignments, con_dict)
            con_batch = np.array(con_batch)
            con_batch_ari = float(adjusted_rand_score(con_batch, label_batch))
            con_batch_nmi = float(normalized_mutual_info_score(con_batch, label_batch))
            con_batch_acc = float(unsupervised_clustering_accuracy(label_batch, con_batch))
            con_batch_purity = float(purity(label_batch, con_batch))
            if len(np.unique(con_batch)) > 1:
                con_batch_davies_bouldin = float(davies_bouldin_score(stream_batch, np.array(con_batch)))
            else:
                con_batch_davies_bouldin = np.inf

            batch_result_dict["con_batch_ari"] = con_batch_ari
            batch_result_dict["con_batch_nmi"] = con_batch_nmi
            batch_result_dict["con_batch_acc"] = con_batch_acc
            batch_result_dict["con_batch_purity"] = con_batch_purity
            batch_result_dict["con_batch_davies_bouldin"] = con_batch_davies_bouldin

            out_str = f"{batch};{batch_result_dict}\n"
            output_file.write(out_str)

            batch_result_dicts.append(batch_result_dict)

        list_keys = ["kmeans_batch_ari", "kmeans_batch_nmi", "kmeans_batch_acc", "kmeans_batch_purity", "kmeans_batch_davies_bouldin"]
        result_dict = {}
        for key in batch_result_dicts[0].keys():
            if key not in list_keys:
                result_dict[key] = batch_result_dicts[0][key] * weights[0]
                for i in range(1, len(batch_result_dicts)):
                    result_dict[key] += batch_result_dicts[i][key] * weights[i]
                result_dict[key] = result_dict[key] / sum(weights)
        output_file.write("Full;")
        output_file.write(str(result_dict))
        print("Done")
        output_file.close()
    except Exception as ex:
        output_file.close()
        if not os.path.exists("./error_logs/"):
            os.makedirs("./error_logs/", exist_ok=True)
        timestr = datetime.now().strftime("%H_%M_%S_%d_%m_%Y")
        error_file = open(f'./error_logs/error_{type(ex).__name__}_{file_name}_{timestr}.txt', 'w', buffering=1)
        error_file.write(str(args))
        error_file.write("\n")
        error_file.write(traceback.format_exc())
        error_file.close()
        print(traceback.format_exc(), flush=True)

