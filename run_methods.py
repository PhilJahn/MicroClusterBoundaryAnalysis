import argparse
import copy
from datetime import datetime
import os
import traceback
from pprint import pprint

import numpy as np

import utils
from clustpy_metrics.external_clustering_metrics import unsupervised_clustering_accuracy, purity
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, davies_bouldin_score

from clustream import CluStream
from datahandler import load_data
from denstream import DenStream
from metrics.TSindex import tempsil
from metrics.cmm import get_cmm
from offline_handler import get_batch_assignment, run_dbscan_offline, get_clustering_assignment, run_kmeans_offline, \
    get_connected_mcs
from prob_clustream import ProbCluStream
from inb_clustream import INBClustream
from vec_clustream import VecCluStream

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="complex9", type=str, help='Dataset')
    parser.add_argument('--online', default="denstream", type=str, help='Online Method')
    parser.add_argument('--batch', default=1000, type=int, help='Batch Size for Stream Evaluation')
    parser.add_argument('--init_size', default=100, type=int, help='Initialization Size/Speed')
    parser.add_argument('--eps', default=0.16, type=float, help='Epsilon for DBSCAN/DenStream')
    parser.add_argument('--mu', default=10.0, type=float, help='MinPts for DBSCAN/DenStream/Dense / minC for INBClustream')
    parser.add_argument('--boundary_type', default='average_deviation', type=str, help='Boundary Type')
    args = parser.parse_args()

    stream, labels = load_data(args.ds)
    args.k = int(max(labels))
    args.minc = args.mu
    args.threshold = 0.8

    if args.online == "denstream":
        method = DenStream(init_num=args.init_size, stream_speed=args.init_size, mu=args.mu, epsilon=args.eps,
                           boundary_type=args.boundary_type)
    else:
        raise NotImplementedError

    ts = list(range(len(stream)))

    if not os.path.exists("experiment_results"):
        os.makedirs("experiment_results", exist_ok=True)
    if not os.path.exists("process_logs"):
        os.makedirs("process_logs", exist_ok=True)
    file_name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_i{args.init_size}_e{args.eps}_m{args.mu}_mbf{args.mbf}_mc{args.mc_num}_obt{args.one_boundary_type}.txt"
    output_file = open("experiment_results/" + file_name, "w")
    process_file = open("process_logs/" + file_name, "w")
    process_file.write(str(args))
    try:
        batch_ids = np.arange(0, len(stream), step=args.batch).tolist()
        batch_ids.append(len(stream))
        timestamps = np.arange(len(stream))

        batch_result_dicts = []
        batch_assignments = []
        con_dense_batch_assignments = []
        weights = []
        prior_summary = None
        for batch in range(len(batch_ids) - 1):
            stream_batch = stream[batch_ids[batch]:batch_ids[batch + 1]]
            weights.append(len(stream_batch))
            label_batch = labels[batch_ids[batch]:batch_ids[batch + 1]]
            timestamp_batch = timestamps[batch_ids[batch]:batch_ids[batch + 1]]
            batch_result_dict = {}

            for i in range(len(stream_batch)):
                nmc_id, event_log = method.learn_one(stream_batch[i], timestamp_batch[i])
                process_str = f"{batch}, {i}, {event_log}\n"
                process_file.write(process_str)
            summary = copy.deepcopy(method.get_summary())

            #print("Pre-Subtract")
            #print(batch, "boundaries", boundaries)
            #assert len(boundaries.keys()) > 0

            if args.online == "clustream" or args.online == "probclustream" or args.online == "inbclustream" or args.online == "vecclustream":
                temp_summary = copy.deepcopy(summary)
                if prior_summary is not None:
                    removal_ids = []
                    for mc_old in prior_summary.values():
                        for mc_new in summary.values():
                            if mc_old.mc_id in mc_new.mc_history:
                                process_str = f"{batch}, offline, subtract {mc_old.mc_id} from {mc_new.mc_id};\n"
                                process_file.write(process_str)
                                #print(mc_new, mc_old)
                                mc_new.subtract(mc_old)
                                if mc_new.count == 0:  # empty MC after subtraction
                                    removal_ids.append(mc_new.mc_id)
                                #print(mc_new)
                    for del_mc_id in removal_ids:
                        summary.pop(del_mc_id)
                    mc_means = {mc.mc_id: mc.mean for mc in summary.values()}
                    for mc in summary.values():
                        mc.use_parent_for_others = False
                        mc.mc_pos = mc_means
                prior_summary = temp_summary


            assignments, withins, assigned, dists, boundaries, is_closest, max_dist, max_dist_data, avg_dist, avg_dist_data, count, split_indices = get_batch_assignment(
                args.online, summary, stream_batch)
            #print("Post-Subtract")
            #print(batch, "boundaries", boundaries)
            #assert len(boundaries.keys()) > 0

            sum_diff_max = 0
            sum_diff_data_max = 0
            sum_diff_avg = 0
            sum_diff_data_avg = 0
            sum_count = 0
            if args.online == "vecclustream":
                for mc_id in boundaries.keys():
                    sum_diff_max += abs(np.linalg.norm(boundaries[mc_id]) - max_dist[mc_id])
                    sum_diff_data_max += abs(np.linalg.norm(boundaries[mc_id]) - max_dist[mc_id])
                    sum_diff_avg += abs(np.linalg.norm(boundaries[mc_id]) - avg_dist[mc_id])
                    sum_diff_data_avg += abs(np.linalg.norm(boundaries[mc_id]) - avg_dist_data[mc_id])
                    sum_count += count[mc_id]
            else:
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

            batch_result_dict["mean_split_index"] = float(np.mean(split_indices))

            assignment_batch_ari = float(adjusted_rand_score(np.array(assignments), label_batch))
            assignment_batch_nmi = float(normalized_mutual_info_score(np.array(assignments), label_batch))
            assignment_batch_acc = float(unsupervised_clustering_accuracy(label_batch, np.array(assignments)))
            assignment_batch_purity = float(purity(label_batch, np.array(assignments)))
            if len(np.unique(assignments)) > 1 and len(np.unique(assignments)) < len(stream_batch):
                assignment_batch_davies_bouldin = float(davies_bouldin_score(stream_batch, np.array(assignments)))
            else:
                assignment_batch_davies_bouldin = np.inf
            assignment_batch_clunum = len(np.unique(assignments))
            batch_assignments.extend(assignments)

            batch_result_dict["assignment_batch_ari"] = assignment_batch_ari
            batch_result_dict["assignment_batch_nmi"] = assignment_batch_nmi
            batch_result_dict["assignment_batch_acc"] = assignment_batch_acc
            batch_result_dict["assignment_batch_purity"] = assignment_batch_purity
            batch_result_dict["assignment_batch_davies_bouldin"] = assignment_batch_davies_bouldin

            assignment_batch_cmm, assignment_batch_cmm_alt = get_cmm(x=stream_batch, gt=label_batch, clu=assignments,
                                                                     w=np.ones(len(label_batch)), k=5,
                                                                     alternate=True)
            batch_result_dict["assignment_batch_cmm"] = float(assignment_batch_cmm)
            batch_result_dict["assignment_batch_cmm_alt"] = float(assignment_batch_cmm_alt)
            batch_result_dict["assignment_batch_clunum"] = assignment_batch_clunum

            coverage_ratio = np.sum(withins) / len(withins)
            batch_result_dict["coverage_ratio"] = float(coverage_ratio)
            batch_result_dict["assigned_ratio"] = float(np.sum(assigned) / len(assigned))
            batch_result_dict["closest_ratio"] = float(np.sum(is_closest) / len(is_closest))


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
            if len(np.unique(dbscan_batch)) > 1 and len(np.unique(dbscan_batch)) < len(stream_batch):
                dbscan_batch_davies_bouldin = float(davies_bouldin_score(stream_batch, np.array(dbscan_batch)))
            else:
                dbscan_batch_davies_bouldin = np.inf
            dbscan_batch_clunum = len(np.unique(dbscan_batch))

            batch_result_dict["dbscan_batch_ari"] = dbscan_batch_ari
            batch_result_dict["dbscan_batch_nmi"] = dbscan_batch_nmi
            batch_result_dict["dbscan_batch_acc"] = dbscan_batch_acc
            batch_result_dict["dbscan_batch_purity"] = dbscan_batch_purity
            batch_result_dict["dbscan_batch_davies_bouldin"] = dbscan_batch_davies_bouldin
            #dbscan_batch_cmm, dbscan_batch_cmm_alt = get_cmm(x=stream_batch, gt=label_batch, clu=dbscan_batch,
            #                                                 w=np.ones(len(label_batch)), k=5,
            #                                                 alternate=True)
            #batch_result_dict["dbscan_batch_cmm"] = float(dbscan_batch_cmm)
            #batch_result_dict["dbscan_batch_cmm_alt"] = float(dbscan_batch_cmm_alt)
            batch_result_dict["dbscan_batch_clunum"] = dbscan_batch_clunum

            mc_ids, clustering_con_dense = get_connected_mcs(args.online, summary, int(args.mu))
            con_dense_dict = dict(zip(mc_ids, clustering_con_dense))
            con_dense_batch = get_clustering_assignment(assignments, con_dense_dict)
            con_dense_batch_assignments.extend(con_dense_batch)
            con_dense_batch = np.array(con_dense_batch)
            con_dense_batch_ari = float(adjusted_rand_score(con_dense_batch, label_batch))
            con_dense_batch_nmi = float(normalized_mutual_info_score(con_dense_batch, label_batch))
            con_dense_batch_acc = float(unsupervised_clustering_accuracy(label_batch, con_dense_batch))
            con_dense_batch_purity = float(purity(label_batch, con_dense_batch))
            if len(np.unique(con_dense_batch)) > 1 and len(np.unique(con_dense_batch)) < len(stream_batch):
                con_dense_batch_davies_bouldin = float(davies_bouldin_score(stream_batch, np.array(con_dense_batch)))
            else:
                con_dense_batch_davies_bouldin = np.inf

            batch_result_dict["con_dense_batch_ari"] = con_dense_batch_ari
            batch_result_dict["con_dense_batch_nmi"] = con_dense_batch_nmi
            batch_result_dict["con_dense_batch_acc"] = con_dense_batch_acc
            batch_result_dict["con_dense_batch_purity"] = con_dense_batch_purity
            batch_result_dict["con_dense_batch_davies_bouldin"] = con_dense_batch_davies_bouldin
            batch_result_dict["con_dense_batch_clunum"] = len(np.unique(con_dense_batch))

            con_dense_batch_cmm, con_dense_batch_cmm_alt = get_cmm(x=stream_batch, gt=label_batch, clu=con_dense_batch,
                                                       w=np.ones(len(label_batch)), k=5,
                                                       alternate=True)
            batch_result_dict["con_dense_batch_cmm"] = float(con_dense_batch_cmm)
            batch_result_dict["con_dense_batch_cmm_alt"] = float(con_dense_batch_cmm_alt)

            out_str = f"{batch};{batch_result_dict}\n"
            output_file.write(out_str)

            batch_result_dicts.append(batch_result_dict)

        #list_keys = ["kmeans_batch_ari", "kmeans_batch_nmi", "kmeans_batch_acc", "kmeans_batch_purity",
        #             "kmeans_batch_davies_bouldin", "kmeans_batch_clunum", "kmeans_batch_cmm", "kmeans_batch_cmm_alt"]
        result_dict = {}
        for key in batch_result_dicts[0].keys():
            result_dict[key] = batch_result_dicts[0][key] * weights[0]
            for i in range(1, len(batch_result_dicts)):
                result_dict[key] += batch_result_dicts[i][key] * weights[i]
            result_dict[key] = result_dict[key] / sum(weights)

        _, _, ts_score_clu = tempsil(t=np.arange(len(stream)), x=stream, l=np.array(
            batch_assignments))
        _, _, ts_score_con_dense_clu = tempsil(t=np.arange(len(stream)), x=stream, l=np.array(
            con_dense_batch_assignments))
        _, _, ts_score_gt = tempsil(t=np.arange(len(stream)), x=stream, l=labels)

        result_dict["ts_score_clu"] = float(ts_score_clu)
        result_dict["ts_score_con_dense_clu"] = float(ts_score_con_dense_clu)
        result_dict["ts_score_gt"] = float(ts_score_gt)

        output_file.write("Full;")
        output_file.write(str(result_dict))
        print("Done")
        output_file.close()
        process_file.close()
    except Exception as ex:
        if not os.path.exists("./error_logs/"):
            os.makedirs("./error_logs/", exist_ok=True)
        timestr = datetime.now().strftime("%H_%M_%S_%d_%m_%Y")
        error_file = open(f'./error_logs/error_{type(ex).__name__}_{file_name}_{timestr}.txt', 'w', buffering=1)
        error_file.write(str(args))
        error_file.write("\n")
        error_file.write(traceback.format_exc())
        error_file.close()
        print(traceback.format_exc(), flush=True)
        output_file.close()
        process_file.close()
