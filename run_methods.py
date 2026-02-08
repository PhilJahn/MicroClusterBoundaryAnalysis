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

from datahandler import load_data
from denstream import DenStream
from metrics.TSindex import tempsil
from metrics.cmm import get_cmm
from offline_handler import get_batch_assignment, get_clustering_assignment, get_connected_mcs

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="kddcup100k", type=str, help='Dataset')
    parser.add_argument('--online', default="denstream", type=str, help='Online Method')
    parser.add_argument('--batch', default=1000, type=int, help='Batch Size for Stream Evaluation')
    parser.add_argument('--init_size', default=1000, type=int, help='Initialization Size/Speed')
    parser.add_argument('--eps', default=0.16, type=float, help='Epsilon for DenStream')
    parser.add_argument('--mu', default=10.0, type=float, help='MinPts for DenStream')
    parser.add_argument('--boundary_type', default='closest_mc', type=str, help='Boundary Type')
    args = parser.parse_args()

    stream, labels = load_data(args.ds)
    print(stream.shape)
    args.k = int(max(labels))
    args.minc = args.mu
    args.beta = 0.2
    args.b = 2
    args.l = 0.25

    if args.online == "denstream":
        method = DenStream(init_num=args.init_size, stream_speed=args.init_size, mu=args.mu, epsilon=args.eps,
                           boundary_type=args.boundary_type, beta=args.beta, b=args.b, l=args.l)
    else:
        raise NotImplementedError

    ts = list(range(len(stream)))

    if not os.path.exists("experiment_results"):
        os.makedirs("experiment_results", exist_ok=True)
    if not os.path.exists("process_logs"):
        os.makedirs("process_logs", exist_ok=True)
    file_name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_i{args.init_size}_e{args.eps}_m{args.mu}.txt"
    output_file = open("experiment_results/" + file_name, "w")
    process_file = open("process_logs/" + file_name, "w")
    process_file.write(str(args))
    process_file.write("\n")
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
            print(batch, flush=True)
            stream_batch = stream[batch_ids[batch]:batch_ids[batch + 1]]
            weights.append(len(stream_batch))
            label_batch = labels[batch_ids[batch]:batch_ids[batch + 1]]
            timestamp_batch = timestamps[batch_ids[batch]:batch_ids[batch + 1]]
            batch_result_dict = {}

            for i in range(len(stream_batch)):
                nmc_id, event_log = method.learn_one(stream_batch[i], timestamp_batch[i])
                process_str = f"{batch}, {i}, {event_log}\n"
                process_file.write(process_str)
            runtime_assignments = method.assignment_id
            summary = copy.deepcopy(method.get_summary())

            store = get_batch_assignment(args.online, summary, batch_start=batch_ids[batch],
                                         batch_end=batch_ids[batch + 1], all_data=stream,
                                         runtime_assignments=runtime_assignments)

            mc_ids = list(store["mc_counts"].keys())
            # store = {"dists": dists, "includeds": included, "withins": withins, "outsides": outsides,
            #          "originals": original,
            #          "assignments": assignments, "mc_extents": mc_extents, "mc_max_extents": mc_max_extents,
            #          "mc_boundaries": mc_boundaries, "mc_counts": mc_counts, "mc_weights": mc_weights,
            #          "mc_split_indices": mc_split_indices}
            # mc measures
            mc_extents = store["mc_extents"]
            mc_max_extents = store["mc_max_extents"]
            mc_boundaries = store["mc_boundaries"]
            mc_counts = store["mc_counts"]
            mc_weights = store["mc_weights"]
            mc_split_indices = store["mc_split_indices"]


            #dp measures
            assignments = np.array(store["assignments"])
            dists = np.array(store["dists"])
            includeds = store["includeds"]
            withins = store["withins"]
            outsides = store["outsides"]
            originals = store["originals"]

            sum_wavg_abs = 0
            sum_max_abs = 0
            sum_si_abs = 0
            sum_wavg_rel = 0
            sum_max_rel = 0
            sum_si_rel = 0
            sum_count = 0
            num = len(mc_ids)
            batch_result_dict["mc_num"] = num
            sum_over_abs = 0
            sum_over_rel = 0
            sum_under_abs = 0
            sum_under_rel = 0

            sum_exceeded_abs = 0
            sum_exceeded_rel = 0

            dense_mc_num = 0
            potential_mc_num = 0
            outlier_mc_num = 0


            for mc_id in mc_ids:
                mc_extent = mc_extents[mc_id]
                mc_max_extent = mc_max_extents[mc_id]
                mc_boundary = mc_boundaries[mc_id]
                mc_weight = mc_weights[mc_id]
                mc_count = mc_counts[mc_id]  # -> multiplier for relative values
                mc_split_index = mc_split_indices[mc_id]

                diff_wavg = abs(mc_extent - mc_boundary)
                diff_max = abs(mc_max_extent - mc_boundary)

                if mc_extent > mc_boundary:
                    sum_under_abs += 1
                    sum_under_rel += mc_count
                elif mc_extent < mc_boundary:
                    sum_over_abs += 1
                    sum_over_rel += mc_count

                if mc_extent > args.eps:
                    sum_exceeded_abs += 1
                    sum_exceeded_rel += mc_count

                if mc_weight >= args.mu:
                    dense_mc_num += 1
                elif mc_weight >= args.beta*args.mu:
                    potential_mc_num += 1
                else:
                    outlier_mc_num += 1

                sum_wavg_abs += diff_wavg
                sum_max_abs += diff_max
                sum_si_abs += mc_split_index
                sum_wavg_rel += diff_wavg * mc_count
                sum_max_rel += diff_max * mc_count
                sum_si_rel += mc_split_index * mc_count
                sum_count += mc_count

            batch_result_dict["dense_mc_num"] = dense_mc_num
            batch_result_dict["potential_mc_num"] = potential_mc_num
            batch_result_dict["outlier_mc_num"] = outlier_mc_num

            if num > 0:
                batch_result_dict["mean_difference_average"] = float(sum_wavg_abs / num)
                batch_result_dict["mean_difference_max"] = float(sum_max_abs / num)
                batch_result_dict["mean_split_index"] = float(sum_si_abs / num)
                batch_result_dict["over_ratio"] = float(sum_over_abs / num)
                batch_result_dict["under_ratio"] = float(sum_under_abs / num)
                batch_result_dict["exceed_ratio"] = float(sum_exceeded_abs / num)

                batch_result_dict["wavg_difference_average"] = float(sum_wavg_rel / sum_count)
                batch_result_dict["wavg_difference_max"] = float(sum_max_rel / sum_count)
                batch_result_dict["wavg_split_index"] = float(sum_si_rel / sum_count)

                batch_result_dict["w_over_ratio"] = float(sum_over_rel / sum_count)
                batch_result_dict["w_under_ratio"] = float(sum_under_rel / sum_count)
                batch_result_dict["w_exceed_ratio"] = float(sum_exceeded_rel / sum_count)
            else:
                batch_result_dict["mean_difference_average"] = np.nan
                batch_result_dict["mean_difference_max"] = np.nan
                batch_result_dict["mean_split_index"] = np.nan
                batch_result_dict["over_ratio"] = np.nan
                batch_result_dict["under_ratio"] = np.nan
                batch_result_dict["exceed_ratio"] = np.nan

                batch_result_dict["wavg_difference_average"] = np.nan
                batch_result_dict["wavg_difference_max"] = np.nan
                batch_result_dict["wavg_split_index"] = np.nan

                batch_result_dict["w_over_ratio"] = np.nan
                batch_result_dict["w_under_ratio"] = np.nan
                batch_result_dict["w_exceed_ratio"] = np.nan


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

            includeds = store["includeds"]
            withins = store["withins"]
            outsides = store["outsides"]
            originals = store["originals"]

            #print(withins)

            coverage_ratio = np.sum(withins) / len(withins)
            batch_result_dict["coverage_ratio"] = float(coverage_ratio)

            mean_outside = np.sum(outsides) / len(outsides)
            batch_result_dict["avg_outside_dist"] = float(mean_outside)

            sum_deleted = 0
            sum_new_closest = 0
            for original in originals:
                if original is None:
                    sum_deleted += 1
                elif not original:
                    sum_new_closest += 1

            deleted_ratio = np.sum(sum_deleted) / len(originals)
            batch_result_dict["deleted_ratio"] = float(deleted_ratio)

            new_closest_ratio = np.sum(sum_new_closest) / len(originals)
            batch_result_dict["new_closest_ratio"] = float(new_closest_ratio)

            if num > 0:
                mc_silhouettes = (np.max(dists, axis=1) - np.min(dists, axis=1)) / np.max(dists, axis=1)
                mean_mc_silhouette = np.mean(mc_silhouettes)
            else:
                mean_mc_silhouette = np.nan

            batch_result_dict["mc_silhouette"] = float(mean_mc_silhouette)

            mc_score = (2 * mean_mc_silhouette * coverage_ratio) / (coverage_ratio + mean_mc_silhouette)
            batch_result_dict["mc_score"] = float(mc_score)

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
            print(weights)
            result_dict[key] = 0
            sum_non_nan_weights = 0
            for i in range(0, len(batch_result_dicts)):
                #https://stackoverflow.com/questions/944700/how-to-check-for-nan-values
                if not np.isnan(batch_result_dicts[i][key]):
                    result_dict[key] += batch_result_dicts[i][key] * weights[i]
                    sum_non_nan_weights += weights[i]
            if sum_non_nan_weights == 0:
                result_dict[key] = np.nan
            else:
                result_dict[key] = result_dict[key] / sum_non_nan_weights

        _, _, ts_score_clu = tempsil(t=np.arange(len(stream)), x=stream, l=np.array(
            batch_assignments))
        _, _, ts_score_gt = tempsil(t=np.arange(len(stream)), x=stream, l=labels)

        result_dict["ts_score_clu"] = float(ts_score_clu)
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
