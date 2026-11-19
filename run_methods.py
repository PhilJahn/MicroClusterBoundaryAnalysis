import argparse
import copy
import json
import time
from datetime import datetime
import os
import traceback
from pprint import pprint

import numpy as np

import utils

from clustream import CluStream
from datahandler import load_data
from denstream import DenStream

def run_methods(args):
    stream, labels = load_data(args.ds)
    print(stream.shape)

    #precompile distance calc
    x_matrix = np.array([[0,1], [0,1]])
    x_vector = np.array([[0,1]])
    utils.distance_calc(x_vector, x_vector, "euclidean")
    utils.distance_calc(x_matrix, x_vector, "euclidean")
    utils.distance_calc(x_matrix, x_matrix, "euclidean")

    if args.online == "denstream":
        method = DenStream(init_num=args.init_size, stream_speed=args.init_size, mu=args.mu, epsilon=args.eps,
                           boundary_type=args.boundary_type, beta=args.beta, b=args.b, l=args.l)
        name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_i{args.init_size}_e{args.eps}_m{args.mu}"

    elif args.online == "clustream":
        method = CluStream(max_mc=args.max_mc, mbf=args.mbf,one_mbf=args.one_mbf, eps = args.eps, delta=args.delta, boundary_type=args.boundary_type, one_boundary_type="closest_mc")
        name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_q{args.max_mc}_m{args.mbf}_e{args.eps}_d{args.delta}"
    else:
        raise NotImplementedError

    ts = list(range(len(stream)))
    if not os.path.exists("process_logs"):
        os.makedirs("process_logs", exist_ok=True)
    if not os.path.exists(f"batch_files/{name}/"):
        os.makedirs(f"batch_files/{name}", exist_ok=True)
    process_file = open("process_logs/log_" + name + ".txt", "w")
    process_file.write(str(args))
    process_file.write("\n")
    print(str(args))
    try:
        batch_ids = np.arange(0, len(stream), step=args.batch).tolist()
        batch_ids.append(len(stream))
        timestamps = np.arange(len(stream))

        batch_assignments = []
        con_dense_batch_assignments = []
        weights = []
        prior_summary = None
        start = time.time()
        for batch in range(len(batch_ids) - 1):
            merge_ctr = 0
            insert_ctr = 0
            insert_one_ctr = 0
            new_ctr = 0
            batch_start = time.time()
            #print(batch, flush=True)
            stream_batch = stream[batch_ids[batch]:batch_ids[batch + 1]]
            weights.append(len(stream_batch))
            label_batch = labels[batch_ids[batch]:batch_ids[batch + 1]]
            timestamp_batch = timestamps[batch_ids[batch]:batch_ids[batch + 1]]
            process_str = ""
            online_assignments = []
            for i in range(len(stream_batch)):
                online_mc_id, event_log = method.learn_one(stream_batch[i], timestamp_batch[i])
                online_assignments.append(online_mc_id)
                if "merge" in event_log:
                    merge_ctr += 1
                if "insert" in event_log:
                    insert_ctr += 1
                if "insert (one)" in event_log:
                    insert_one_ctr += 1
                if "new" in event_log:
                    new_ctr += 1
                process_str += f"{batch}, {i}, {event_log}\n"
            #runtime_assignments = method.assignment_id
            summary = method.get_summary()
            if args.online == "clustream":
                batch_summary = copy.deepcopy(summary)

                if prior_summary is not None:
                    removal_ids = []
                    for mc_old in prior_summary.values():
                        for mc_new in batch_summary.values():
                            if mc_old.mc_id in mc_new.mc_history:
                                process_str += f"{batch}, offline, subtract {mc_old.mc_id} from {mc_new.mc_id};\n"
                                #print(mc_new, mc_old)
                                mc_new.subtract(mc_old)
                                if mc_new.count == 0:  # empty MC after subtraction
                                    removal_ids.append(mc_new.mc_id)
                                break # old MC can only be part of one new MC
                                #print(mc_new)
                    for del_mc_id in removal_ids:
                        batch_summary.pop(del_mc_id)
                    mc_means = {mc.mc_id: mc.mean for mc in batch_summary.values()}
                    for mc in batch_summary.values():
                        mc.use_parent_for_others = False
                        mc.mc_pos = mc_means
                prior_summary = copy.deepcopy(summary)
                # print(prior_summary)
                summary = batch_summary
                #print(len(prior_summary.keys()), len(summary.keys()), len(batch_summary.keys()))

                # print(summary)
                # print(batch_summary)

            if batch == 0:
                init_labels = method.init_labels
                online_assignments = np.array(online_assignments)
                online_assignments[:len(init_labels)] = init_labels # update using initial clustering, rather than placeholders
                new_ctr += len(np.where(np.unique(init_labels) >= 0)[0])

            if args.online == "clustream":
                relabel_function = {}

                np.save(f"batch_files/{name}/online_assignments_norelabel_{name}_{batch}.npy", np.array(online_assignments))

                for online_label in np.unique(online_assignments):
                    found = False
                    for mc_new in summary.values():
                        if online_label in mc_new.mc_history:
                            relabel_function[online_label] = mc_new.mc_id
                            found = True
                            break
                    if not found:
                        relabel_function[online_label] = online_label
                #print(np.unique(online_assignments))
                online_assignments = [relabel_function[online_label] for online_label in online_assignments]
                #print(np.unique(online_assignments))



            summary_dict = {}
            if args.online == "denstream":
                pmc_summary = summary["pmcs"]
                omc_summary = summary["omcs"]
                mc_count = len(pmc_summary.keys()) + len(omc_summary.keys())

                for pmc_id, pmc_mc in pmc_summary.items():
                    pmc_mc_dict = pmc_mc.get_dict()
                    pmc_mc_dict["avg_extent"] = pmc_mc.get_boundary("weighted_avg_distance")
                    pmc_mc_dict["max_extent"] = pmc_mc.get_boundary("max_distance")
                    pmc_mc_dict["mc_type"] = "pmc"
                    pmc_mc_dict["avg_diff"] = pmc_mc_dict["avg_extent"] - pmc_mc_dict["boundary"]
                    pmc_mc_dict["max_diff"] = pmc_mc_dict["max_extent"] - pmc_mc_dict["boundary"]
                    summary_dict[pmc_id] = pmc_mc_dict
                    #print(pmc_mc_dict["mc_data_weights"], pmc_mc_dict["mc_data_ts"], pmc_mc_dict['timestamp'])

                for omc_id, omc_mc in omc_summary.items():
                    omc_mc_dict = omc_mc.get_dict()
                    omc_mc_dict["avg_extent"] = omc_mc.get_boundary("weighted_avg_distance")
                    omc_mc_dict["max_extent"] = omc_mc.get_boundary("max_distance")
                    omc_mc_dict["mc_type"] = "omc"
                    omc_mc_dict["avg_diff"] = omc_mc_dict["avg_extent"] - omc_mc_dict["boundary"]
                    omc_mc_dict["max_diff"] = omc_mc_dict["max_extent"] - omc_mc_dict["boundary"]
                    summary_dict[omc_id] = omc_mc_dict


                #     print(omc_mc_dict)

            elif args.online == "clustream":
                mc_count = len(summary.keys())
                for mc_id, mc_mc in summary.items():
                    mc_mc_dict = mc_mc.get_dict()
                    mc_mc_dict["avg_extent"] = mc_mc.get_boundary("weighted_avg_distance")
                    mc_mc_dict["max_extent"] = mc_mc.get_boundary("max_distance")

                    if mc_mc_dict["n"] > 1: # only applied to MCs with more than one instance
                        mc_mc_dict["est_boundary"] = mc_mc_dict["boundary"] / args.mbf
                    else:
                        mc_mc_dict["est_boundary"] = mc_mc_dict["boundary"] / args.one_mbf
                    mc_mc_dict["avg_diff"] = mc_mc_dict["avg_extent"] - mc_mc_dict["est_boundary"]
                    mc_mc_dict["max_diff"] = mc_mc_dict["max_extent"] - mc_mc_dict["est_boundary"]
                    summary_dict[mc_id] = mc_mc_dict

                prior_summary_dict = {}

                for prmc_id, prmc_mc in prior_summary.items():
                    prmc_mc_dict = prmc_mc.get_dict()
                    prmc_mc_dict["avg_extent"] = prmc_mc.get_boundary("weighted_avg_distance")
                    prmc_mc_dict["max_extent"] = prmc_mc.get_boundary("max_distance")

                    if prmc_mc_dict["n"] > 1: # only applied to MCs with more than one instance
                        prmc_mc_dict["est_boundary"] = prmc_mc_dict["boundary"] / args.mbf
                    else:
                        prmc_mc_dict["est_boundary"] = prmc_mc_dict["boundary"] / args.one_mbf
                    prmc_mc_dict["avg_diff"] = prmc_mc_dict["avg_extent"] - prmc_mc_dict["est_boundary"]
                    prmc_mc_dict["max_diff"] = prmc_mc_dict["max_extent"] - prmc_mc_dict["est_boundary"]
                    prior_summary_dict[prmc_id] = prmc_mc_dict

                np.save(f"batch_files/{name}/prev_mcs_{name}_{batch}.npy", prior_summary_dict)

            #print(summary_dict)

            mc_means_dict = {mc_dict["mc_id"]: mc_dict["mean"] for mc_dict in summary_dict.values()}
            mc_dataids_dict = {mc_dict["mc_id"]: mc_dict["mc_data_indices"] for mc_dict in summary_dict.values()}
            mc_ids = np.array(list(mc_means_dict.keys()))
            mc_means = np.array(list(mc_means_dict.values()))
            #print(mc_means)
            #mc_dataids = mc_dataids_dict.values()
            if len(mc_means) > 0:
                mc_dists = utils.distance_calc(stream_batch, mc_means, "euclidean")
                #print(mc_dists)

                closest_mc = np.argmin(mc_dists, axis=1)
                assignments = mc_ids[closest_mc]
                original = [(i + args.batch * batch) in mc_dataids_dict[assignments[i]] for i in
                            range(len(stream_batch))]

            else:
                assignments = np.ones(len(stream_batch)) * -1
                original = [False for i in range(len(stream_batch))]
            np.save(f"batch_files/{name}/assignments_{name}_{batch}.npy", assignments)
            #print(assignments, len(np.unique(assignments)))

            np.save(f"batch_files/{name}/online_assignments_{name}_{batch}.npy", np.array(online_assignments))

            np.save(f"batch_files/{name}/original_{name}_{batch}.npy", original)

            operations = {"merge": merge_ctr, "new": new_ctr, "insert": insert_ctr, "insert_one": insert_one_ctr, "all": len(label_batch)}
            np.save(f"batch_files/{name}/opctr_{name}_{batch}.npy", operations)
            #print(operations, np.unique(online_assignments, return_counts=True))

            for i in range(len(mc_ids)):
                mc_dataids = mc_dataids_dict[mc_ids[i]]
                batch_mc_dataids = [data_id-args.batch*batch for data_id in mc_dataids if args.batch*batch <= data_id < args.batch*(batch+1)]
                dists = mc_dists[batch_mc_dataids,i]
                summary_dict[mc_ids[i]]["batch_count"] = len(dists)

                if len(dists) > 0:
                    summary_dict[mc_ids[i]]["batch_avg_extent"] = np.mean(dists)
                    summary_dict[mc_ids[i]]["batch_max_extent"] = np.max(dists)
                    summary_dict[mc_ids[i]]["within_boundary"] = len(np.where(dists <= summary_dict[mc_ids[i]]["boundary"])[0])
                    summary_dict[mc_ids[i]]["outside_boundary"] = len(dists) - summary_dict[mc_ids[i]]["within_boundary"]

                    if args.online == "clustream":
                        summary_dict[mc_ids[i]]["within_est_boundary"] = len(np.where(dists <= summary_dict[mc_ids[i]]["est_boundary"])[0])
                        summary_dict[mc_ids[i]]["outside_est_boundary"] = len(dists) - summary_dict[mc_ids[i]]["within_est_boundary"]

                    elif args.online == "denstream":
                        summary_dict[mc_ids[i]]["within_eps"] = len(np.where(dists <= args.eps)[0])
                        summary_dict[mc_ids[i]]["outside_eps"] = len(dists) - summary_dict[mc_ids[i]]["within_eps"]


                else:
                    summary_dict[mc_ids[i]]["batch_avg_extent"] = 0
                    summary_dict[mc_ids[i]]["batch_max_extent"] = 0
                    summary_dict[mc_ids[i]]["within_boundary"] = 0
                    summary_dict[mc_ids[i]]["outside_boundary"] = 0

                    if args.online == "clustream":
                        summary_dict[mc_ids[i]]["within_est_boundary"] = 0
                        summary_dict[mc_ids[i]]["outside_est_boundary"] = 0
                    elif args.online == "denstream":
                        summary_dict[mc_ids[i]]["within_eps"] = 0
                        summary_dict[mc_ids[i]]["outside_eps"] = 0

            np.save(f"batch_files/{name}/mcs_{name}_{batch}.npy", summary_dict)


            #original = [(i + args.batch*batch) for i in range(len(stream_batch))]
            #print(original)

            # store = get_batch_assignment(args.online, summary, batch_start=batch_ids[batch],
            #                              batch_end=batch_ids[batch + 1], all_data=stream,
            #                              runtime_assignments=runtime_assignments)

            # mc_ids = list(store["mc_counts"].keys())
            # store = {"dists": dists, "includeds": included, "withins": withins, "outsides": outsides,
            #          "originals": original,
            #          "assignments": assignments, "mc_extents": mc_extents, "mc_max_extents": mc_max_extents,
            #          "mc_boundaries": mc_boundaries, "mc_counts": mc_counts, "mc_weights": mc_weights,
            #          "mc_split_indices": mc_split_indices}
            # mc measures
            # mc_extents = store["mc_extents"]
            # mc_max_extents = store["mc_max_extents"]
            # mc_boundaries = store["mc_boundaries"]
            # mc_counts = store["mc_counts"]
            # mc_weights = store["mc_weights"]
            batch_end = time.time()
            process_str += f"{batch}, {batch_end - batch_start}, {mc_count};;\n"
            process_file.write(process_str)
            print(f"{batch}: {batch_end - batch_start}, {mc_count}", flush=True)

        stop = time.time()
        print(stop - start)
        process_file.close()

    except Exception as ex:
        if not os.path.exists("./error_logs/"):
            os.makedirs("./error_logs/", exist_ok=True)
        timestr = datetime.now().strftime("%H_%M_%S_%d_%m_%Y")
        error_file = open(f'./error_logs/error_{type(ex).__name__}_{name}_{timestr}.txt', 'w', buffering=1)
        error_file.write(str(args))
        error_file.write("\n")
        error_file.write(traceback.format_exc())
        error_file.close()
        print(traceback.format_exc(), flush=True)
        process_file.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="pendigits", type=str, help='Dataset')
    parser.add_argument('--online', default="clustream", type=str, help='Online Method')
    parser.add_argument('--batch', default=1000, type=int, help='Batch Size for Stream Evaluation')
    parser.add_argument('--init_size', default=1000, type=int, help='Initialization Size/Speed')
    parser.add_argument('--eps', default=0.16, type=float, help='Epsilon for DenStream')
    parser.add_argument('--mu', default=10.0, type=float, help='MinPts for DenStream')
    parser.add_argument('--mbf', default=2.0, type=float, help='MBF for CluStream')
    parser.add_argument('--max_mc', default=100, type=int, help='Maximum MC Count for CluStream')
    parser.add_argument('--delta', default=1000, type=float, help='Delta for CluStream')
    parser.add_argument('--change_window', default=2000, type=float, help='Grace Period for Window CluStream')
    parser.add_argument('--boundary_type', default='max_distance', type=str, help='Boundary Type')
    args = parser.parse_args()
    args.minc = args.mu
    args.beta = 0.2
    args.b = 2
    args.l = 0.25

    args.one_mbf = 1.0

    run_methods(args)
