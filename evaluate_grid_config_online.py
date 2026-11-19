import argparse
import os

import numpy as np

import utils
from clustream import CluStream
from datahandler import load_data
from denstream import DenStream
from evaluate_batch import run_batch_evaluation, load_operations, load_mcs
from run_methods import run_methods


def get_hp_spaces(online, dim, config_count):
    if online == "denstream":
        eps_values = np.linspace(0, (dim**0.5) / 2, num=config_count, endpoint=True)
        mu_values = np.linspace(6, config_count+5, num=config_count, endpoint=True)
        #https://stackoverflow.com/questions/1208118/using-numpy-to-build-an-array-of-all-combinations-of-two-arrays
        return np.array(np.meshgrid(eps_values, mu_values)).T.reshape(-1,2)
    elif online == "clustream":
        mbf_values = np.linspace(1, 10, num=config_count, endpoint=True)
        mc_values = np.linspace(10, config_count*10, num=config_count, endpoint=True)
        #https://stackoverflow.com/questions/1208118/using-numpy-to-build-an-array-of-all-combinations-of-two-arrays
        return np.array(np.meshgrid(mbf_values, mc_values)).T.reshape(-1,2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="pendigits", type=str, help='Dataset')
    parser.add_argument('--online', default="clustream", type=str, help='Online Method')
    parser.add_argument('--batch', default=1000, type=int, help='Batch Size for Stream Evaluation')
    parser.add_argument('--init_size', default=1000, type=int, help='Initialization Size/Speed')
    parser.add_argument('--config_id_start', default=0, type=int, help='Configuration Ids to run (start)')
    parser.add_argument('--config_id_stop', default=100, type=int, help='Configuration Ids to run (stop)')
    parser.add_argument('--config_count', default=50, type=int, help='Configuration number per hyperparameter')

    parser.add_argument('--boundary_type', default='average_deviation', type=str, help='Boundary Type')
    args = parser.parse_args()

    args.beta = 0.2
    args.b = 2
    args.l = 0.25
    args.delta = 1000
    args.one_mbf = 1.0
    args.eps = 0.16
    args.mu = 1.0

    args.processing = "online"

    print(args, flush=True)

    stream, labels = load_data(args.ds)
    if args.online == "denstream":
        hps = get_hp_spaces(args.online, len(stream[0]), args.config_count)
    elif args.online == "clustream":
        hps = get_hp_spaces(args.online, len(stream[0]), args.config_count)

    config_ids = range(args.config_id_start, args.config_id_stop)
    for config_id in config_ids:
        if args.online == "denstream":
            config = hps[config_id]
            args.eps = config[0]
            args.mu = config[1]
        elif args.online == "clustream":
            config = hps[config_id]
            args.mbf = config[0]
            args.max_mc = config[1]


        stream, labels = load_data(args.ds)
        if args.online == "denstream":
            name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_i{args.init_size}_e{args.eps}_m{args.mu}"
        elif args.online == "clustream":
            name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_q{args.max_mc}_m{args.mbf}_e{args.eps}_d{args.delta}"
        batch_ids = np.arange(0, len(stream), step=args.batch).tolist()
        batch_ids.append(len(stream))
        metric_store = []

        avg_diffs = []
        max_diffs = []
        ratio_avg_diffs = []
        ratio_max_diffs = []
        non_one_avg_diffs = []
        non_one_max_diffs = []
        non_one_ratio_avg_diffs = []
        non_one_ratio_max_diffs = []

        avg_diff_scores = []
        non_one_avg_diff_scores = []
        max_diff_scores = []
        non_one_max_diff_scores = []

        avg_max_diff_scores = []
        non_one_avg_max_diff_scores = []

        avg_abs_diff_scores = []
        non_one_avg_abs_diff_scores = []
        max_abs_diff_scores = []
        non_one_max_abs_diff_scores = []

        avg_abs_max_diff_scores = []
        non_one_avg_abs_max_diff_scores = []

        over_ctr = 0
        under_ctr = 0
        same_ctr = 0

        non_one_over_ctr = 0
        non_one_under_ctr = 0
        non_one_same_ctr = 0

        new_ctr = 0
        merge_ctr = 0
        insert_ctr = 0
        one_insert_ctr = 0
        all_ctr = 0

        for batch in range(len(batch_ids) - 1):
            args.batch_id = batch
            if not os.path.exists(f"eval_files/{name}/{args.processing}_eval_{name}_{args.batch_id}.npy"):
                run_batch_evaluation(args)
            batch_eval = np.load(f"eval_files/{name}/{args.processing}_eval_{name}_{args.batch_id}.npy",
                                 allow_pickle=True).item()
            # print(batch, batch_eval)
            metric_store.append(batch_eval)

            if args.processing == 'online':
                mcs_dict = load_mcs(name, args)
                for mc_id, mc_dict in mcs_dict.items():
                    avg_diffs.append(abs(mc_dict["avg_diff"]))
                    max_diffs.append(abs(mc_dict["max_diff"]))

                    if mc_dict["avg_diff"] < 0:
                        over_ctr += 1
                    elif mc_dict["avg_diff"] > 0:
                        under_ctr += 1
                    else:
                        same_ctr += 1

                    if abs(mc_dict["avg_extent"]) > 0:
                        ratio_avg_diffs.append(abs(mc_dict["avg_diff"]) / abs(mc_dict["avg_extent"]))
                        ratio_max_diffs.append(abs(mc_dict["max_diff"]) / abs(mc_dict["max_extent"]))

                    if abs(mc_dict["avg_extent"]) > 0 or abs(mc_dict["boundary"]) > 0:
                        avg_diff_scores.append(mc_dict["avg_diff"] / (mc_dict["boundary"] + mc_dict["avg_extent"]) * -1)
                        max_diff_scores.append(mc_dict["max_diff"] / (mc_dict["boundary"] + mc_dict["max_extent"]) * -1)
                        avg_abs_diff_scores.append(
                            abs(mc_dict["avg_diff"]) / (mc_dict["boundary"] + mc_dict["avg_extent"]))
                        max_abs_diff_scores.append(
                            abs(mc_dict["max_diff"]) / (mc_dict["boundary"] + mc_dict["max_extent"]))
                        avg_max_diff_scores.append(
                            mc_dict["avg_diff"] / max(mc_dict["boundary"], mc_dict["avg_extent"]) * -1)

                        avg_abs_max_diff_scores.append(
                            abs(mc_dict["avg_diff"]) / max(mc_dict["boundary"], mc_dict["avg_extent"]))

                    if mc_dict["count"] > 1:
                        non_one_avg_diffs.append(abs(mc_dict["avg_diff"]))
                        non_one_max_diffs.append(abs(mc_dict["max_diff"]))

                        if mc_dict["avg_diff"] < 0:
                            non_one_over_ctr += 1
                        elif mc_dict["avg_diff"] > 0:
                            non_one_under_ctr += 1
                        else:
                            non_one_same_ctr += 1

                        if abs(mc_dict["avg_extent"]) > 0:
                            non_one_ratio_avg_diffs.append(abs(mc_dict["avg_diff"]) / abs(mc_dict["avg_extent"]))
                            non_one_ratio_max_diffs.append(abs(mc_dict["max_diff"]) / abs(mc_dict["max_extent"]))

                        if abs(mc_dict["avg_extent"]) > 0 or abs(mc_dict["boundary"]) > 0:
                            non_one_avg_diff_scores.append(
                                mc_dict["avg_diff"] / (mc_dict["boundary"] + mc_dict["avg_extent"]) * -1)
                            non_one_max_diff_scores.append(
                                mc_dict["max_diff"] / (mc_dict["boundary"] + mc_dict["max_extent"]) * -1)
                            non_one_avg_abs_diff_scores.append(
                                abs(mc_dict["avg_diff"]) / (mc_dict["boundary"] + mc_dict["avg_extent"]))
                            non_one_max_abs_diff_scores.append(
                                abs(mc_dict["max_diff"]) / (mc_dict["boundary"] + mc_dict["max_extent"]))

                            non_one_avg_max_diff_scores.append(
                                mc_dict["avg_diff"] / max(mc_dict["boundary"], mc_dict["avg_extent"]) * -1)
                            non_one_avg_abs_max_diff_scores.append(
                                abs(mc_dict["avg_diff"]) / max(mc_dict["boundary"], mc_dict["avg_extent"]))

                operations = load_operations(name, args)
                new_ctr += operations["new"]
                merge_ctr += operations["merge"]
                insert_ctr += operations["insert"]
                one_insert_ctr += operations["insert_one"]
                all_ctr += operations["all"]

        full_result_dict = {}
        if args.processing == 'online':
            all_mc_count = under_ctr + same_ctr + over_ctr
            non_one_mc_count = non_one_under_ctr + non_one_same_ctr + non_one_over_ctr
            full_result_dict["non_one_ratio"] = float(non_one_mc_count / all_mc_count)
            full_result_dict["over_ratio"] = float(over_ctr / all_mc_count)
            full_result_dict["under_ratio"] = float(under_ctr / all_mc_count)
            full_result_dict["same_ratio"] = float(same_ctr / all_mc_count)
            if non_one_mc_count > 0:
                full_result_dict["non_one_over_ratio"] = float(non_one_over_ctr / non_one_mc_count)
                full_result_dict["non_one_under_ratio"] = float(non_one_under_ctr / non_one_mc_count)
                full_result_dict["non_one_same_ratio"] = float(non_one_same_ctr / non_one_mc_count)
            else:
                full_result_dict["non_one_over_ratio"] = float(np.nan)
                full_result_dict["non_one_under_ratio"] = float(np.nan)
                full_result_dict["non_one_same_ratio"] = float(np.nan)

            full_result_dict["avg_diff_mean"] = float(np.mean(avg_diffs))
            full_result_dict["avg_diff_std"] = float(np.std(avg_diffs))
            full_result_dict["avg_diff_median"] = float(np.median(avg_diffs))
            full_result_dict["max_diff_mean"] = float(np.mean(max_diffs))
            full_result_dict["max_diff_std"] = float(np.std(max_diffs))
            full_result_dict["max_diff_median"] = float(np.median(max_diffs))

            full_result_dict["ratio_avg_diff_mean"] = float(np.mean(ratio_avg_diffs))
            full_result_dict["ratio_avg_diff_std"] = float(np.std(ratio_avg_diffs))
            full_result_dict["ratio_avg_diff_median"] = float(np.median(ratio_avg_diffs))
            full_result_dict["ratio_max_diff_mean"] = float(np.mean(ratio_max_diffs))
            full_result_dict["ratio_max_diff_std"] = float(np.std(ratio_max_diffs))
            full_result_dict["ratio_max_diff_median"] = float(np.median(ratio_max_diffs))

            full_result_dict["avg_score_mean"] = float(np.mean(avg_diff_scores))
            full_result_dict["avg_score_std"] = float(np.std(avg_diff_scores))
            full_result_dict["avg_score_median"] = float(np.median(avg_diff_scores))
            full_result_dict["max_score_mean"] = float(np.mean(max_diff_scores))
            full_result_dict["max_score_std"] = float(np.std(max_diff_scores))
            full_result_dict["max_score_median"] = float(np.median(max_diff_scores))

            full_result_dict["non_one_avg_diff_mean"] = float(np.mean(non_one_avg_diffs))
            full_result_dict["non_one_avg_diff_std"] = float(np.std(non_one_avg_diffs))
            full_result_dict["non_one_avg_diff_median"] = float(np.median(non_one_avg_diffs))
            full_result_dict["non_one_max_diff_mean"] = float(np.mean(non_one_max_diffs))
            full_result_dict["non_one_max_diff_std"] = float(np.std(non_one_max_diffs))
            full_result_dict["non_one_max_diff_median"] = float(np.median(non_one_max_diffs))

            full_result_dict["non_one_ratio_avg_diff_mean"] = float(np.mean(non_one_ratio_avg_diffs))
            full_result_dict["non_one_ratio_avg_diff_std"] = float(np.std(non_one_ratio_avg_diffs))
            full_result_dict["non_one_ratio_avg_diff_median"] = float(np.median(non_one_ratio_avg_diffs))
            full_result_dict["non_one_ratio_max_diff_mean"] = float(np.mean(non_one_ratio_max_diffs))
            full_result_dict["non_one_ratio_max_diff_std"] = float(np.std(non_one_ratio_max_diffs))
            full_result_dict["non_one_ratio_max_diff_median"] = float(np.median(non_one_ratio_max_diffs))

            full_result_dict["non_one_avg_score_mean"] = float(np.mean(non_one_avg_diff_scores))
            full_result_dict["non_one_avg_score_std"] = float(np.std(non_one_avg_diff_scores))
            full_result_dict["non_one_avg_score_median"] = float(np.median(non_one_avg_diff_scores))
            full_result_dict["non_one_max_score_mean"] = float(np.mean(non_one_max_diff_scores))
            full_result_dict["non_one_max_score_std"] = float(np.std(non_one_max_diff_scores))
            full_result_dict["non_one_max_score_median"] = float(np.median(non_one_max_diff_scores))

            full_result_dict["non_one_avg_abs_score_mean"] = float(np.mean(non_one_avg_abs_diff_scores))
            full_result_dict["non_one_avg_abs_score_std"] = float(np.std(non_one_avg_abs_diff_scores))
            full_result_dict["non_one_avg_abs_score_median"] = float(np.median(non_one_avg_abs_diff_scores))
            full_result_dict["non_one_max_abs_score_mean"] = float(np.mean(non_one_max_abs_diff_scores))
            full_result_dict["non_one_max_abs_score_std"] = float(np.std(non_one_max_abs_diff_scores))
            full_result_dict["non_one_max_abs_score_median"] = float(np.median(non_one_max_abs_diff_scores))

            full_result_dict["avg_max_score_mean"] = float(np.mean(avg_max_diff_scores))
            full_result_dict["avg_max_score_std"] = float(np.std(avg_max_diff_scores))
            full_result_dict["avg_max_score_median"] = float(np.median(avg_max_diff_scores))
            full_result_dict["non_one_avg_max_score_mean"] = float(np.mean(non_one_avg_max_diff_scores))
            full_result_dict["non_one_avg_max_score_std"] = float(np.std(non_one_avg_max_diff_scores))
            full_result_dict["non_one_avg_max_score_median"] = float(np.median(non_one_avg_max_diff_scores))

            full_result_dict["final_score_mean"] = float(np.mean(avg_abs_max_diff_scores))
            full_result_dict["final_score_std"] = float(np.std(avg_abs_max_diff_scores))
            full_result_dict["final_score_median"] = float(np.median(avg_abs_max_diff_scores))
            full_result_dict["non_one_final_score_mean"] = float(np.mean(non_one_avg_abs_max_diff_scores))
            full_result_dict["non_one_final_score_std"] = float(np.std(non_one_avg_abs_max_diff_scores))
            full_result_dict["non_one_final_score_median"] = float(np.median(non_one_avg_abs_max_diff_scores))

            full_result_dict["full_insert_ratio"] = insert_ctr / all_ctr
            full_result_dict["full_one_insert_ratio"] = one_insert_ctr / all_ctr
            full_result_dict["full_non_one_insert_ratio"] = (insert_ctr - one_insert_ctr) / all_ctr
            full_result_dict["full_new_ratio"] = new_ctr / all_ctr
            full_result_dict["full_merge_ratio"] = merge_ctr / all_ctr
            full_result_dict["full_nonmerge_ratio"] = (new_ctr - merge_ctr) / all_ctr
            full_result_dict["full_other_ratio"] = 1 - ((insert_ctr + new_ctr) / all_ctr)
            full_result_dict["full_merge_new_ratio"] = merge_ctr / new_ctr
            if insert_ctr > 0:
                full_result_dict["full_one_insert_insert_ratio"] = one_insert_ctr / insert_ctr
            else:
                full_result_dict["full_one_insert_insert_ratio"] = np.nan

        for metric in metric_store[0].keys():
            metric_sum = 0
            weight_sum = 0
            for batch in range(len(metric_store)):
                metric_sum += metric_store[batch][metric] * metric_store[batch]["weight"]
                weight_sum += metric_store[batch]["weight"]
            full_result_dict[metric] = metric_sum / weight_sum

        print(full_result_dict)
        np.save(f"eval_files/{name}/{args.processing}_eval_{name}_full.npy", full_result_dict)



