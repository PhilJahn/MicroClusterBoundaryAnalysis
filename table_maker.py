import argparse
import ast
import math
import os
from copy import copy

import numpy as np
from fontTools.ttLib.tables.D__e_b_g import table_D__e_b_g

from boundary_handler import get_true_max_distance, get_unweighted_avg_distance, get_max_deviation, \
    get_average_deviation, \
    get_normed_deviation, get_rootd_normed_deviation, get_normed_feature_boundary, get_squared_normed_feature_boundary, \
    get_summed_feature_boundary, get_squared_summed_feature_boundary, get_inc_average_distance, \
    get_inc_average_distance_post, get_inc_max_distance, get_inc_max_distance_post
from mc_handler import make_exemplar


boundary_name_table = {}
boundary_name_table["tmax"] = "MDB ($|W|=$ all)"
boundary_name_table["tavg"] = "ADB ($|W|=$ all)"
boundary_name_table["10max"] = "MDB ($|W|=10$)"
boundary_name_table["10avg"] = "ADB ($|W|=10$)"
boundary_name_table["avg_dev"] = "Post-Avg"
boundary_name_table["max_dev"] = "Post-Max"
boundary_name_table["norm_dev"] = "Post-Norm"
boundary_name_table["dnorm_dev"] = "Post-dNorm"
boundary_name_table["norm_feature"] = "Pre-Norm"
boundary_name_table["sum_feature"] = "Pre-Sum"
boundary_name_table["inc_avg"] = "IADB"
boundary_name_table["inc_avg_post"] = "IADB alt."
boundary_name_table["inc_max"] = "IMDB alt."
boundary_name_table["inc_max_post"] = "IMDB"
boundary_name_table["weight_update_min"] = "WUB ($\\beta_{0}=0.001$)"
boundary_name_table["weight_update_avg"] = "WUB ($\\beta_{0}=avg.$)"
boundary_name_table["fixed"] = "Fixed Value ($avg.$)"


boundary_name_table["tavgcos"] = "Avg. Dis. (Cosine Dist.)"
boundary_name_table["tavgman"] = "Avg. Dis. (Manhattan Dist.)"
boundary_name_table["tavgcheb"] = "Avg. Dis. (Chebyshev Dist.)"


boundary_name_table["inc_avgcos"] = "IADB (Cosine Dist.)"
boundary_name_table["inc_avgman"] = "IADB (Manhattan Dist.)"
boundary_name_table["inc_avgcheb"] = "IADB (Chebyshev Dist.)"

boundary_name_table["10avgcos"] = "ADB ($|W|=10$) (Cosine Dist.)"
boundary_name_table["10avgman"] = "ADB ($|W|=10$) (Manhattan Dist.)"
boundary_name_table["10avgcheb"] = "ADB ($|W|=10$) (Chebyshev Dist.)"

boundaries = ["average_deviation", "max_deviation", "normed_deviation", "rootd_normed_deviation",
                          "normed_features", "summed_feature", "vector", "normal_distribution",
                          "radial_normal_distribution", "cauchy_distribution",
                          "t2_distribution", "t3_distribution", "t4_distribution", "closest_mc", "eps", "max_distance",
                          "latest_max", "avg_distance", "lastest_avg", "inb"]
boundary_name_table["max_distance"] = "MDB ($|W|=$ all)"
boundary_name_table["weighted_avg_distance"] = "ADB ($|W|=$ all)"
boundary_name_table["average_deviation"] = "Post-Avg"
boundary_name_table["max_deviation"] = "Post-Max"
boundary_name_table["normed_deviation"] = "Post-Norm"
boundary_name_table["rootd_normed_deviation"] = "Post-dNorm"
boundary_name_table["normed_features"] = "Pre-Norm"
boundary_name_table["summed_feature"] = "Pre-Sum"
boundary_name_table["closest_mc"] = "CMCD"
#boundary_name_table["half_closest_mc"] = "Closest MC / 2"
boundary_name_table["closest_mc_insert"] = "CMCD"
#boundary_name_table["half_closest_mc_insert"] = "Closest MC (I) / 2"
boundary_name_table["eps"] = "Fixed Value ($\\epsilon$)"
boundary_name_table["latest_avg"] = "IADB"
boundary_name_table["latest_avg_post"] = "IADB alt."
boundary_name_table["latest_max"] = "IMDB alt."
boundary_name_table["latest_max_post"] = "IMDB"

boundary_name_table["update_weight_min"] = "WUB ($\\beta_{0}=0.001$)"
boundary_name_table["update_weight"] = "WUB ($\\beta_{0}=\\epsilon$)"

boundary_name_table["last_10_max"] = "MDB ($|W|=10$)"
boundary_name_table["last_10_avg"] = "ADB ($|W|=10$)"


#data='complex9 complex8 densired2 densired5 densired10 densired50 densired100 pendigits har electricity adult hyper rbfm kddcup covertype'
dataset_name_table = {}
dataset_name_table["filled"] = "Circle"
dataset_name_table["ring"] = "Ring"
dataset_name_table["long"] = "Ellipse"
dataset_name_table["long_angle"] = "Angled Ellipse"
dataset_name_table["square"] = "Square"
dataset_name_table["multi"] = "Two Modes"
dataset_name_table["lopside"] = "Lopsided"
dataset_name_table["bone"] = "Bone"
dataset_name_table["mirs"] = "MIRS"
dataset_name_table["starlightcurves"] = "SLC"
dataset_name_table["adult"] = "Adult"
dataset_name_table["pendigits"] = "PenD."
dataset_name_table["har"] = "HAR"
dataset_name_table["electricity"] = "Elc."
dataset_name_table["kddcup99"] = "KDD99"
dataset_name_table["iabrupt"] = "I.A."
dataset_name_table["covertype"] = "Cov."
dataset_name_table["pokerhand"] = "PH."
dataset_name_table["sensorstream"] = "Sen."


metric_name_table = {}
metric_name_table["temporal_silhouette"] = "TS"
metric_name_table["offline_cmm_alt"] = "CMM"
metric_name_table["purity"] = "Prt."
metric_name_table["avg_diff_median"] = "Diff."
metric_name_table["non_one_avg_diff_median"] = "Diff."
metric_name_table["non_one_avg_score_mean"] = "BIS (old)"
metric_name_table["non_one_avg_max_score_mean"] = "BIS"
metric_name_table["non_one_final_score"] = "aBIS"

def format_number(number, positions):
    postfix = ""
    if abs(number) > 1000000:
        number = number / 1000000
        positions -= 1
        postfix = "M"
    elif abs(number) > 1000:
        number = number / 1000
        positions -= 1
        postfix = "k"

    if abs(number) >= 1000:
        decimals = positions-3
    elif abs(number) >= 100:
        decimals = positions-2
    elif abs(number) >= 10:
        decimals = positions-1
    else:
        decimals = positions

    return f"{number:.{decimals}f}{postfix}"

def population_table_maker(table_name, datasets, num_mcss, seed_nums):
    if table_name == "population":
        population_boundaries = ["norm_dev", "avg_dev", "max_dev", "dnorm_dev", "norm_feature", "sum_feature", "closest_mc_insert",
                               "fixed", "10avg", "10max", "inc_avg", "inc_max_post",
                                 "weight_update_avg", "weight_update_min"
                               ]
    elif table_name == "metrics":
        population_boundaries = ["tavg", "inc_avg", "10avg", "tavgman", "inc_avgman", "10avgman", "tavgcheb", "inc_avgcheb", "10avgcheb", "tavgcos", "inc_avgcos", "10avgcos"]
    elif table_name == "inc_var":
        population_boundaries = ["inc_avg", "inc_avg_post", "inc_max", "inc_max_post"]
    table_diffs = {}
    table_dists = {}

    table_diffs_std = {}

    for dset in datasets:
        table_diffs[dset] = {}
        table_dists[dset] = {}
        table_diffs_std[dset] = {}
        ds_diffs = {}
        ds_dists = {}
        for i in range(len(num_mcss)):
            num_mcs = num_mcss[i]
            seed_count = seed_nums[i]
            for seed in range(seed_count):
                try:
                    # https://stackoverflow.com/questions/66230865/load-dictionary-from-np-load

                    diffs = np.load(f"population_results/diffs_{dset}_1000_{num_mcs}_{seed}.npy", allow_pickle=True).item()
                    #ds_diffs.append(diffs)
                    dists = np.load(f"population_results/dists_{dset}_1000_{num_mcs}_{seed}.npy", allow_pickle=True).item()
                    #ds_dists.append(dists)

                    for boundary in diffs.keys():
                        if boundary not in ds_diffs.keys():
                            ds_diffs[boundary] = []
                            ds_dists[boundary] = []
                        ds_diffs[boundary].extend(diffs[boundary])
                        ds_dists[boundary].extend(dists[boundary])
                except:
                    print(f"{dset} {num_mcs} {seed} could not be loaded")

        closest_diff = np.inf
        sec_closest_diff = np.inf
        closest_dist = np.inf
        sec_closest_dist = np.inf
        if len(ds_diffs) > 0:
            tavg_dist = np.mean(ds_dists["tavg"])
            #print(tavg_dist)
            for boundary in ds_diffs.keys():
                table_diffs[dset][boundary] = np.mean(ds_diffs[boundary])
                table_dists[dset][boundary] = np.mean(ds_dists[boundary])
                table_diffs_std[dset][boundary] = np.std(ds_diffs[boundary])
                if boundary != "tavg" and boundary in population_boundaries and table_name in ["population"]:
                    if table_diffs[dset][boundary] <= closest_diff:
                        sec_closest_diff = closest_diff
                        closest_diff = table_diffs[dset][boundary]
                    elif table_diffs[dset][boundary] < sec_closest_diff:
                        sec_closest_diff = table_diffs[dset][boundary]
                    #print(table_dists[dset][boundary], tavg_dist)
                    cur_diff = abs(table_dists[dset][boundary]-tavg_dist)

                    if cur_diff <= closest_dist:
                        sec_closest_dist = closest_dist
                        closest_dist = cur_diff
                    elif cur_diff <= sec_closest_dist:
                        sec_closest_dist = cur_diff


        table_diffs[dset]["best"] = closest_diff
        table_diffs[dset]["sec_best"] = sec_closest_diff

        table_dists[dset]["best"] = closest_dist
        table_dists[dset]["sec_best"] = sec_closest_dist

    table_str = "\\begin{table*}\n\\caption"
    table_str += "{Radius and difference to the true average distance of different boundary functions for artificial MCs for several real-world datasets. (Rows with a gray background describe true extents of the micro-clusters, the closest boundary function is noted in bold, the second-closest is \\underline{underlined}, artificial MCs were obtained through $k$-Means with $k=10$)}\n"
    table_str += "\\label{tab:"
    table_str += table_name
    table_str += "}\n"
    table_str += "\\resizebox{\\linewidth}{!}{\n\\begin{tabular}{r"
    for _ in datasets:
        table_str += "|cc"
    table_str += "}\n\\toprule\n"
    table_str += "Dataset"
    for ds in datasets:
        table_str += "&\\multicolumn{2"
        table_str += "}{c|}{"
        table_str += dataset_name_table[ds]
        table_str += "}"
    table_str += "\\\\\n"
    table_str += " "
    for ds in datasets:
        table_str += "& Rad. & Diff. "
    table_str += "\\\\\\midrule\n"

    boundaries_plus = ["tavg", "tmax"]
    boundaries_plus.extend(copy(population_boundaries))
    for boundary_name in boundaries_plus:
        if boundary_name in ["tmax", "tavg","tavgman", "tavgcos", "tavgcheb"]:
            table_str += "\\cellcolor{gray!25}"
        table_str += boundary_name_table[boundary_name]
        for ds in datasets:
            #print(table_diffs)
            if boundary_name in table_diffs[ds].keys():
                table_str += " & "
                if boundary_name in ["tmax", "tavg","tavgman", "tavgcos", "tavgcheb"]:
                    table_str += "\\cellcolor{gray!25}"
                value = table_diffs[ds][boundary_name]
                value2 = table_dists[ds][boundary_name]

                if boundary_name == "tavg":
                    print(ds, value2)

                need_close = False
                # if value2 == table_dists[ds]["best"]:
                #     table_str += "\\textbf{"
                #     need_close = True
                # elif value2 == table_dists[ds]["sec_best"]:
                #     table_str += "\\underline{"
                #     need_close = True
                #print(value2)
                if value2 != math.inf:
                    table_str += format_number(value2, 2)
                    #if need_close:
                     #   table_str += "}"
                else:
                    table_str += " inf "

                table_str += " & "
                if boundary_name in ["tmax", "tavg","tavgman", "tavgcos", "tavgcheb"]:
                    table_str += "\\cellcolor{gray!25}"

                need_close = False
                if value == table_diffs[ds]["best"]:
                    table_str += "\\textbf{"
                    need_close = True
                elif value == table_diffs[ds]["sec_best"]:
                    table_str += "\\underline{"
                    need_close = True
                #print(value)

                print(ds, boundary_name , value/table_dists[ds]["tavg"])

                if value != math.inf:
                    table_str += format_number(value, 2)
                    table_str += " $\\pm$ "
                    table_str += format_number(table_diffs_std[ds][boundary_name], 2)
                    if need_close:
                        table_str += "}"
                else:
                    table_str += " inf "
            else:
                table_str += " & - & -"
        table_str += "\\\\\n"
        print("")
    table_str += "\\bottomrule\n"
    table_str += "\\end{tabular}}\n\\end{table*}"
    return table_str

def exemplar_table_maker(table_name, datasets, nums):
    table_str = ""
    table_values = {}

    exemplar_boundaries = ["avg_dev", "max_dev", "norm_dev", "dnorm_dev", "norm_feature", "sum_feature",
                           "inc_avg", "inc_avg_post", "inc_max", "inc_max_post"
                           ]

    for xname in datasets:
        table_values[xname] = {}
        for num in nums:
            tmax_list = []
            tavg_list = []
            avg_dev_list = []
            max_dev_list = []
            norm_dev_list = []
            dnorm_dev_list = []
            norm_feature_list = []
            sq_norm_feature_list = []
            sum_feature_list = []
            sq_sum_feature_list = []

            inc_avg_list = []
            inc_avg_post_list = []
            inc_max_list = []
            inc_max_post_list = []

            for seed in range(50):
                table_values[xname][num] = {}
                exemplar = make_exemplar(xname, num, seed=seed)

                cf1 = np.sum(exemplar, axis=0)
                cf2 = np.sum(exemplar ** 2, axis=0)
                w = len(exemplar)

                center = cf1 / w
                std = ((cf2 / w) - (cf1 / w) ** 2) ** 0.5

                tmax_list.append(get_true_max_distance(exemplar, center))
                true_avg = get_unweighted_avg_distance(exemplar, center)
                tavg_list.append(true_avg)
                avg_dev_list.append(get_average_deviation(cf2, cf1, w))
                max_dev_list.append(get_max_deviation(cf2, cf1, w))
                norm_dev_list.append(get_normed_deviation(cf2, cf1, w))
                dnorm_dev_list.append(get_rootd_normed_deviation(cf2, cf1, w))
                norm_feature_list.append(get_normed_feature_boundary(cf2, cf1, w))
                sq_norm_feature_list.append(get_squared_normed_feature_boundary(cf2, cf1, w))
                sum_feature_list.append(get_summed_feature_boundary(cf2, cf1, w))
                sq_sum_feature_list.append(get_squared_summed_feature_boundary(cf2, cf1, w))

                inc_avg_list.append(get_inc_average_distance(exemplar))
                inc_avg_post_list.append(get_inc_average_distance_post(exemplar))
                inc_max_list.append(get_inc_max_distance(exemplar))
                inc_max_post_list.append(get_inc_max_distance_post(exemplar))



            table_values[xname][num]["tmax"] = np.mean(tmax_list)
            table_values[xname][num]["tavg"] = np.mean(tavg_list)
            table_values[xname][num]["avg_dev"] = np.mean(avg_dev_list)
            table_values[xname][num]["max_dev"] = np.mean(max_dev_list)
            table_values[xname][num]["norm_dev"] = np.mean(norm_dev_list)
            table_values[xname][num]["dnorm_dev"] = np.mean(dnorm_dev_list)
            table_values[xname][num]["norm_feature"] = np.mean(norm_feature_list)
            table_values[xname][num]["sq_norm_feature"] = np.mean(sq_norm_feature_list)
            table_values[xname][num]["sum_feature"] = np.mean(sum_feature_list)
            table_values[xname][num]["sq_sum_feature"] = np.mean(sq_sum_feature_list)

            table_values[xname][num]["inc_avg"] = np.mean(inc_avg_list)
            table_values[xname][num]["inc_avg_post"] = np.mean(inc_avg_post_list)
            table_values[xname][num]["inc_max"] = np.mean(inc_max_list)
            table_values[xname][num]["inc_max_post"] = np.mean(inc_max_post_list)

            best_difference = np.inf
            second_best_difference = np.inf
            best_distance = 0
            second_best_distance = 0

            for boundary in exemplar_boundaries:
                distance = table_values[xname][num][boundary]
                if abs(distance - table_values[xname][num]["tavg"]) < best_difference:
                    second_best_difference = best_difference
                    best_difference = abs(distance - table_values[xname][num]["tavg"])
                    second_best_distance = best_distance
                    best_distance = distance
                elif abs(distance - table_values[xname][num]["tavg"]) < second_best_difference:
                    second_best_difference = best_difference
                    second_best_distance = distance
            table_values[xname][num]["best"] = best_distance
            table_values[xname][num]["second_best"] = second_best_distance

            #print(table_values[xname][num])

    table_str += "\\begin{table*}\n\\caption"
    table_str += "{Behaviors for micro-cluster exemplars (Rows with a gray background describe true extents of the micro-clusters, results are averaged over $50$ instantiations of the datasets, marking of best (\\textbf{bold}) and second-best results (\\underline{underlined}) are determined by distance to the true average distance)}\n"
    table_str += "\\label{tab:"
    table_str += table_name
    table_str += "}\n"
    table_str += "\\begin{tabular}{r"
    for _ in datasets:
        table_str += "|"
        for _ in nums:
            table_str += "c"
    table_str += "}\n\\toprule\n"
    table_str += "Dataset "
    for ds in datasets:
        table_str += "&\\multicolumn{"
        table_str += str(len(nums))
        table_str += "}{c|}{"
        table_str += dataset_name_table[ds]
        table_str += "}"
    table_str += "\\\\\n"
    table_str += "Size"
    for _ in datasets:
        for num in nums:
            table_str += "&" + str(num)
    table_str += "\\\\\\midrule\n"
    boundaries_plus = ["tmax", "tavg"]
    boundaries_plus.extend(copy(exemplar_boundaries))
    for boundary_name in boundaries_plus:
        if boundary_name in ["tmax", "tavg"]:
            table_str += "\\cellcolor{gray!25}"
        table_str += boundary_name_table[boundary_name]
        for xname in datasets:
            for num in nums:
                table_str += " & "
                if boundary_name in ["tmax", "tavg"]:
                    table_str += "\\cellcolor{gray!25}"
                value = table_values[xname][num][boundary_name]
                need_root = False
                if str(value) == "nan":
                    if boundary_name == "norm_feature":
                        value = table_values[xname][num]["sq_norm_feature"]
                    elif boundary_name == "sum_feature":
                        value = table_values[xname][num]["sq_sum_feature"]
                    table_str += "$\\sqrt{"
                    need_root = True

                need_close = False
                if value == table_values[xname][num]["best"]:
                    table_str += "\\textbf{"
                    need_close = True
                elif value == table_values[xname][num]["second_best"]:
                    table_str += "\\underline{"
                    need_close = True

                table_str += format_number(value, 2)
                if need_close:
                    table_str += "}"
                if need_root:
                    table_str += "}$"
        table_str += "\\\\\n"

    table_str += "\\bottomrule\n"

    table_str += "\\end{tabular}\n\\end{table*}"

    return table_str

table_desc_table = {}
table_desc_table["online"] = "the Online Phase"

online_desc_table = {}
online_desc_table["clustream"] = "CluStream"
online_desc_table["denstream"] = "DenStream"

def main_table(table_type, metrics, boundary_functions, datasets, markdown):
    table_str = ""
    table_str += "\\begin{table*}\n\\caption{"
    table_str += f"Performance of different Boundary Functions for {online_desc_table[table_type]}"
    table_str += " (Rows with a gray background describe true extents of the micro-clusters. The best result is noted in \\textbf{bold}, the second-best is \\underline{underlined}.)"
    table_str += "}\n\\label{tab:"
    table_str += f"{table_type}_online"
    table_str += "}\n"
    table_str += "\\resizebox{\\linewidth}{!}{\n\\begin{tabular}{r"
    for _ in datasets:
        table_str += "|"
        for _ in metrics:
            table_str += "r"
    table_str += "}\n\\toprule\n"
    table_str += "Dataset "
    for ds in datasets:
        table_str += "&\\multicolumn{"
        table_str += str(len(metrics))
        table_str += "}{c|}{"
        table_str += dataset_name_table[ds]
        table_str += "}"
    table_str += "\\\\\n"
    table_str += "Metric"
    for _ in datasets:
        for metric in metrics:
            table_str += "&" + metric_name_table[metric]

    if "non_one_final_score" in metrics:
        metrics.remove("non_one_final_score")
        metrics.append("non_one_final_score_mean")
        metrics.append("non_one_final_score_std")

    result_store = {}
    for boundary_function in boundary_functions:
        for k in range(len(datasets)):


            dataset = datasets[k]
            if dataset not in result_store.keys():
                result_store[dataset] = {}
            result_store[dataset][boundary_function] = {}

            name = f"{dataset}_o{table_type}_bt{boundary_function}"
            if table_type == "clustream":
                suffix = "_b1000_q100_m2.0_e0.16_d1000.0"
            else:
                suffix = "_b1000_i1000_e0.16_m10.0"

            experiment_name = f"{name}{suffix}"
            online_experiment_file = f"./eval_files/{experiment_name}/online_eval_{experiment_name}_full.npy"
            offline_experiment_file = f"./eval_files/{experiment_name}/offline_eval_{experiment_name}_full.npy"

            not_exists = False
            for metric in metrics:
                if "offline_" in metric:
                    if os.path.exists(offline_experiment_file):
                        offline_evaluation = np.load(online_experiment_file, allow_pickle=True).item()
                        metric_key = metric.replace("offline_", "")
                        result_store[dataset][boundary_function][metric] = offline_evaluation[metric_key]
                    else:
                        result_store[dataset][boundary_function][metric] = np.nan
                        print(f"{online_experiment_file} not found")
                else:
                    if os.path.exists(online_experiment_file):
                        online_evaluation = np.load(online_experiment_file, allow_pickle=True).item()
                        result_store[dataset][boundary_function][metric] = online_evaluation[metric]
                    else:
                        result_store[dataset][boundary_function][metric] = np.nan
                        print(f"{online_experiment_file} not found")
    for dataset in datasets:
        result_store[dataset]["best"] = {}
        result_store[dataset]["sbest"] = {}
        for metric in metrics:
            if metric in ["avg_diff_median", "non_one_avg_diff_median", "non_one_final_score_mean"]: #  smaller is better
                result_store[dataset]["best"][metric] = np.inf
                result_store[dataset]["sbest"][metric] = np.inf
                for bf in boundary_functions:
                    if bf not in ["max_distance","weighted_avg_distance"]:
                        if result_store[dataset][bf][metric] < result_store[dataset]["best"][metric]:
                            result_store[dataset]["sbest"][metric] = result_store[dataset]["best"][metric]
                            result_store[dataset]["best"][metric] = result_store[dataset][bf][metric]
                        elif result_store[dataset][bf][metric] < result_store[dataset]["sbest"][metric]:
                            result_store[dataset]["sbest"][metric] = result_store[dataset][bf][metric]
            elif metric in ["non_one_avg_score_mean", "non_one_avg_max_score_mean"]:
                result_store[dataset]["best"][metric] = np.inf
                result_store[dataset]["sbest"][metric] = np.inf
                for bf in boundary_functions:
                    if bf not in ["max_distance","weighted_avg_distance"]:
                        if abs(result_store[dataset][bf][metric]) < abs(result_store[dataset]["best"][metric]):
                            result_store[dataset]["sbest"][metric] = result_store[dataset]["best"][metric]
                            result_store[dataset]["best"][metric] = result_store[dataset][bf][metric]
                        elif abs(result_store[dataset][bf][metric]) < abs(result_store[dataset]["sbest"][metric]):
                            result_store[dataset]["sbest"][metric] = result_store[dataset][bf][metric]
            else:
                result_store[dataset]["best"][metric] = -1*np.inf
                result_store[dataset]["sbest"][metric] = -1*np.inf
                for bf in boundary_functions:
                    if bf not in ["max_distance", "weighted_avg_distance"]:
                        if result_store[dataset][bf][metric] > result_store[dataset]["best"][metric]:
                            result_store[dataset]["sbest"][metric] = result_store[dataset]["best"][metric]
                            result_store[dataset]["best"][metric] = result_store[dataset][bf][metric]
                        elif result_store[dataset][bf][metric] > result_store[dataset]["sbest"][metric]:
                            result_store[dataset]["sbest"][metric] = result_store[dataset][bf][metric]

    #print(result_store)

    table_str += "\\\\\\midrule\n"

    if "non_one_final_score_std" in metrics:
        metrics.remove("non_one_final_score_std")

    for bf in boundary_functions:
        if bf in ["max_distance", "weighted_avg_distance"] and not markdown:
            table_str += "\\cellcolor{gray!25}"
        table_str += boundary_name_table[bf]
        for dataset in datasets:
            for metric in metrics:
                table_str += " & "
                if bf in ["max_distance", "weighted_avg_distance"] and not markdown:
                    table_str += "\\cellcolor{gray!25}"
                value = result_store[dataset][bf][metric]

                if metric == "non_one_final_score_mean":
                    std = result_store[dataset][bf]["non_one_final_score_std"]

                if value == np.inf:
                    value_str = "$\\infty$"
                elif value == np.nan or value == float("nan") or str(value) == "nan":
                    value_str = "nan"
                else:
                    if metric == "non_one_final_score_mean":
                        value_str = "\\textcolor{metareviewer}{"
                        value_str += f"{round(value*100)} $\\pm$ {round(std*100)}"
                        value_str += "}"
                    else:
                        value_str = "\\textcolor{other}{"
                        value_str += f"{round(value*100)}"
                        value_str += "}"
                needs_closure = False
                if value == result_store[dataset]["best"][metric]:
                    if bf not in ["max_distance", "weighted_avg_distance"]:
                        if not markdown:
                            table_str += "\\textbf{"
                        else:
                            table_str += "**"
                        needs_closure = True
                elif value == result_store[dataset]["sbest"][metric]:
                    if bf not in ["max_distance", "weighted_avg_distance"]:
                        if not markdown:
                            table_str += "\\underline{"
                        else:
                            table_str += "*"
                        needs_closure = True



                table_str += value_str

                if needs_closure:
                    if not markdown:
                        table_str += "}"
                    else:
                        table_str += "*"
        table_str += "\\\\\n"


    table_str += "\\bottomrule\n"
    table_str += "\\end{tabular}}\n\\end{table*}"
    return table_str


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--table_type', default="denstream", type=str, help='Type of Table')
    parser.add_argument('--markdown', default=0, type=int, help='Use Markdown')
    args = parser.parse_args()

    args.markdown = args.markdown == 1

    table_type = args.table_type

    if not os.path.exists("tables"):
        os.makedirs("tables", exist_ok=True)

    if table_type == "exemplar":
        datasets = ["filled", "ring", "long", "long_angle", "multi", "lopside"]
        nums = [10,100]
        output_file = open("tables/exemplar_table.tex", "w")
        table = exemplar_table_maker(table_type, datasets, nums)
        output_file.write(table)
    elif table_type == "population" or table_type == "metrics" or table_type == "inc_var":
        datasets = ["mirs", "starlightcurves", "pendigits", "electricity", "adult", "iabrupt", "kddcup99", "covertype"]
        #datasets = ["complex8"]
        output_file = open(f"tables/{table_type}_table.tex", "w")
        table = population_table_maker(table_type, datasets, [5, 10, 25], [10, 5, 2])
        output_file.write(table)
    elif table_type in ["clustream", "denstream"]:

        table_metrics = ["purity", "temporal_silhouette", "non_one_avg_max_score_mean", "non_one_final_score"]

        datasets = ["mirs", "starlightcurves", "pendigits", "electricity", "adult", "iabrupt", "kddcup99", "covertype"]

        if table_type == "clustream":
            boundaries = ["weighted_avg_distance",
                            "max_distance",
                          "normed_deviation",
                          "max_deviation",
                          "average_deviation", "rootd_normed_deviation",
                          "normed_features", "summed_feature",
                          "closest_mc",
                          "eps",
                          "last_10_avg",
                          "last_10_max",
                          "latest_avg",
                          #"latest_avg_post",

                          ]
            output_file = open("tables/clustream_table.tex", "w")
        else:
            output_file = open("tables/denstream_table.tex", "w")
            boundaries = ["weighted_avg_distance",
                          "max_distance",
                          "normed_deviation",
                          "max_deviation",
                          "average_deviation", "rootd_normed_deviation",
                          "normed_features", "summed_feature",
                          "closest_mc",
                          "last_10_avg",
                          "last_10_max",
                          "latest_avg",
                          #"latest_avg_post",
                         # "latest_max",
                          "latest_max_post",
                          "update_weight",
                          "update_weight_min"
                          ]

        table_str = main_table(table_type, table_metrics, boundaries, datasets, args.markdown)
        output_file.write(table_str)
    else:
        raise NotImplementedError
    output_file.close()

