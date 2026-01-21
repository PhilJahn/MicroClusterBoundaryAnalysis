import ast
import os
from copy import copy

import numpy as np

from boundary_handler import get_true_max_distance, get_true_avg_distance, get_max_deviation, get_average_deviation, \
    get_normed_deviation, get_rootd_normed_deviation, get_normed_feature_boundary, get_squared_normed_feature_boundary, \
    get_summed_feature_boundary, get_squared_summed_feature_boundary
from mc_handler import make_exemplar


boundary_name_table = {}
boundary_name_table["tmax"] = "Max. Distance"
boundary_name_table["tavg"] = "Avg. Distance"
boundary_name_table["avg_dev"] = "Avg. Deviation"
boundary_name_table["max_dev"] = "Max. Deviation"
boundary_name_table["norm_dev"] = "Norm. Deviation"
boundary_name_table["dnorm_dev"] = "$\\sqrt{d}$-Norm. Deviation"
boundary_name_table["norm_feature"] = "Norm. Feature"
boundary_name_table["sum_feature"] = "Sum. Feature"

boundaries = ["average_deviation", "max_deviation", "normed_deviation", "rootd_normed_deviation",
                          "normed_features", "summed_feature", "vector", "normal_distribution",
                          "radial_normal_distribution", "cauchy_distribution",
                          "t2_distribution", "t3_distribution", "t4_distribution", "closest_mc", "eps", "max_distance",
                          "latest_max", "avg_distance", "lastest_avg", "inb"]
boundary_name_table["max_distance"] = "Max. Dist."
boundary_name_table["avg_distance"] = "Avg. Dist."
boundary_name_table["average_deviation"] = "Avg. Dev."
boundary_name_table["max_deviation"] = "Max. Dev."
boundary_name_table["normed_deviation"] = "Norm. Dev."
boundary_name_table["rootd_normed_deviation"] = "$\\sqrt{d}$-Norm. Dev."
boundary_name_table["normed_features"] = "Norm. F."
boundary_name_table["summed_feature"] = "Sum. F."
boundary_name_table["closest_mc"] = "Closest MC"
boundary_name_table["eps"] = "Fixed"
boundary_name_table["vector"] = "Vec. Dev."
boundary_name_table["inb"] = "INB"
boundary_name_table["latest_max"] = "Inc. Max. Dist."
boundary_name_table["latest_avg"] = "Inc. Avg. Dist."
boundary_name_table["normal_distribution"] = "MVND"
boundary_name_table["radial_normal_distribution"] = "RMVND"
boundary_name_table["cauchy_distribution"] = "MVTD-1"
boundary_name_table["t2_distribution"] = "MVTD-2"
boundary_name_table["t3_distribution"] = "MVTD-3"
boundary_name_table["t4_distribution"] = "MVTD-4"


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
dataset_name_table["adult"] = "Adult"
dataset_name_table["complex9"] = "C.-9"
dataset_name_table["complex8"] = "C.-8"
dataset_name_table["densired2"] = "D.-2"
dataset_name_table["densired5"] = "D.-5"
dataset_name_table["densired10"] = "D.-10"
dataset_name_table["densired50"] = "D.-50"
dataset_name_table["densired100"] = "D.-100"
dataset_name_table["pendigits"] = "PenD."
dataset_name_table["har"] = "HAR"
dataset_name_table["electricity"] = "Elc."
dataset_name_table["hyper"] = "HP"
dataset_name_table["rbfm"] = "RBFM"
dataset_name_table["kddcup"] = "KDD99"
dataset_name_table["covertype"] = "Cov."

metric_name_table = {}
metric_name_table["ts_score_clu"] = "TS"
metric_name_table["cmm_alt"] = "CMM"
metric_name_table["purity"] = "Prt."
metric_name_table["mean_diff_avg"] = "Diff. Avg."
metric_name_table["mean_diff_max"] = "Diff. Max."
metric_name_table["mean_diff_avg_all"] = "Diff. Avg.+"
metric_name_table["mean_diff_max_all"] = "Diff. Max.+"
metric_name_table["coverage_ratio"] = "CR"
metric_name_table["mc_silhouette"] = "MCS"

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

def exemplar_table_maker(table_name, datasets, nums):
    table_str = ""
    table_values = {}
    for xname in datasets:
        table_values[xname] = {}
        for num in nums:
            table_values[xname][num] = {}
            exemplar = make_exemplar(xname, num, seed=1)
            table_values[xname][num]["tmax"] = get_true_max_distance(exemplar)
            true_avg = get_true_avg_distance(exemplar)
            table_values[xname][num]["tavg"] = true_avg
            table_values[xname][num]["avg_dev"] = get_average_deviation(exemplar)
            table_values[xname][num]["max_dev"] = get_max_deviation(exemplar)
            table_values[xname][num]["norm_dev"] = get_normed_deviation(exemplar)
            table_values[xname][num]["dnorm_dev"] = get_rootd_normed_deviation(exemplar)
            table_values[xname][num]["norm_feature"] = get_normed_feature_boundary(exemplar)
            table_values[xname][num]["sq_norm_feature"] = get_squared_normed_feature_boundary(exemplar)
            table_values[xname][num]["sum_feature"] = get_summed_feature_boundary(exemplar)
            table_values[xname][num]["sq_sum_feature"] = get_squared_summed_feature_boundary(exemplar)

            best_difference = np.inf
            second_best_difference = np.inf
            best_distance = 0
            second_best_distance = 0

            for boundary in boundaries:
                distance = table_values[xname][num][boundary]
                if abs(distance - true_avg) < best_difference:
                    second_best_difference = best_difference
                    best_difference = abs(distance - true_avg)
                    second_best_distance = best_distance
                    best_distance = distance
                elif abs(distance - true_avg) < second_best_difference:
                    second_best_difference = best_difference
                    second_best_distance = distance
            table_values[xname][num]["best"] = best_distance
            table_values[xname][num]["second_best"] = second_best_distance

            #print(table_values[xname][num])

    table_str += "\\begin{table*}\n\\caption"
    table_str += "{Behaviors for Micro-Cluster Exemplars}\n"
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
    boundaries_plus.extend(copy(boundaries))
    for boundary_name in boundaries_plus:
        table_str += boundary_name_table[boundary_name]
        for xname in datasets:
            for num in nums:
                table_str += " & "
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

def main_table(table_type, online, metrics, boundary_functions, datasets):
    table_str = ""
    table_str += "\\begin{table*}\n\\caption{"
    table_str += f"Performance of different Boundary Functions for {table_desc_table[table_type]} for {online_desc_table[online]}"
    table_str += "}\n\\label{tab:"
    table_str += f"{online}_{table_type}"
    table_str += "}\n"
    table_str += "\\begin{tabular}{r"
    for _ in datasets:
        table_str += "|"
        for _ in metrics:
            table_str += "c"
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

    result_store = {}
    for boundary_function in boundary_functions:
        if boundary_function in ["normal_distribution",
                          "radial_normal_distribution", "cauchy_distribution",
                          "t2_distribution", "t3_distribution", "t4_distribution"]:
            online_name = "probclustream"
            boundary_name = boundary_function
        elif boundary_function == "inb":
            online_name = "inbclustream"
            boundary_name = "normed_deviation"
        elif boundary_function == "vector":
            online_name = "vecclustream"
            boundary_name = "normed_deviation"
        else:
            online_name = online
            boundary_name = boundary_function
        mbf = 2.0
        m = 10.0
        eps = 0.16
        suffix = f"b1000_i100_e{eps}_m{m}_mbf{mbf}_mc100_obtclosest_mc"

        cluster_metrics = ["ari", "nmi", "acc", "cmm", "purity", "davies_bouldin", "cmm_alt", "clunum"]

        for dataset in datasets:
            if dataset not in result_store.keys():
                result_store[dataset] = {}
            result_store[dataset][boundary_function] = {}
            experiment_file_name = f"experiment_results/{dataset}_o{online_name}_bt{boundary_name}_{suffix}.txt"
            not_exists = False
            if os.path.exists(experiment_file_name):
                with open(experiment_file_name, "r") as experiment_file:
                    lines = experiment_file.readlines()
                    if len(lines) > 0:
                        final_line = lines[-1]
                        final_line = final_line.split(";")
                        if final_line[0] != "Full":
                            not_exists = True
                        else:
                            results = final_line[1].replace("{","").replace("}","").split(",")
                            metric_values = {}
                            for i in range(len(results)):
                                pair = results[i].replace(" ", "").replace("'","").split(":")
                                if pair[1].replace('e','',1).replace('.','',1).replace('-','',2).isnumeric():
                                    metric_values[pair[0]] = float(pair[1])
                                elif pair[1] == "inf":
                                    metric_values[pair[0]] = np.inf
                                elif pair[1] == "nan":
                                    metric_values[pair[0]] = np.nan
                                else:
                                    metric_values[pair[0]] = pair[1]
                            for metric in metrics:
                                if table_type == "online" and metric in cluster_metrics:
                                    metric_prefix = "assignment_batch_"
                                    metric_suffix = ""
                                elif table_type == "dbscan" and metric in cluster_metrics:
                                    metric_prefix = f"dbscan{int(eps*100)}_{m}_batch"
                                    metric_suffix = ""
                                elif table_type == "kmeans" and metric in cluster_metrics:
                                    metric_prefix = f"kmeans_batch"
                                    metric_suffix = "_mean"
                                else:
                                    metric_prefix = ""
                                    metric_suffix = ""
                                metric_str = metric_prefix + metric + metric_suffix
                                result_store[dataset][boundary_function][metric] = metric_values[metric_str]
                    else:
                        not_exists = True


            else:
                not_exists = True

            if not_exists:
                for metric in metrics:
                    result_store[dataset][boundary_function][metric] = np.nan
    for dataset in datasets:
        result_store[dataset]["best"] = {}
        result_store[dataset]["sbest"] = {}
        for metric in metrics:
            if metric in ["davies_bouldin", "mean_diff_max", "mean_diff_max_all", "mean_diff_avg", "mean_diff_avg_all"]:
                result_store[dataset]["best"][metric] = np.inf
                result_store[dataset]["sbest"][metric] = np.inf
                for bf in boundary_functions:
                    if result_store[dataset][bf][metric] < result_store[dataset]["best"][metric]:
                        result_store[dataset]["sbest"][metric] = result_store[dataset]["best"][metric]
                        result_store[dataset]["best"][metric] = result_store[dataset][bf][metric]
                    elif result_store[dataset][bf][metric] < result_store[dataset]["sbest"][metric]:
                        result_store[dataset]["sbest"][metric] = result_store[dataset][bf][metric]
            else:
                result_store[dataset]["best"][metric] = -1*np.inf
                result_store[dataset]["sbest"][metric] = -1*np.inf
                for bf in boundary_functions:
                    if result_store[dataset][bf][metric] > result_store[dataset]["best"][metric]:
                        result_store[dataset]["sbest"][metric] = result_store[dataset]["best"][metric]
                        result_store[dataset]["best"][metric] = result_store[dataset][bf][metric]
                    elif result_store[dataset][bf][metric] > result_store[dataset]["sbest"][metric]:
                        result_store[dataset]["sbest"][metric] = result_store[dataset][bf][metric]

    #print(result_store)

    table_str += "\\\\\\midrule\n"

    for bf in boundary_functions:
        table_str += boundary_name_table[bf]
        for dataset in datasets:
            for metric in metrics:
                table_str += " & "
                value = result_store[dataset][bf][metric]
                if value == np.inf:
                    value_str = "$\\infty$"
                elif value == np.nan or value == float("nan") or str(value) == "nan":
                    value_str = "-"
                else:
                    value_str = f"{value:0.3f}"
                needs_closure = False
                if value == result_store[dataset]["best"][metric]:
                    table_str += "\\textbf{"
                    needs_closure = True
                elif value == result_store[dataset]["sbest"][metric]:
                    table_str += "\\underline{"
                    needs_closure = True

                table_str += value_str

                if needs_closure:
                    table_str += "}"
        table_str += "\\\\\n"


    table_str += "\\bottomrule\n"
    table_str += "\\end{tabular}\n\\end{table*}"
    return table_str


if __name__ == "__main__":
    table_type = "online"
    table_online = "denstream"

    if table_type == "exemplar":
        datasets = ["filled", "ring", "long", "long_angle", "multi", "lopside"]
        nums = [10,100]
        print(exemplar_table_maker(table_type, datasets, nums))
    elif table_type == "online":
        if table_online == "clustream":
            boundaries = ["average_deviation", "max_deviation", "normed_deviation", "rootd_normed_deviation",
                          "normed_features", "summed_feature", "vector", "normal_distribution",
                          "radial_normal_distribution", "cauchy_distribution",
                          "t2_distribution", "t3_distribution", "t4_distribution", "closest_mc", "eps", "max_distance",
                          "latest_max", "avg_distance", "latest_avg", "inb"
                          ]
            #boundaries = ["normed_deviation"]
        elif table_online == "denstream":
            boundaries = ["average_deviation", "max_deviation", "normed_deviation", "rootd_normed_deviation",
                          "normed_features", "summed_feature", "closest_mc", "max_distance",
                          "latest_max", "avg_distance", "latest_avg"]
        datasets = ["pendigits", "har", "electricity", "adult", "kddcup", "covertype"]
        #table_metrics = ["purity", "cmm_alt", "ts_score_clu"]
        table_metrics = ["mean_diff_avg_all", "coverage_ratio", "mc_silhouette"]
        table_str = main_table(table_type, table_online, table_metrics, boundaries, datasets)
        print(table_str)
