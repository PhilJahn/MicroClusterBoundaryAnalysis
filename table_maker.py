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

dataset_name_table = {}
dataset_name_table["filled"] = "Circle"
dataset_name_table["ring"] = "Ring"
dataset_name_table["long"] = "Ellipse"
dataset_name_table["long_angle"] = "Angled Ellipse"
dataset_name_table["square"] = "Square"
dataset_name_table["multi"] = "Two Modes"
dataset_name_table["lopside"] = "Lopsided"
dataset_name_table["bone"] = "Bone"

boundaries = ["avg_dev", "max_dev", "norm_dev", "dnorm_dev", "norm_feature", "sum_feature"]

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



    table_str += "\\end{tabular}\n\\end{table*}"

    return table_str

if __name__ == "__main__":
    table_type = "exemplar"
    if table_type == "exemplar":
        datasets = ["filled", "ring", "long", "long_angle", "multi", "lopside"]
        nums = [10,100]
        print(exemplar_table_maker(table_type, datasets, nums))