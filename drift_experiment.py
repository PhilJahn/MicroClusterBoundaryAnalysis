import math
import os

import numpy as np
from matplotlib import pyplot as plt

import utils
from boundary_handler import get_inc_average_distance, get_unweighted_avg_distance, get_normed_deviation, \
    get_average_deviation, get_max_deviation, get_normed_feature_boundary, get_weight_update_boundary, \
    get_weighted_avg_distance

if __name__ == '__main__':
    num = 100
    data_1 = np.array(list(range(num))) / np.sqrt(2)
    data_2 = [0.5] * num
    data = np.array(list(zip(data_1, data_1, data_2)))

    cf1 = np.zeros(3)
    cf2 = np.zeros(3)
    n = 0

    plt.rcParams.update({'font.size': 28})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    # https://phyletica.org/matplotlib-fonts/
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    # https://stackoverflow.com/questions/57153428/r-plot-color-combinations-that-are-colorblind-accessible
    # "#88CCEE", "#CC6677", "#DDCC77", "#117733", "#332288", "#AA4499", #44AA99", "#999933", "#882255", "#661100", "#6699CC", "#888888"
    colors = {}
    colors["true_avg"] = "black"
    colors["normed_deviation"] = "#88CCEE"
    colors["max_deviation"] = "#CC6677"
    colors["average_deviation"] = "#DDCC77"
    colors["normed_features"] = "#117733"
    colors["fixed"] = "#AA4499"
    colors["last10"] = "#44AA99"
    colors["last25"] = "#999933"
    colors["inc_avg"] = "#661100"
    colors["wub"] = "#6699CC"


    dists = {}
    dists["inc_avg"] = []
    dists["true_avg"] = []
    dists["normed_deviation"] = []
    dists["average_deviation"] = []
    dists["max_deviation"] = []
    dists["normed_features"] = []
    dists["wub"] = []
    dists["last10"] = []
    dists["last25"] = []

    for i in range(len(data)):
        cf1 += data[i]
        cf2 += data[i]**2
        n += 1
        print(n, len(data[:i+1]))
        center = cf1/n
        dists["inc_avg"].append(float(get_inc_average_distance(data[:i+1])))
        dists["normed_deviation"].append(float(get_normed_deviation(cf1=cf1, cf2=cf2, n=n)))
        dists["average_deviation"].append(float(get_average_deviation(cf1=cf1, cf2=cf2, n=n)))
        dists["max_deviation"].append(float(get_max_deviation(cf1=cf1, cf2=cf2, n=n)))

        normed_features = get_normed_feature_boundary(cf1=cf1, cf2=cf2, n=n)
        if math.isnan(normed_features):
            normed_features = 0
        dists["normed_features"].append(float(normed_features))
        dists["last10"].append(float(get_unweighted_avg_distance(data[max(i-9,0):i+1], center)))
        dists["last25"].append(float(get_unweighted_avg_distance(data[max(i-24,0):i+1], center)))

        dists["wub"].append(float(get_weight_update_boundary(data[:i+1], 0.001, 0.001)))

        dists["true_avg"].append(float(get_unweighted_avg_distance(data[:i+1], center)))

    print(dists)

    plt.figure(figsize=(18, 3))
    boundary_types = ["true_avg", "normed_deviation", "average_deviation", "max_deviation", "normed_features", "last10", "last25", "inc_avg", "wub"]
    for key in boundary_types:
        #plt.plot(np.arange(num-1) + 2, ((np.array(dists[key]) - np.array(dists["true_avg"])) / (np.array(dists[key]) + np.array(dists["true_avg"])))[1:], label=key, color=colors[key], lw=4)
        plt.plot(np.arange(num - 1) + 2, (
                (np.array(dists[key]) - np.array(dists["true_avg"])) / np.max([np.array(dists[key]),
                                                                              np.array(dists["true_avg"])], axis=0))[1:],
                label=key, color=colors[key], lw=4)
    #plt.title("Continuous Drift")
    #plt.legend(ncol=3)

    plt.xlim(0,100)
    plt.xlabel("Number of inserted instances")
    plt.ylabel("Boundary\nInconsistency\nScore")
    if not os.path.exists(f"figures/"):
        os.makedirs(f"figures/", exist_ok=True)
    plt.savefig(f"figures/drift_figure_{data.shape}.pdf", bbox_inches="tight")
    plt.show()


    dists = {}
    dists["inc_avg"] = []
    dists["true_avg"] = []
    dists["normed_deviation"] = []
    dists["average_deviation"] = []
    dists["max_deviation"] = []
    dists["normed_features"] = []
    dists["wub"] = []
    dists["last10"] = []
    dists["last25"] = []

    l = 2**-0.25
    print(l)
    cf1 = np.zeros(3)
    cf2 = np.zeros(3)
    n = 0
    dist_sum = 0
    for i in range(len(data)):
        if i > 0:
            dist_sum = dist_sum * l + utils.distance_calc(cf1/n, data[i], dist="euclidean")

        cf1 = cf1 * l + data[i]
        cf2 = cf2 * l + data[i]**2
        n = n * l + 1
        center = cf1/n

        dists["inc_avg"].append(dist_sum/n)
        dists["normed_deviation"].append(float(get_normed_deviation(cf1=cf1, cf2=cf2, n=n)))
        dists["average_deviation"].append(float(get_average_deviation(cf1=cf1, cf2=cf2, n=n)))
        dists["max_deviation"].append(float(get_max_deviation(cf1=cf1, cf2=cf2, n=n)))

        normed_features = get_normed_feature_boundary(cf1=cf1, cf2=cf2, n=n)
        if math.isnan(normed_features):
            normed_features = 0
        dists["normed_features"].append(float(normed_features))
        print(len(data[max(i-10,0):i+1]))

        weights_all = [l**i for i in range(len(data[:i+1]))]
        weights_all.reverse()
        print(weights_all, len(weights_all))
        weights_10 = weights_all[-10:]
        print(weights_10, len(weights_10), len(data[max(i-9,0):i+1]))
        weights_25 = weights_all[-25:]

        dists["last10"].append(float(get_weighted_avg_distance(data[max(i-9,0):i+1], center, weights_10)))
        dists["last25"].append(float(get_weighted_avg_distance(data[max(i-24,0):i+1], center, weights_25)))


        dists["wub"].append(float(get_weight_update_boundary(data[:i+1], 0.001, 0.001)))

        dists["true_avg"].append(float(get_weighted_avg_distance(data[:i+1], center, weights_all)))

    print(dists)


    plt.figure(figsize=(18, 3))
    boundary_types = ["true_avg", "normed_deviation", "average_deviation", "max_deviation", "normed_features", "last10", "last25", "inc_avg", "wub"]
    for key in boundary_types:
        print(key)
        #plt.plot(np.arange(num-1) + 2, ((np.array(dists[key]) - np.array(dists["true_avg"])) / (np.array(dists[key]) + np.array(dists["true_avg"])))[1:], label=key, color=colors[key], lw=4)
        plt.plot(np.arange(num - 1) + 2, (
                (np.array(dists[key]) - np.array(dists["true_avg"])) / np.max([np.array(dists[key]),
                                                                              np.array(dists["true_avg"])], axis=0))[1:],
                label=key, color=colors[key], lw=4)

    #plt.title("Continuous Drift with exponential aging")
    #plt.legend(ncol=3)

    plt.xlim(0,100)

    plt.xlabel("Number of inserted instances")
    plt.ylabel("Boundary\nInconsistency\nScore")
    plt.savefig(f"figures/drift_figure_{data.shape}_aging_{l}.pdf", bbox_inches="tight")
    plt.show()


    plt.rcParams.update({'font.size': 24})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    plt.figure(figsize=(18, 2))


    boundary_types = ["true_avg", "normed_deviation", "max_deviation", "average_deviation", "normed_features", "last10", "last25", "inc_avg", "wub"]
    boundary_names = {}
    boundary_names["true_avg"] = "ADB ($|W|=$ all)"
    boundary_names["normed_deviation"] = "Post-Norm"
    boundary_names["max_deviation"] = "Post-Max"
    boundary_names["average_deviation"] = "Post-Avg"
    boundary_names["normed_features"] = "Pre-Norm"
    boundary_names["last10"] =  "ADB ($|W|=$ 10)"
    boundary_names["last25"] =  "ADB ($|W|=$ 25)"
    boundary_names["inc_avg"] = "IADB"
    boundary_names["wub"] = "WUB"




    for key in boundary_types:
        plt.plot(0, 1000, label=boundary_names[key], color=colors[key], lw=8)
    plt.legend(framealpha=1.0, edgecolor="black", ncols=5)
    plt.axis("off")
    plt.savefig("figures/drift_legend.pdf", bbox_inches='tight')
    plt.show()