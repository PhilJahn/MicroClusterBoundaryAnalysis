import argparse
import math

import numpy as np
from matplotlib import pyplot as plt

from boundary_handler import get_true_max_distance, get_unweighted_avg_distance, get_normed_deviation, \
    get_max_deviation, get_average_deviation, get_inc_max_distance_post, get_inc_average_distance, \
    get_rootd_normed_deviation, get_normed_feature_boundary, get_summed_feature_boundary, get_weight_update_boundary, \
    get_squared_normed_feature_boundary
from mc_handler import make_exemplar

from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon, Wedge, Ellipse, FancyArrowPatch, FancyArrow
import matplotlib.colors



def make_exemplar_figure(exemplar, num):
    X = make_exemplar(exemplar, num, seed=0)

    X = X/100

    cf1 = np.sum(X, axis=0)
    cf2 = np.sum(X ** 2, axis=0)
    w = len(X)

    center = cf1 / w
    std = ((cf2 / w) - (cf1 / w) ** 2) ** 0.5

    boundary_types = ["average_distance","10_avg","inc_avg","normed_deviation","maximum_deviation","average_deviation","dnorm_deviation","norm_features","sum_features","inc_max", "maximum_distance",  "weighted_up"]
    print(len(boundary_types))

    fig = plt.figure(figsize=(10,10))

    plt.rcParams.update({'font.size': 40})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    # https://phyletica.org/matplotlib-fonts/
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    #colors = ["#006BA4", "#FF800E", "#ABABAB", "#595959", "#5F9ED1", "#C85200", "#003366", "#4d2210", "#898989", "#A2C8EC", "#FFBC79", "#CFCFCF"]

    # https://stackoverflow.com/questions/57153428/r-plot-color-combinations-that-are-colorblind-accessible
    # "#88CCEE", "#CC6677", "#DDCC77", "#117733", "#332288", "#AA4499", #44AA99", "#999933", "#882255", "#661100", "#6699CC", "#888888"

    colors = {}
    colors["average_distance"] = "black"
    colors["maximum_distance"] = "lightgray"
    colors["normed_deviation"] = "#88CCEE"
    colors["maximum_deviation"] = "#CC6677"
    colors["average_deviation"] = "#DDCC77"
    colors["norm_features"] = "#117733"
    colors["closest_mc"] = "#332288"
    colors["fixed"] = "#AA4499"
    colors["10_avg"] = "#44AA99"
    colors["dnorm_deviation"] = "darkblue"
    colors["inc_max"] = "orangered"
    colors["inc_avg"] = "#661100"
    colors["weighted_up"] = "#6699CC"
    colors["sum_features"] = "brown"
    colors["vector"] = "#888888"

    wedge = 360/len(boundary_types)
    plt.scatter(X[:,0], X[:,1], color="black", alpha=0.5)
    for i in range(len(boundary_types)):
        boundary = boundary_types[i]
        theta1 = wedge*(len(boundary_types) - i+2)
        theta2 = wedge*(len(boundary_types) - i+3)
        dist = None
        if boundary == "average_distance":
            dist = get_unweighted_avg_distance(X, center)
        elif boundary == "maximum_distance":
            dist = get_true_max_distance(X, center)
        elif boundary == "normed_deviation":
            dist = get_normed_deviation(cf2, cf1, w)
        elif boundary == "maximum_deviation":
            dist = get_max_deviation(cf2, cf1, w)
        elif boundary == "average_deviation":
            dist = get_average_deviation(cf2, cf1, w)
        elif boundary == "dnorm_deviation":
            dist = get_rootd_normed_deviation(cf2, cf1, w)
        elif boundary == "norm_features":
            dist = get_normed_feature_boundary(cf2, cf1, w)
        elif boundary == "sum_features":
            dist = get_summed_feature_boundary(cf2, cf1, w)
        elif boundary == "10_avg":
            dist = get_unweighted_avg_distance(X[-10:], center)
        elif boundary == "inc_avg":
            dist = get_inc_average_distance(X)
        elif boundary == "inc_max":
            dist = get_inc_max_distance_post(X)
        elif boundary == "weighted_up":
            dist = get_weight_update_boundary(X, 0.001, 0.001)
        print(boundary, dist)
        #https://stackoverflow.com/questions/29643352/converting-hex-to-rgb-value-in-python
        #color = matplotlib.colors.to_rgb(colors[boundary])
        #print(color)
        distwedge = Wedge(center, dist, theta1, theta2, width=dist, color=colors[boundary], alpha=0.7)
        plt.gca().add_patch(distwedge)

    avg_boundary = Circle(center, radius=get_unweighted_avg_distance(X, center), fill=False, linestyle="--", lw=5)
    plt.gca().add_patch(avg_boundary)

    plt.tight_layout()
    plt.xlim([center[0]-0.9,center[0]+0.8])
    plt.ylim([center[1]-0.8,center[1]+1])
    plt.text(center[0]+0.2, center[1]+0.8, "1", horizontalalignment='center')
    plt.text(center[0] + 0.70, center[1] + 0.80, "2", horizontalalignment='center')
    plt.text(center[0] + 0.70, center[1] + 0.20, "3", horizontalalignment='center')
    plt.text(center[0] + 0.70, center[1] - 0.20, "4", horizontalalignment='center')
    plt.text(center[0] + 0.70, center[1] - 0.70, "5", horizontalalignment='center')
    plt.text(center[0] + 0.20, center[1] - 0.70, "6", horizontalalignment='center')
    plt.text(center[0] - 0.20, center[1] + 0.80, "12", horizontalalignment='center')
    plt.text(center[0] - 0.80, center[1] + 0.80, "11", horizontalalignment='center')
    plt.text(center[0] - 0.80, center[1] + 0.20, "10", horizontalalignment='center')
    plt.text(center[0] - 0.80, center[1] - 0.20, "9", horizontalalignment='center')
    plt.text(center[0] - 0.80, center[1] - 0.70, "8", horizontalalignment='center')
    plt.text(center[0] - 0.20, center[1] - 0.70, "7", horizontalalignment='center')
    plt.plot([0+center[0],0+center[0]],[-1000+center[1],1000+center[1]], color ="black")
    plt.plot([-1000+center[0],1000+center[0]],[0+center[1],0+center[1]], color ="black")
    plt.plot([-1000+center[0],1000+center[0]],[-580+center[1],580+center[1]], color ="black")
    plt.plot([-1000+center[0],1000+center[0]],[-1750+center[1],1750+center[1]], color ="black")
    plt.plot([1000+center[0],-1000+center[0]],[-580+center[1],580+center[1]], color ="black")
    plt.plot([1000+center[0],-1000+center[0]],[-1750+center[1],1750+center[1]], color ="black")
    plt.savefig(f"exemplar_{exemplar}.pdf")
    plt.show()
    plt.close()


def make_motivation_figure(boundary, num):
    X = make_exemplar("long2", 1000, seed=0)



    cf1 = np.sum(X, axis=0)
    cf2 = np.sum(X ** 2, axis=0)
    w = len(X)

    center = cf1 / w
    std = ((cf2 / w) - (cf1 / w) ** 2) ** 0.5

    boundary_types = ["average_distance","10_avg","inc_avg","normed_deviation","maximum_deviation","average_deviation","dnorm_deviation","norm_features","sum_features","inc_max", "maximum_distance",  "weighted_up"]
    print(len(boundary_types))

    fig = plt.figure(figsize=(8,10))

    plt.rcParams.update({'font.size': 55})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    # https://phyletica.org/matplotlib-fonts/
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    # https://stackoverflow.com/questions/57153428/r-plot-color-combinations-that-are-colorblind-accessible
    # "#88CCEE", "#CC6677", "#DDCC77", "#117733", "#332288", "#AA4499", #44AA99", "#999933", "#882255", "#661100", "#6699CC", "#888888"

    colors = {}
    colors["average_distance"] = "black"
    colors["maximum_distance"] = "lightgray"
    colors["normed_deviation"] = "#88CCEE"
    colors["maximum_deviation"] = "#CC6677"
    colors["average_deviation"] = "#DDCC77"
    colors["norm_features"] = "#117733"
    colors["closest_mc"] = "#332288"
    colors["fixed"] = "#AA4499"
    colors["10_avg"] = "#44AA99"
    colors["dnorm_deviation"] = "darkblue"
    colors["inc_max"] = "orangered"
    colors["inc_avg"] = "#661100"
    colors["weighted_up"] = "#6699CC"
    colors["sum_features"] = "brown"
    colors["vector"] = "#888888"


    avg = get_unweighted_avg_distance(X, center)
    if boundary == "normed_deviation":
        dist = get_normed_deviation(cf2, cf1, w)
        color = "#88CCEE"
    elif boundary == "maximum_deviation":
        dist = get_max_deviation(cf2, cf1, w)
        color = "#CC6677"
    elif boundary == "average_deviation":
        dist = get_average_deviation(cf2, cf1, w)
        color= "#DDCC77"
    elif boundary == "norm_features":
        dist = get_normed_feature_boundary(cf2, cf1, w)
        if math.isnan(dist):
            dist = 0
            print(get_squared_normed_feature_boundary(cf2, cf1, w))
        color = "#117733"
    elif boundary == "10_avg":
        dist = get_unweighted_avg_distance(X[-10:], center)
        color = "#44AA99"
    elif boundary == "inc_avg":
        dist = get_inc_average_distance(X)
        color = "#661100"
    elif boundary == "weighted_up":
        dist = get_weight_update_boundary(X, 0.001, 0.001)
        color = "#6699CC"


    plt.axis("equal")
    if boundary == "vector":
        boundary_patch = Ellipse(center, width=std[0]*2, height=std[1]*2, fill=True, color="blue", angle=0)
        plt.gca().add_patch(boundary_patch)

    else:
        boundary_patch = Circle(center, radius=dist, fill=True, color=color)
        plt.gca().add_patch(boundary_patch)

    plt.ylim(-5, 105)
    #plt.xlim(20, 80)

    plt.scatter(X[:,0], X[:,1], color="black", alpha=0.5)
    avg_boundary = Circle(center, radius=avg, fill=False, linestyle="--", lw=5)
    plt.gca().add_patch(avg_boundary)
    plt.text(0, 110, num, horizontalalignment='center', fontsize ="large")

    if boundary == "vector":
        arrowx = FancyArrow(x=center[0], y=center[1], dx=std[0], dy=0, length_includes_head =True,
                           head_length=5, head_width=5, width=1.5,
                           color="orangered", alpha=0.8)
        arrowy = FancyArrow(x=center[0], y=center[1], dx=0, dy=std[1], length_includes_head =True,
                           head_length=5, head_width=5, width=1.5,
                           color="orangered", alpha=0.8)
        plt.gca().add_patch(arrowx)
        plt.gca().add_patch(arrowy)
        plt.text(center[0]+std[0]+27, center[1], f"${std[0]:.1f}$", horizontalalignment='center', fontsize="medium", color="orangered")
        plt.text(center[0]+22, center[1]+max(std[1]+5,avg+3), f"${std[1]:.1f}$", horizontalalignment='center', fontsize="medium", color="orangered")
        print(avg)
    else:
        arrow_dimlen = dist/(2**0.5)
        if boundary == "norm_features":
            actual_dist = get_squared_normed_feature_boundary(cf2, cf1, w)
            plt.text(center[0]+24, center[1]+42, "$\\sqrt{" + f"{actual_dist:.0f}" + "}$", horizontalalignment='center', fontsize="medium", color="orangered")
        else:
            arrow = FancyArrow(x=center[0], y=center[1], dx=arrow_dimlen, dy=arrow_dimlen, length_includes_head=True,
                               head_length=5, head_width=5, width=1.5,
                               color="orangered", alpha=0.8)
            plt.text(center[0]+max(arrow_dimlen+5,avg+3), center[1]+max(arrow_dimlen+1,avg-1), f"${dist:.1f}$", horizontalalignment='center', fontsize="medium", color="orangered")
            plt.gca().add_patch(arrow)

    plt.savefig(f"motivation_{boundary}.pdf", bbox_inches='tight')

    #plt.show()
    plt.close()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--figure_type', default="exemplar", type=str, help='Figure Type')
    args = parser.parse_args()

    figure_type = args.figure_type
    if figure_type == "motivation":
        make_motivation_figure(boundary="vector", num=1)
        make_motivation_figure(boundary="normed_deviation", num=2)
        #######make_motivation_figure(boundary="maximum_deviation", num=3)
        make_motivation_figure(boundary="average_deviation", num=3)
        make_motivation_figure(boundary="norm_features", num=4)
        make_motivation_figure(boundary="10_avg", num=5)
        #make_motivation_figure(boundary="inc_avg", num=7)
        #make_motivation_figure(boundary="weighted_up", num=8)
    elif figure_type == "exemplar":
        for exemplar in ["filled", "ring", "long", "long_angle", "multi", "lopside"]:
            make_exemplar_figure(exemplar, 1000)