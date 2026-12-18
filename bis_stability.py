import argparse
import os.path
import traceback

import numpy as np
from matplotlib import pyplot as plt
from pandas.core.window import online

from datahandler import load_data
from run_grid_config import get_hp_spaces

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="pendigits", type=str, help='Dataset')
    parser.add_argument('--online', default="clustream", type=str, help='Online Method')
    parser.add_argument('--batch', default=1000, type=int, help='Batch Size for Stream Evaluation')
    parser.add_argument('--config_count', default=50, type=int, help='Configuration number per hyperparameter')
    parser.add_argument('--secondary', default=100, type=float, help='Secondary HP value (mu for DenStream, q for Clustream)')

    args = parser.parse_args()

    plt.rcParams.update({'font.size': 20})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]


    # https://phyletica.org/matplotlib-fonts/
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    args.beta = 0.2
    args.b = 2
    args.l = 0.25
    args.delta = 1000
    args.one_mbf = 1.0
    args.eps = 0.16
    args.mu = 10.0
    args.processing = "online"
    args.init_size = 1000

    print(args, flush=True)

    stream, labels = load_data(args.ds)
    if args.online == "denstream":
        hps = get_hp_spaces(args.online, len(stream[0]), args.config_count)
        unique_sizes = np.unique(hps[:, 0])
    elif args.online == "clustream":
        hps = get_hp_spaces(args.online, len(stream[0]), args.config_count)
        unique_sizes = np.unique(hps[:, 0])

    colors = {}
    colors["average_distance"] = "black"
    colors["normed_deviation"] = "#88CCEE"
    colors["max_deviation"] = "#CC6677"
    colors["average_deviation"] = "#DDCC77"
    colors["normed_features"] = "#117733"
    colors["closest_mc"] = "#332288"
    colors["fixed"] = "#AA4499"
    colors["average_distance_10"] = "#44AA99"
    colors["average_distance_100"] = "#999933"
    colors["average_distance_1000"] = "#882255"
    colors["latest_avg"] = "#661100"
    colors["weighted_update"] = "#6699CC"
    colors["true_avg"] = "black"
    colors["last_10_avg"] = "#44AA99"

    boundary_methods = ["average_deviation", "max_deviation", "normed_features", "latest_avg", "normed_deviation"]
    eval_path = "eval_files" if os.path.exists("eval_files") else "eval"
    plt.figure(figsize=(8, 3))
    first = True
    for boundary_method in boundary_methods:
        skip = False
        mean_scores = []
        std_scores = []
        for size in unique_sizes:
            try:
                if args.online == "denstream":
                    name = f"{args.ds}_o{args.online}_bt{boundary_method}_b{args.batch}_i{args.init_size}_e{size}_m{args.secondary}"
                elif args.online == "clustream":
                    name = f"{args.ds}_o{args.online}_bt{boundary_method}_b{args.batch}_q{float(args.secondary)}_m{size}_e{args.eps}_d{args.delta}"
                results = np.load(f"{eval_path}/{name}/{args.processing}_eval_{name}_full.npy", allow_pickle=True).item()
                mean_scores.append(results["non_one_final_score_mean"])
                std_scores.append(results["non_one_final_score_std"])
                if first:
                    first = False
                    print(results.keys())
            except:
                print(traceback.format_exc(), flush=True)
                skip = True
                break
        mean_scores = np.array(mean_scores)
        std_scores = np.array(std_scores)
        plt.fill_between(unique_sizes, mean_scores - std_scores, mean_scores + std_scores, color=colors[boundary_method], alpha=0.1)
        plt.plot(unique_sizes, mean_scores, label=boundary_method, color=colors[boundary_method])
    if args.online == "denstream":
        plt.axvline(0.16, color="black", linestyle="dashed")
    elif args.online == "clustream":
        plt.axvline(2.0, color="black", linestyle="dashed")
    #plt.legend()
    if not os.path.exists("stability_figs"):
        os.makedirs("stability_figs", exist_ok=True)
    plt.ylabel("aBIS")
    plt.xlim(unique_sizes[0], unique_sizes[-1])
    if args.online == "denstream":
        plt.xlabel("boundary limit $\\epsilon$")
    elif args.online == "clustream":
        plt.xlabel("boundary factor $\\tau$")

    plt.savefig(f"stability_figs/stability_{args.ds}_{args.online}_final_score_{args.secondary}.pdf", bbox_inches="tight")
    plt.show()