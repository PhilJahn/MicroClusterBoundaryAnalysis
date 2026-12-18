import argparse
import os
import traceback

import numpy as np
from matplotlib import pyplot as plt

from datahandler import load_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="sensorstream", type=str, help='Dataset')
    parser.add_argument('--online', default="denstream", type=str, help='Online Method')
    parser.add_argument('--batch', default=1000, type=int, help='Batch Size for Stream Evaluation')
    args = parser.parse_args()

    metric_mean = "batch_mean_non_one_avg_max_abs_score"
    metric_std = "batch_std_non_one_avg_max_abs_score"

    args.init_size = 1000
    args.eps = 0.16
    if args.online == "denstream":
        args.mu = 10.0
    else:
        args.mu = 1.0
    args.mbf = 2.0
    args.max_mc = 100
    args.delta = 1000

    plt.rcParams.update({'font.size': 28})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    # https://phyletica.org/matplotlib-fonts/
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    stream, labels = load_data(args.ds)

    boundary_types = ["normed_deviation", "max_deviation", "average_deviation", "normed_features", "latest_avg"]

    # https://stackoverflow.com/questions/57153428/r-plot-color-combinations-that-are-colorblind-accessible
    # "#88CCEE", "#CC6677", "#DDCC77", "#117733", "#332288", "#AA4499", #44AA99", "#999933", "#882255", "#661100", "#6699CC", "#888888"
    colors = {}
    colors["true_avg"] = "black"
    colors["normed_deviation"] = "#88CCEE"
    colors["max_deviation"] = "#CC6677"
    colors["average_deviation"] = "#DDCC77"
    colors["normed_features"] = "#117733"
    colors["last_10_avg"] = "#44AA99"
    colors["latest_avg"] = "#661100"
    colors["wub"] = "#6699CC"

    plt.figure(figsize=(18,3))


    stream_batch_num = int(np.ceil(len(stream) / args.batch))
    plt.plot(np.arange(stream_batch_num, dtype=np.int64)+1, np.zeros(stream_batch_num), color=colors["true_avg"], ls="--")

    for boundary_type in boundary_types:
        if args.online == "denstream":
            name = f"{args.ds}_o{args.online}_bt{boundary_type}_b{args.batch}_i{args.init_size}_e{args.eps}_m{args.mu}"
        elif args.online == "clustream":
            name = f"{args.ds}_o{args.online}_bt{boundary_type}_b{args.batch}_q{args.max_mc}_m{args.mbf}_e{args.eps}_d{args.delta}"
        batch_ids = np.arange(0, len(stream), step=args.batch).tolist()
        batch_ids.append(len(stream))

        vals_mean = []
        vals_std = []
        for batch in range(len(batch_ids) -1):
            args.batch_id = batch
            try:
                batch_eval = np.load(f"eval_files/{name}/online_eval_{name}_{args.batch_id}.npy", allow_pickle=True).item()
                print(batch_eval)
                vals_mean.append(batch_eval[metric_mean])
                vals_std.append(batch_eval[metric_std])
            except:
                print(traceback.format_exc(), flush=True)
                print(name, args.batch_id, "not found")
                vals_mean.append(np.nan)
                vals_std.append(np.nan)

        print(vals_mean, vals_std)
        vals_mean = np.array(vals_mean)
        vals_std = np.array(vals_std)
        plt.fill_between(np.arange(len(batch_ids)-1, dtype=np.int64)+1, vals_mean-vals_std, vals_mean+vals_std, alpha=0.2, color=colors[boundary_type])
        plt.plot(np.arange(len(batch_ids)-1, dtype=np.int64)+1, vals_mean, color=colors[boundary_type])
        plt.scatter(np.arange(len(batch_ids)-1)+1, vals_mean, color=colors[boundary_type], s=5)
    plt.ylabel("aBIS")
    plt.xlabel("Batch Number")
    #https://stackoverflow.com/questions/52229875/how-to-force-matplotlib-to-show-values-on-x-axis-as-integers
    if not os.path.exists(f"figures/"):
        os.makedirs(f"figures/", exist_ok=True)
    plt.savefig(f"figures/batch_eval_figure_{args.ds}_{args.online}_abis.pdf", bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(18, 1))


    boundary_types = ["normed_deviation", "max_deviation", "average_deviation", "normed_features", "latest_avg"]
    boundary_names = {}
    boundary_names["true_avg"] = "ADB ($|W|=$ all)"
    boundary_names["normed_deviation"] = "Post-Norm"
    boundary_names["max_deviation"] = "Post-Max"
    boundary_names["average_deviation"] = "Post-Avg"
    boundary_names["normed_features"] = "Pre-Norm"
    boundary_names["latest_avg"] = "IADB"
    boundary_names["wub"] = "WUB"

    for key in boundary_types:
        plt.plot(0, 1000, label=boundary_names[key], color=colors[key], lw=8)
    plt.legend(framealpha=1.0, edgecolor="black", ncols=5)
    plt.axis("off")
    plt.savefig("figures/batch_legend.pdf", bbox_inches='tight')
    plt.show()