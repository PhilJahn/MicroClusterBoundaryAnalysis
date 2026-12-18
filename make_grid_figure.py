import argparse
import os

import numpy as np
from matplotlib import pyplot as plt
from pandas.core.window import online

import utils
from clustream import CluStream
from datahandler import load_data
from denstream import DenStream
from run_grid_config import get_hp_spaces
from run_methods import run_methods


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', default="pendigits", type=str, help='Dataset')
    parser.add_argument('--online', default="denstream", type=str, help='Online Method')
    parser.add_argument('--batch', default=1000, type=int, help='Batch Size for Stream Evaluation')
    parser.add_argument('--init_size', default=1000, type=int, help='Initialization Size/Speed')
    parser.add_argument('--config_count', default=50, type=int, help='Configuration number per hyperparameter')
    parser.add_argument('--metric', default="ari", type=str, help='Metric to display')
    parser.add_argument('--boundary_type', default='normed_features', type=str, help='Boundary Type')
    args = parser.parse_args()

    args.beta = 0.2
    args.b = 2
    args.l = 0.25
    args.delta = 1000.0
    args.one_mbf = 1.0
    args.eps = 0.16
    args.processing = "offline"

    print(args, flush=True)

    stream, labels = load_data(args.ds)
    if args.online == "denstream":
        hps = get_hp_spaces(args.online, len(stream[0]), args.config_count)
    elif args.online == "clustream":
        hps = get_hp_spaces(args.online, len(stream[0]), args.config_count)

    store_file_name = f"grid_files/{args.processing}_eval_o{args.online}_bt{args.boundary_type}_b{args.batch}.npy"
    if not os.path.exists(store_file_name):
        storage = {}
        for config_id1 in range(args.config_count-20):
            storage[config_id1] = {}
            for config_id2 in range(args.config_count):
                config_id = config_id1 * args.config_count + config_id2
                if args.online == "denstream":
                    config = hps[config_id]
                    args.eps = config[0]
                    args.mu = config[1]
                elif args.online == "clustream":
                    config = hps[config_id]
                    args.mbf = config[0]
                    args.max_mc = config[1]

                if args.online == "denstream":
                    name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_i{args.init_size}_e{args.eps}_m{args.mu}"
                elif args.online == "clustream":
                    name = f"{args.ds}_o{args.online}_bt{args.boundary_type}_b{args.batch}_q{args.max_mc}_m{args.mbf}_e{args.eps}_d{args.delta}"

                results = np.load(f"eval_files/{name}/{args.processing}_eval_{name}_full.npy", allow_pickle=True).item()
                storage[config_id1][config_id2] = results
        if not os.path.exists(f"grid_files/"):
            os.makedirs(f"grid_files/", exist_ok=True)
        np.save(store_file_name, storage)
    storage = np.load(store_file_name, allow_pickle=True).item()
    redux = 20
    metric_vals = np.zeros((args.config_count-redux, args.config_count))
    for config_id1 in range(args.config_count-redux):
        for config_id2 in range(args.config_count):
            print(config_id1, config_id2, storage[config_id1][config_id2], flush=True)
            metric_vals[config_id1, config_id2] = storage[config_id1][config_id2][args.metric]

    y_keys = []
    x_keys = []
    for config_id1 in range(args.config_count-redux):
        x_keys = []
        for config_id2 in range(args.config_count):
            config_id = config_id1 * args.config_count + config_id2
            config = hps[config_id]
            x_keys.append(config[1])
        y_keys.append(config[0])

    if len(x_keys) > 10:
        x_indices = np.linspace(0, len(x_keys), endpoint=False, num=10, dtype=int)
        x_labels = np.array(x_keys)[x_indices]
        if args.online != "clustream" and args.online != "denstream":
            x_labels = ['%.3f' % float(x_label) for x_label in x_labels]
        else:
            x_labels = [int(x_label) for x_label in x_labels]
    else:
        x_indices = range(len(x_keys))
        x_labels = x_keys
    if len(y_keys) > 6:
        y_indices = np.linspace(0, len(y_keys), endpoint=False, num=6, dtype=int)
        y_labels = np.array(y_keys)[y_indices]
        y_labels = ['%.3f' % float(y_label) for y_label in y_labels]
    else:
        y_indices = range(len(y_keys))
        y_labels = y_keys

    plt.rcParams.update({'font.size': 50})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    plt.rcParams["mathtext.fontset"] = "cm"
    #plt.rcParams['mathtext.fontsize'] = 50

    # https://phyletica.org/matplotlib-fonts/
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    print(np.min(metric_vals), np.max(metric_vals), np.argmin(metric_vals), np.argmax(metric_vals))

    plt.figure(figsize=(10, 10))
    if args.metric == "cmm_alt":
        plt.imshow(metric_vals, vmin=0.3, vmax=1, aspect="equal", origin="lower")
    elif args.metric == "clunum":
        plt.imshow(metric_vals, vmin=1, vmax=100, aspect="equal", origin="lower")
    elif args.metric == "non_one_avg_max_score_mean":
        plt.imshow(metric_vals, vmin=-1, vmax=1, aspect="equal", origin="lower")
    else:
        plt.imshow(metric_vals, vmin=0, vmax=0.7, aspect="equal", origin="lower")
    if args.online == "denstream":
        plt.ylabel("boundary limit $\\epsilon$")
        plt.xlabel("density-threshold $\\mu$")
    elif args.online == "clustream":
        plt.ylabel("mbf")
        plt.xlabel("q")
    plt.xticks(x_indices, x_labels, rotation=45)
    plt.yticks(y_indices, y_labels)
    if not os.path.exists(f"grid_figures/"):
        os.makedirs(f"grid_figures/", exist_ok=True)
    plt.savefig(f"grid_figures/{args.online}_{args.boundary_type}_{args.metric}.png")
    plt.savefig(f"grid_figures/{args.online}_{args.boundary_type}_{args.metric}.pdf", bbox_inches="tight")

    plt.rcParams.update({'font.size': 26})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    plt.figure(figsize=(18, 0.5))
    content = [[[0.3], [0.35], [0.4], [0.45], [0.5], [0.55], [0.6], [0.65], [0.7], [0.75], [0.8], [0.85], [0.9], [0.95], [1.0]]]
    #content = np.array(content).reshape(-1,1)
    plt.imshow(content, vmin=0.3, vmax=1, aspect="auto",origin='lower')

    plt.xticks([0,2,4,6,8,10,12,14],[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    plt.yticks([])
    #plt.title("Legend")
    plt.xlabel("Cluster Mapping Measure (CMM)")
    plt.savefig("grid_figures/grid_legend.pdf", bbox_inches="tight")
    plt.show()

    plt.rcParams.update({'font.size': 26})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    plt.figure(figsize=(18, 0.5))
    content = [[[0], [0.05], [0.1], [0.15], [0.2], [0.25], [0.3], [0.35], [0.4], [0.45], [0.5], [0.55], [0.6], [0.65], [0.7]]]
    #content = np.array(content).reshape(-1,1)
    plt.imshow(content, vmin=0, vmax=0.7, aspect="auto",origin='lower')

    plt.xticks([0,2,4,6,8,10,12,14],[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    plt.yticks([])
    #plt.title("Legend")
    plt.xlabel("Adjusted Rand Index")
    plt.savefig("grid_figures/grid_legend_ari.pdf", bbox_inches="tight")
    plt.show()