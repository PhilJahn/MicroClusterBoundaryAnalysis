import argparse

import numpy as np

import utils
from clustream import CluStream
from datahandler import load_data
from denstream import DenStream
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
        run_methods(args)



