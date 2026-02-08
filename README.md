# Repository for "What Fits Within a Micro-Cluster?"

This repository contains the code for the KDD 2026 submission "What Fits Within a Micro-Cluster?".

## DenStream

The reimplementation for DenStream can be found in ```denstream.py```.

To run the experiments using DenStream, use ```run_methods.py```, which offers the following parameters:

| **Parameter**   | **Default Value** | **Function**                                                                                                                     |
|-----------------|-------------------|----------------------------------------------------------------------------------------------------------------------------------|
| --ds            | pendigits         | Dataset to perform the experiments on (supports: ```pendigits```, ```har```, ```adult```, ```electricity``` and ```kddcup100k``` |
| --online        | denstream         | Stream clustering algorithm                                                                                                      |
| --batch         | 1000              | Evaluation batch size                                                                                                            |
| --init_size     | 1000              | Initialization size and stream_speed for DenStream                                                                               |
| --eps           | 0.16              | Epsilon value for DenStream                                                                                                      |
| --mu            | 10                | Mu/MinPts value for DenStream                                                                                                    |
| --boundary_type | closest_mc     | Boundary function to use with DenStream (supports: real_ids )                                                                    |

The results are stored in ```experiment_results/``` and ```process_logs/``` with the name *ds*_o*online*_bt*boundary_type*_b*batch*_i*init_siz*_e*eps*_m*mu*.txt
Here, experiment_results contains the batch metric stores and process_logs the per instance operations.

## Artificial MCs

To run the experiments with artificial micro-clusters, use ```mc_handler.py```, which offers the following parameters:

| **Parameter** | **Default Value** | **Function**                                                                                                                     |
|---------------|-------------------|----------------------------------------------------------------------------------------------------------------------------------|
| --ds          | pendigits         | Dataset to perform the experiments on (supports: ```pendigits```, ```har```, ```adult```, ```electricity``` and ```kddcup100k``` |
| --seed        | 0                 | Seed for k-Means                                                                                                                 |
| --mc_num      | 10                | Number of cluster for k-Means                                                                                                    |
| --batch_size  | 1000              | Evaluation batch size                                                                                                            |

Note: the average values are manually inserted into the avgs table (key: *ds*_*mc_num*) based on ```table_maker.py```, as the average is taken across all seeds, which this code doesn't have access to.
The results are stored in ```population_results/``` in forms dists/diffs_*ds*_*batch_size*_*mc_num*_*seed*.npy. dists contains the distances, diffs the differences to the true average distance.

## Boundary Ids

The identifiers for boundaries may differ between code parts:

| **Boundary Type**       | **DenStream Key**      | **Artificial MC Key** |
|-------------------------|------------------------|-----------------------|
| Post-Norm               | normed_deviation       | norm_dev              |
| Post-Max                | max_deviation          | max_dev               |
| Post-Avg.               | average_deviation      | norm_dev              |
| Post-dNorm              | rootd_normed_deviation | dnorm_dev             |
| Pre-Norm                | normed_features        | norm_feature          |
| Pre-Sum                 | summed_feature         | sum_feature           |
| CMCD                    | closest_mc             | closest_mc            |
| Fixed Value             | - (non-adpative)       | fixed                 |
| ADB (W=all)             | weighted_avg_distance  | tavg                  |
| ADB (W=10)              | last_10_avg            | 10avg                 |
| MDB (W=all)             | max_distance           | tmax                  |
| MDB (W=10)              | last_10_max            | 10max                 |
| IADB                    | latest_max             | inc_avg               |
| IADB alt.               | latest_max_post        | inc_avg_post          |
| IMDB                    | latest_max_post        | inc_max_post          |
| IMDB alt.               | latest_max             | inc_max               |
| WUB (beta_0 = 0.001)    | update_weight_min      | weight_update_min     |
| WUB (beta_0 = epsilon)  | update_weight          | -                     |
| WUB (beta_0 = avg_dist) | -                      | weight_update_avg     |
| ADB Cosine (W=all)      | -                      | tavgcos                  |
| ADB Manhattan (W=all)   | -                      | tavgman                  |
| ADB Chebyshev (W=all)   | -                      | tavgcheb                  |
| IADB Cosine             | -                      | inc_avgcos                  |
| IADB Manhattan          | -                      | inc_avgman                  |
| IADB Chebyshev          | -                      | inc_avgcheb                  |

## Paper Tools

We used the code in ```figure_maker.py``` and ```table_maker.py``` to make our figures and tables. Some utility value for evaluation were extracted separately in them.

## Datasets

All datasets aside from HAR and Adult are set up to be automatically downloaded. 

HAR has to be downloaded from the [UCI repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Adult (in its processed form) has to be downloaded from [Zenodo](https://doi.org/10.5281/zenodo.12533514)

## External Code

We used some external code for metric calculation:
The code in ```clustpy_metrics/``` stems from [ClustPy](https://github.com/collinleiber/ClustPy).
The code in ```TSindex.py``` is from the [official repository](https://github.com/CN-TU/py-temporal-silhouette) for the Temporal silhouette index