# Repository for "What Fits Within a Micro-Cluster?"

This repository contains the code for the SIGMOD 2027 paper "What Fits Within a Micro-Cluster?" by Philipp Jahn, Collin Leiber and Thomas Seidl.
The repository has been updated to include the content for the Revision phase.

## DenStream / CluStream

### Main Experiments

The reimplementation for DenStream can be found in ```denstream.py```.

To run the experiments using DenStream, use ```run_methods.py```, which offers the following parameters:

| **Parameter**   | **Default Value** | **Function**                                                          |
|-----------------|-------------------|-----------------------------------------------------------------------|
| --ds            | pendigits         | Dataset to perform the experiments on                                 |
| --online        | clustream         | Stream clustering algorithm                                           |
| --batch         | 1000              | Evaluation batch size                                                 |
| --init_size     | 1000              | Initialization size and stream_speed for DenStream                    |
| --eps           | 0.16              | Epsilon value for DenStream                                           |
| --mu            | 10                | Mu/MinPts value for DenStream                                         |
| --mbf           | 2.0               | Tau/Maximum Boundary Factor value for CluStream (t in original paper) |
| --max_mc        | 100               | Maximum MC Count for CluStream                                        |
| --delta         | 1000              | Delta value for CluStream                                             |
| --boundary_type | max_distance      | Boundary function to use with DenStream                               |

This will produce batch-wise snapshots of the micro-clusters in ```batch_files/``` and a log of all steps of the stream clustering process in ```process_logs/```. Due to the significant size of the resulting files, we omit them here.

The naming scheme corresponds to *ds*_o*online*_bt*boundary_type*_b*batch*_i*init_siz*_e*eps*_m*mu* for DenStream and *ds*_o*online*_bt*boundary_type*_b*batch*_q*mc_num*_m*mbf*_e*eps*_m*mu*_d*delta* for CluStream

The .sh-scripts for re-running these experiments can be found in ```Scripts/multirunCluStreamDS.sh``` and ```Scripts/multirunDenStreamDS.sh```.

To evaluate the results, we use ```evaluate_full.py``` which will evaluate the full dataset (```evaluate_batch.py``` is called internally and performs batch-wise evaluations). The parameters are the same as in ```run_methods.py```, besides ```--processing``` which offers the option ```online``` for online evaluation (cf. Table 3 and 4) and ```offline``` for offline evaluation (cf. Figure 5).
Here, it is important to note that we only support the adjacency-based offline clustering of DenStream.

The results of this are stored in ```eval_files/```. We provide the final results of our experiments in .zip-files corresponding to the dataset name plus the evaluation type (online/offline)

The results are used by ```batch_figure_maker.py``` to create Figure 6. This requires the specification of the batch size and dataset. Only DenStream is supported.

We used ```table_maker.py``` with ```--table_type denstream``` to make Table 3 and  with ```--table_type clustream``` to make Table 4.

### Hyperparameter Grid

The hyperparameter grid experiments for Figure 5 were run using ```run_grid_config.py``` and ```evaluate_grid_config.py```, which behave equivalently to the main experiments.
Instead of specific hyperparameter values, they only use ```--config_id_start```, ```--config_id_stop``` and ```--config_count```, where ```--config_count``` specifies the number of configurations for eps and mu (DenStream) / max_mc and mbf (CluStream) to examine. The other two parameters only specify which of those configurations to specifically run/examine.

A .sh-script for re-running these experiments can be found in ```Scripts/multirunDenStreamGrid.sh``` to rerun the experiments and ```Scripts/multirunEvalDenStreamGrid``` to rerun the evaluations.

The results of our evaluation can be found in zip files in ```eval_files/``` as ```grid_{boundary method}```.

To produce Figure 5, we use ```make_grid_figure.py```. Here, the ```--metric``` parameter supports ARI (```ari```), CMM (```cmm_alt```) and the number of clusters (```clunum```).

### Hyperparameter Stability

We use the same base content for our examination of the BIS behavior across hyperparameters as for Figure 5. We only iterate over the hyperparameters primarily controlling the boundary size (eps for DenStream, tau/mbf for CluStream).

We use CluStream for this aspect, as well. The functionality is the same as for DenStream. A .sh-script for re-running the CluStream grid experiments can be found in ```Scripts/multirunCluStreamGrid.sh```.

The online analysis is done with ```evaluate_grid_config_online.py``` and can be rerun with ```Scripts/multirunEvalDenStreamGrid.sh``` and ```Scripts/multirunEvalCluStreamGrid.sh```.

To produce Figure 7, we use ```bis_stability.py```. Here, the ```--secondary``` parameter allows the setting of mu-values for DenStream and q-values for CluStream.

## Artificial MCs

### k-Means-based

To run the experiments with artificial micro-clusters, use ```mc_handler.py```, which offers the following parameters:

| **Parameter** | **Default Value** | **Function**                           |
|---------------|-------------------|----------------------------------------|
| --ds          | pendigits         | Dataset to perform the experiments on  |
| --seed        | 0                 | Seed for k-Means                       |
| --mc_num      | 10                | Number of cluster for k-Means          |
| --batch_size  | 1000              | Evaluation batch size                  |

Note: the average values are manually inserted into the avgs table (key: *ds*_*mc_num*) based on ```table_maker.py```, as the average is taken across all seeds and sizes, which this code doesn't have access to. If new datasets are added, a dummy value needs to be used to prevent errors.
A .sh-script for re-running these experiments can be found in ```Scripts/multirunPopulations.sh```
The results are saved in ```population_results/``` in forms dists/diffs_*ds*_*batch_size*_*mc_num*_*seed*.npy. dists contains the distances, diffs the differences to the true average distance.
We provide our results in ```population_results/population_results_diffs.zip``` and ```population_results/population_results_dists.zip```.

We used ```table_maker.py``` with ```--table_type population``` to make Table 2.

### Exemplars

The motivation figures (Figure 1) were created using ```figure_maker.py``` using ```--figure_type motivation```

The exemplar figures (Figure 3) were created using ```figure_maker.py``` using ```--figure_type exemplar```

The drift analysis figure (Figure 4) was created using ```drift_experiment.py```.

## Resource Analysis

The resource analysis was performed using ```resource_eval.py```, which has the following parameters:

| **Parameter**   | **Default Value** | **Function**                            |
|-----------------|-------------------|-----------------------------------------|
| --boundary_type | weighted_update   | Boundary Type                           | 
| --max_N         | 10                | Maximum N of MC                         |
| --q             | 5                 | Number of MCs                           |                          
| --d             | 2                 | Dimensionality of data                  |                  
| --seed          | 1                 | Random state for data generation (blob) |

The .sh-scripts for re-running these experiments are ```Scripts/multirunResourceD.sh``` for dimensionality, ```Scripts/multirunResourceQ.sh``` for number of micro-clusters, and ```Scripts/multirunResourceN.sh``` for micro-cluster size.

Our results can be found in a .zip file in ```resource_eval/```

The Figure 8 was created using ```resource_figure_maker.py```.

## Boundary Ids

The identifiers for boundaries may differ between code parts. Real Method Key is used for ```run_methods.py```, Artificial MC Key for ```mc_handler.py```, and Resource Usage Key for 

| **Boundary Type**       | **Real Method Key**    | **Artificial MC Key** | **Resource Usage Key** |
|-------------------------|------------------------|-----------------------|------------------------|
| Post-Norm               | normed_deviation       | norm_dev              | normed_deviation       |
| Post-Max                | max_deviation          | max_dev               | max_deviation          |
| Post-Avg.               | average_deviation      | norm_dev              | average_deviation      |
| Post-dNorm              | rootd_normed_deviation | dnorm_dev             |                        |
| Pre-Norm                | normed_features        | norm_feature          | normed_features        |
| Pre-Sum                 | summed_feature         | sum_feature           |                        |
| CMCD                    | closest_mc             | closest_mc            | closest_mc             |
| Fixed Value             | eps                    | fixed                 | fixed                  |
| ADB (W=all)             | weighted_avg_distance  | tavg                  | average_distance       |
| ADB (W=10)              | last_10_avg            | 10avg                 | average_distance_10    |
| ADB (W=100)             | last_10_avg            | 10avg                 | average_distance_100   |
| ADB (W=1000)            | last_10_avg            | 10avg                 | average_distance_1000  |
| MDB (W=all)             | max_distance           | tmax                  |                        |
| MDB (W=10)              | last_10_max            | 10max                 |                        |
| IADB                    | latest_max             | inc_avg               | latest_avg             |
| IADB alt.               | latest_max_post        | inc_avg_post          |                        |
| IMDB                    | latest_max_post        | inc_max_post          |                        |
| IMDB alt.               | latest_max             | inc_max               |                        |
| WUB (beta_0 = 0.001)    | update_weight_min      | weight_update_min     | weighted_update        |
| WUB (beta_0 = epsilon)  | update_weight          | -                     |                        |
| WUB (beta_0 = avg_dist) | -                      | weight_update_avg     |                        |
| ADB Cosine (W=all)      | -                      | tavgcos               |                        |
| ADB Manhattan (W=all)   | -                      | tavgman               |                        |
| ADB Chebyshev (W=all)   | -                      | tavgcheb              |                        |
| IADB Cosine             | -                      | inc_avgcos            |                        |
| IADB Manhattan          | -                      | inc_avgman            |                        |
| IADB Chebyshev          | -                      | inc_avgcheb           |                        |

## Usage

We ran our code using Python 3.12 in a Linux environment with slurm. The scripts in ```Scripts/``` need to be placed in the root folder for usage, though generally they are primarily intended to give information on which configurations we used.
```requirements.txt``` contains the versions of Python packages we used, which were installed in a virtual enviornment called ```venv```. 

## Datasets

Some datasets (PenDigits (```pendigits```), Pokerhand (```pokerhand```), CoverType (```covertype```) and KDDCUP-99 (```kddcup99```)) are set up to be automatically downloaded from the UCI repository/scikit-learn. 

Adult (```adult```) in its processed form has to be downloaded from [Zenodo](https://doi.org/10.5281/zenodo.12533514). The .csv-files need to be placed in the ```data/adult/```-folder.

The remaining datasets (Electricity (```electricity```), StarLightCurves (```starlightcurves```), MIRS (```mirs```), Insects-Abrupt Balanced (```ìabrupt```) and SensorStream (```sensorstream```)) need to be downloaded from the [USP DS Repository](https://sites.google.com/view/uspdsrepository). The .csv-files need to be placed in the ```data/usp_download/```-folder.

## Other Figures

We include Figures 2 and 9 in the ```Figures/```-folder, along with the other figures

## External Code

We used some external code for metric calculation:

The code in ```clustpy_metrics/``` stems from [ClustPy](https://github.com/collinleiber/ClustPy).

The code in ```TSindex.py``` is from the [official repository](https://github.com/CN-TU/py-temporal-silhouette) for the Temporal silhouette index

The (unused) code in ```cmm.py``` is adapted from the CMM code provided in the [repository for "Going Offline: An Evaluation of the Offline Phase in Stream Clustering"](https://github.com/PhilJahn/SCOPE/).

## Citation

If you use our code in your research or applications, please consider citing our paper. 

```
@inproceedings{jahn2027microcluster,
  author       = {Philipp Jahn, Collin Leiber, Thomas Seidl},
  title        = {What Fits Within a Micro-Cluster?},
  booktitle    = {International Conference on Management of Data,
                  {SIGMOD/PODS}, Huntington Beach, USA, June 13-19, 2027},
  publisher    = {{ACM}},
  year         = {2027},
}
```