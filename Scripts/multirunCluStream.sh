#!/bin/sh

boundary='average_deviation max_deviation normed_deviation rootd_normed_deviation normed_features summed_feature closest_mc max_distance weighted_avg_distance latest_avg latest_max latest_avg_post latest_max_post eps last_10_max last_10_avg'
data='pendigits electricity adult mirs starlightcurves kddcup99 covertype iabrupt'
for d in $data; do
	for b in $boundary; do
		sbatch --output="./log/clustream_"$d"_"$b"_eps_0.16_mbf_2_q_100.txt" ./runCluStream.sh $d $b 0.16 2 100
	done
done
