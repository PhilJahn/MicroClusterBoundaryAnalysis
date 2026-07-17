#!/bin/sh

boundary='average_deviation max_deviation normed_deviation rootd_normed_deviation normed_features summed_feature closest_mc max_distance weighted_avg_distance latest_avg latest_max latest_avg_post latest_max_post last_10_max last_10_avg update_weight update_weight_min'
data='pendigits electricity adult mirs starlightcurves kddcup99 covertype pokerhand sensorstream iabrupt'
for d in $data; do
	for b in $boundary; do
		sbatch --output="./log/denstream_"$d"_"$b"_eps_0.16_mu_10.txt" ./runDenStream.sh $d $b 0.16 10
	done
done
