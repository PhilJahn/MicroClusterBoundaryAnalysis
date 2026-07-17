#!/bin/sh

boundary='average_deviation max_deviation normed_deviation rootd_normed_deviation normed_features summed_feature closest_mc max_distance weighted_avg_distance latest_avg latest_max latest_avg_post latest_max_post half_closest_mc eps last_10_max last_10_avg'
processing='online offline'
ds='kddcup99 covertype pendigits iabrupt electricity adult mirs starlightcurves'
for d in $ds; do
	for b in $boundary; do
		for p in $processing; do
			sbatch --output="./eval_log/clustream_"$d"_"$b"_"$p"_eps_0.16_mbf_2_q_100.txt" ./runFullEvaluateCluStream.sh $d $b $p
		done
	done
done
