#!/bin/sh

boundary='average_deviation max_deviation normed_deviation normed_features closest_mc average_distance latest_avg average_distance_10 average_distance_100 average_distance_1000 fixed weighted_update'
qs='1 2 3 5 10 25 50 75 100 200 500 750 1000 2000 5000'
for q in $qs; do
	for b in $boundary; do
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_0.txt" ./runResourceEval.sh $b 10000 $q 2 0
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_1.txt" ./runResourceEval.sh $b 10000 $q 2 1
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_2.txt" ./runResourceEval.sh $b 10000 $q 2 2
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_3.txt" ./runResourceEval.sh $b 10000 $q 2 3
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_4.txt" ./runResourceEval.sh $b 10000 $q 2 4
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_5.txt" ./runResourceEval.sh $b 10000 $q 2 5
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_6.txt" ./runResourceEval.sh $b 10000 $q 2 6
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_7.txt" ./runResourceEval.sh $b 10000 $q 2 7
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_8.txt" ./runResourceEval.sh $b 10000 $q 2 8
		sbatch --output="./resource_log/q_resource_"$b"_"$q"_9.txt" ./runResourceEval.sh $b 10000 $q 2 9
	done
done
