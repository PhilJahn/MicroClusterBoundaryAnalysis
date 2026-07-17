#!/bin/sh

boundary='average_deviation max_deviation normed_deviation normed_features closest_mc average_distance latest_avg average_distance_10 average_distance_100 average_distance_1000 fixed weighted_update'
dims='2 3 4 5 8 10 15 20 25 35 50 75 100 150 200 250 500 750 1000 2000 5000'
for d in $dims; do
	for b in $boundary; do
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_0.txt" ./runResourceEval.sh $b 10000 1 $d 0
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_1.txt" ./runResourceEval.sh $b 10000 1 $d 1
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_2.txt" ./runResourceEval.sh $b 10000 1 $d 2
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_3.txt" ./runResourceEval.sh $b 10000 1 $d 3
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_4.txt" ./runResourceEval.sh $b 10000 1 $d 4
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_5.txt" ./runResourceEval.sh $b 10000 1 $d 5
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_6.txt" ./runResourceEval.sh $b 10000 1 $d 6
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_7.txt" ./runResourceEval.sh $b 10000 1 $d 7
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_8.txt" ./runResourceEval.sh $b 10000 1 $d 8
		sbatch --output="./resource_log/dim_resource_"$b"_"$d"_9.txt" ./runResourceEval.sh $b 10000 1 $d 9
	done
done
