#!/bin/sh

data='kddcup99 covertype pendigits iabrupt electricity adult mirs starlightcurves'
seeds10='0 1 2 3 4'
seeds5='0 1 2 3 4 5 6 7 8 9'
seeds25='0 1'
for d in $data; do
	for seed10 in $seeds10; do
		sbatch --output="./log_population/pop_"$d"_1000_10_"$seed10".txt" ./runPopulation.sh $d 10 $seed10
	done
	
	for seed5 in $seeds5; do
		sbatch --output="./log_population/pop_"$d"_1000_5_"$seed5".txt" ./runPopulation.sh $d 5 $seed5
	done
	
	for seed25 in $seeds25; do
		sbatch --output="./log_population/pop_"$d"_1000_25_"$seed25".txt" ./runPopulation.sh $d 25 $seed25
	done
done