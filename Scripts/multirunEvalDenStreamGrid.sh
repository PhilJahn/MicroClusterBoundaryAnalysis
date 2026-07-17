#!/bin/sh

boundary='average_deviation max_deviation normed_deviation normed_features weighted_avg_distance latest_avg latest_avg_post'
for b in $boundary; do
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_0.txt" ./runEvalDenStreamGrid.sh $b 0 100
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_1.txt" ./runEvalDenStreamGrid.sh $b 100 200
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_2.txt" ./runEvalDenStreamGrid.sh $b 200 300
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_3.txt" ./runEvalDenStreamGrid.sh $b 300 400
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_4.txt" ./runEvalDenStreamGrid.sh $b 400 500
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_5.txt" ./runEvalDenStreamGrid.sh $b 500 600
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_6.txt" ./runEvalDenStreamGrid.sh $b 600 700
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_7.txt" ./runEvalDenStreamGrid.sh $b 700 800
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_8.txt" ./runEvalDenStreamGrid.sh $b 800 900
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_9.txt" ./runEvalDenStreamGrid.sh $b 900 1000
	
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_10.txt" ./runEvalDenStreamGrid.sh $b 1000 1100
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_11.txt" ./runEvalDenStreamGrid.sh $b 1100 1200
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_12.txt" ./runEvalDenStreamGrid.sh $b 1200 1300
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_13.txt" ./runEvalDenStreamGrid.sh $b 1300 1400
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_14.txt" ./runEvalDenStreamGrid.sh $b 1400 1500
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_15.txt" ./runEvalDenStreamGrid.sh $b 1500 1600
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_16.txt" ./runEvalDenStreamGrid.sh $b 1600 1700
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_17.txt" ./runEvalDenStreamGrid.sh $b 1700 1800
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_18.txt" ./runEvalDenStreamGrid.sh $b 1800 1900
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_19.txt" ./runEvalDenStreamGrid.sh $b 1900 2000
	
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_20.txt" ./runEvalDenStreamGrid.sh $b 2000 2100
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_21.txt" ./runEvalDenStreamGrid.sh $b 2100 2200
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_22.txt" ./runEvalDenStreamGrid.sh $b 2200 2300
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_23.txt" ./runEvalDenStreamGrid.sh $b 2300 2400
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_24.txt" ./runEvalDenStreamGrid.sh $b 2400 2500
done

