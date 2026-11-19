#!/bin/sh

boundary='average_deviation max_deviation normed_deviation normed_features weighted_avg_distance latest_avg latest_avg_post'
for b in $boundary; do
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_0.txt" ./runEvalDenStreamGridOnline.sh $b 0 100
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_1.txt" ./runEvalDenStreamGridOnline.sh $b 100 200
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_2.txt" ./runEvalDenStreamGridOnline.sh $b 200 300
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_3.txt" ./runEvalDenStreamGridOnline.sh $b 300 400
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_4.txt" ./runEvalDenStreamGridOnline.sh $b 400 500
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_5.txt" ./runEvalDenStreamGridOnline.sh $b 500 600
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_6.txt" ./runEvalDenStreamGridOnline.sh $b 600 700
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_7.txt" ./runEvalDenStreamGridOnline.sh $b 700 800
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_8.txt" ./runEvalDenStreamGridOnline.sh $b 800 900
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_9.txt" ./runEvalDenStreamGridOnline.sh $b 900 1000
	
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_10.txt" ./runEvalDenStreamGridOnline.sh $b 1000 1100
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_11.txt" ./runEvalDenStreamGridOnline.sh $b 1100 1200
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_12.txt" ./runEvalDenStreamGridOnline.sh $b 1200 1300
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_13.txt" ./runEvalDenStreamGridOnline.sh $b 1300 1400
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_14.txt" ./runEvalDenStreamGridOnline.sh $b 1400 1500
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_15.txt" ./runEvalDenStreamGridOnline.sh $b 1500 1600
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_16.txt" ./runEvalDenStreamGridOnline.sh $b 1600 1700
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_17.txt" ./runEvalDenStreamGridOnline.sh $b 1700 1800
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_18.txt" ./runEvalDenStreamGridOnline.sh $b 1800 1900
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_19.txt" ./runEvalDenStreamGridOnline.sh $b 1900 2000
	
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_20.txt" ./runEvalDenStreamGridOnline.sh $b 2000 2100
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_21.txt" ./runEvalDenStreamGridOnline.sh $b 2100 2200
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_22.txt" ./runEvalDenStreamGridOnline.sh $b 2200 2300
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_23.txt" ./runEvalDenStreamGridOnline.sh $b 2300 2400
	sbatch --output="./log_grid/eval_denstream_grid_"$b"_online_24.txt" ./runEvalDenStreamGridOnline.sh $b 2400 2500
done

