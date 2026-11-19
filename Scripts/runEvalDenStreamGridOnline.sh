#!/usr/bin/env bash
#
#SBATCH --job-name sig_geonden
#SBATCH --ntasks=1
#SBATCH --time=12-00:00:00
#SBATCH --cpus-per-task=1

# debug info
hostname
which python3
nvidia-smi

env

# venv
source ./venv/bin/activate
#pip3 install -r requirements.txt
python3 -c "import torch; print(torch.cuda.device_count())"

# train
python3 ./evaluate_grid_config_online.py --ds pendigits --online denstream --boundary_type $1 --batch 1000 --init_size 1000 --config_id_start $2 --config_id_stop $3 --config_count 50