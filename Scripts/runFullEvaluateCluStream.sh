#!/usr/bin/env bash
#
#SBATCH --job-name sigmod_ceval
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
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
python3 ./evaluate_full.py --ds $1 --online clustream --boundary_type $2 --batch 1000 --eps 0.16 --mbf 2 --max_mc 100 --delta 1000 --processing $3