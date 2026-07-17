#!/usr/bin/env bash
#
#SBATCH --job-name sig_pop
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
python3 ./mc_handler.py --ds $1 --batch_size 1000 --mc_num $2 --seed $3