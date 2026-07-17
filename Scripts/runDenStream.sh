#!/usr/bin/env bash
#
#SBATCH --job-name sig_denstream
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
python3 ./run_methods.py --ds $1 --online denstream --boundary_type $2 --batch 1000 --init_size 1000 --eps $3 --mu $4