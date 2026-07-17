#!/usr/bin/env bash
#
#SBATCH --job-name sig_resource
#SBATCH --ntasks=1
#SBATCH --time=12-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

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
python3 ./resource_eval.py --boundary_type $1 --max_N $2 --q $3 --d $4 --seed $5