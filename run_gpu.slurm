#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=00:45:00
#SBATCH -J amgot_real_models
#SBATCH -o /home/shivangk_iitp/VQA/logs/amgot_gpu_%j.out
#SBATCH -e /home/shivangk_iitp/VQA/logs/amgot_gpu_%j.err
#SBATCH -A shivangk_iitp

mkdir -p /home/shivangk_iitp/VQA/logs

cd /home/shivangk_iitp/VQA
bash run_on_cluster.sh
