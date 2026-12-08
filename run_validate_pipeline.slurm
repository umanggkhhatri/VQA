#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH -J amgot_validate
#SBATCH -o /home/shivangk_iitp/VQA/logs/validate_%j.out
#SBATCH -e /home/shivangk_iitp/VQA/logs/validate_%j.err

mkdir -p /home/shivangk_iitp/VQA/logs

cd /home/shivangk_iitp/VQA
bash run_validate_pipeline.sh
