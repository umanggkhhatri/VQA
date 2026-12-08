#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodelist=racn115
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=06:00:00
#SBATCH -J amgot_deliverables
#SBATCH -o /home/shivangk_iitp/VQA/logs/deliverables_%j.out
#SBATCH -e /home/shivangk_iitp/VQA/logs/deliverables_%j.err

mkdir -p /home/shivangk_iitp/VQA/logs

cd /home/shivangk_iitp/VQA
bash run_deliverables.sh
