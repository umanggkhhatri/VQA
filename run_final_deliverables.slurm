#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodelist=ragpu007
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=4-00:00:00
#SBATCH -J amgot_final_deliv
#SBATCH -o /home/shivangk_iitp/VQA/logs/final_deliverables_%j.out
#SBATCH -e /home/shivangk_iitp/VQA/logs/final_deliverables_%j.err

mkdir -p /home/shivangk_iitp/VQA/logs

cd /home/shivangk_iitp/VQA
bash run_final_deliverables.sh
