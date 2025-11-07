#!/bin/sh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -o logs/train_%j.out
#SBATCH -e logs/train_%j.err

module load cuda
python -u train.py
