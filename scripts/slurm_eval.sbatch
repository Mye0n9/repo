#!/usr/bin/env bash
# Slurm wrapper: one RTX 3090 (24GB, close to the 24GiB cap on the eval A100).
# All arguments are passed to scripts/run_local_eval.sh. Submit from the repo root:
#   sbatch scripts/slurm_eval.sbatch --config configs/baseline.env --name baseline-serial --serial
#   sbatch scripts/slurm_eval.sbatch --config configs/dev.env --name dev-r0.2 --rate 0.2 --baseline results/baseline-serial
# Use -p P3 --gres=gpu:rtx_4090:1 on the sbatch command line to try the 4090 partition.
#SBATCH -J aisc-eval
#SBATCH -p P2
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o .slurm_logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec scripts/run_local_eval.sh "$@"
