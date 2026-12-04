#!/bin/bash
# One run per array task, one line of ice/runs.txt each.
# Submit from the repo root. %8 caps it at 8 jobs at once so it stays polite on a shared queue:
#   sbatch --array=1-$(wc -l < ice/runs.txt)%8 ice/train.sbatch
#SBATCH -J omarl
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH -t 8:00:00
#SBATCH -o ice/logs/%A_%a.out
## If ICE rejects the job for a missing QOS, uncomment the one your account uses:
##SBATCH -q <qos>

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ENV=${OMARL_ENV:-$HOME/scratch/omarl-env}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

read -r method shaping layout seed <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" ice/runs.txt)"
echo "task $SLURM_ARRAY_TASK_ID: $method $shaping $layout seed$seed on $(hostname)"
"$ENV/bin/python" scripts/train.py --layout "$layout" --method "$method" --shaping "$shaping" --seed "$seed"
