#!/bin/bash
# One-time env setup on a login node (installs only, no compute): bash ice/setup.sh
set -euo pipefail
ENV=${OMARL_ENV:-$HOME/scratch/omarl-env}

module load anaconda3
[ -x "$ENV/bin/python" ] || conda create -y -p "$ENV" python=3.10

# CPU wheel: the default torch wheel on Linux pulls ~2 GB of CUDA libs we don't need
"$ENV/bin/pip" install --quiet torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
"$ENV/bin/pip" install --quiet -r requirements.txt

mkdir -p ice/logs
echo "env ready: $ENV"
