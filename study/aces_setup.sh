#!/bin/bash
# Builds the Python environment on ACES. Run it once, on a login node, from
# the repo root, after checking the module line in study/aces_env.sh:
#
#   bash study/aces_setup.sh

set -e
source study/aces_env.sh

python --version
python -m venv "$RLCONTROL_VENV"
source "$RLCONTROL_VENV/bin/activate"
pip install --upgrade pip

# the CPU build of PyTorch: the runs use no GPU, and the default build
# brings several gigabytes of GPU libraries with it
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-study.txt

# what got installed, and two quick checks
python -c "
import numpy, torch, gymnasium, mujoco, stable_baselines3, sb3_contrib
print('numpy', numpy.__version__, '| torch', torch.__version__,
      '| gymnasium', gymnasium.__version__, '| mujoco', mujoco.__version__,
      '| stable_baselines3', stable_baselines3.__version__,
      '| sb3_contrib', sb3_contrib.__version__)
import gymnasium as gym
print('HalfCheetah-v5 observation', gym.make('HalfCheetah-v5').reset(seed=0)[0].shape)
"
python envs/docking_env.py --afrl envs/afrl_check/afrl_docking_reference.npz

mkdir -p outputs/logs
python study/make_manifest.py
echo "Environment ready in $RLCONTROL_VENV"
