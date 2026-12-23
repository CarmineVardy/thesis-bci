#!/bin/bash

#SBATCH --job-name=ccrmind_tj
#SBATCH --output=/share/home/u10001/LJM/CCRMIND-1/assets/CCRMIND/%x_%j.log
#SBATCH --error=/share/home/u10001/LJM/CCRMIND-1/assets/CCRMIND/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --partition=A800
#SBATCH --gres=gpu:a800:1
#SBATCH --mem=128G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=17815696239@163.com


SCRIPT_ARGS="$@"


ROOT_PATH=/share/home/u10001/LJM/CCRMIND-1
cd $ROOT_PATH

export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1


echo "======= SLURM ENVIRONMENT ======="
echo "Job ID            : $SLURM_JOB_ID"
echo "Job Name          : $SLURM_JOB_NAME"
echo "Num Tasks         : $SLURM_NTASKS"
echo "Node List         : $SLURM_JOB_NODELIST"
echo "CPUs per Task     : $SLURM_CPUS_PER_TASK"
echo "GPUs per Task     : $SLURM_GPUS_PER_TASK"


echo "======= SYSTEM SETUP ======="

module purge
module load gcc/13.2.0
module load cuda/12.4

source  /share/apps/miniconda3/etc/profile.d/conda.sh

# print variables
echo "Current working path: $ROOT_PATH"
echo "Script arguments: $SCRIPT_ARGS"
echo "PATH: $PATH"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"


echo "======= CONDA ENV ======="

conda activate ccrmind
echo "Python path: $(which python)"


echo "======= MAIN TASK ======="

# example submit cli
# sbatch --job-name=alfee_tj --exclude=gpu8002 allee_submit_tongji.slurm --exclude=gpu8002 stage=finetune conf_file=tongji_hpc/std_ft_multitask.yaml

# srun --export=ALL python experiment_res_cs_dsub.py ${SCRIPT_ARGS}
srun --export=ALL python ccrmind_dsub_LOSO.py ${SCRIPT_ARGS}


EXIT_CODE=$?
echo "======= EXIT CODE: $EXIT_CODE ======="



exit $EXIT_CODE