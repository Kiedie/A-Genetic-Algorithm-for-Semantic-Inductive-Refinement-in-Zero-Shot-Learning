#!/bin/bash
#SBATCH --job-name all-eaS-CUB
#SBATCH --partition dgx2,dgx
#SBATCH --mem=5G
#SBATCH --gres=gpu:0                     # Numero de gpus a usar
#SBATCH --cpus-per-task=15
#SBATCH -o logs/slurm_%j.out            # Guardar output de SLURM
#SBATCH -e logs/slurm_%j.err            # Guardar errores de SLURM

export PATH="/opt/anaconda/anaconda3/bin:$PATH"
export PATH="/opt/anaconda/bin:$PATH"

eval "$(conda shell.bash hook)"

conda activate ./envs/env_standard/


python3 ga_deap.py \
    --log-path logs/CUB/eaSimple \
    --all-1 \
    --cv \
    --algorithm eaSimple


## --- Baseline CUB --- #
#python3 ga_deap.py \
#    --log-path logs/CUB/eaMPL \
#    --all-1 \
#    --algorithm eaMuPlusLambda 
#
## Verificar si el primer experimento fue exitoso
#if [ $? -eq 0 ]; then
#    echo "First experiment completed successfully"
#    echo "Starting second experiment: eaSimple"
#    python3 ga_deap.py \
#        --log-path logs/CUB/eaSimple \
#        --all-1 \
#        --algorithm eaSimple
#    
#    if [ $? -eq 0 ]; then
#        echo "Both experiments completed successfully"
#    else
#        echo "Second experiment failed"
#        exit 1
#    fi
#else
#    echo "First experiment failed"
#    exit 1
#fi
#
#echo "All experiments finished"
