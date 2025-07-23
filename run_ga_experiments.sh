#!/bin/bash

#SBATCH --job-name GA-experiments                  # Nombre del proceso
#SBATCH --partition dgx2,dgx                       # Cola para ejecutar
#SBATCH --gres=gpu:0                              # Numero de gpus a usar
#SBATCH --mem=8G                                  # Cantidad de memoria a usar 
#SBATCH -c 10                                     # Numero de cpus a usar
#SBATCH --output logs/slurm_ga_%A_%a.out         # Salida
#SBATCH --error logs/slurm_ga_%A_%a.err          # Errores
#SBATCH --array=0-7                               # 8 combinaciones diferentes

# Verificar que se pasó el dataset como argumento
if [ -z "$1" ]; then
    echo "Error: Debe especificar el dataset como argumento"
    echo "Uso: sbatch run_ga_experiments.sh DATASET"
    echo "Ejemplo: sbatch run_ga_experiments.sh CUB"
    exit 1
fi

DATASET=$1

# Crear directorio de logs si no existe
mkdir -p logs/$DATASET/eaSimple
mkdir -p logs/$DATASET/eaMuPlusLambda

export PATH="/opt/anaconda/anaconda3/bin:$PATH"
export PATH="/opt/anaconda/bin:$PATH"

eval "$(conda shell.bash hook)"

conda activate ./envs/env_standard/

if [ $SLURM_ARRAY_TASK_ID -eq 0 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaSimple --algorithm eaSimple
elif [ $SLURM_ARRAY_TASK_ID -eq 1 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaSimple_all1 --algorithm eaSimple --all-1
elif [ $SLURM_ARRAY_TASK_ID -eq 2 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaSimple_cv --algorithm eaSimple --cv
elif [ $SLURM_ARRAY_TASK_ID -eq 3 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaSimple_cv_all1 --algorithm eaSimple --cv --all-1
elif [ $SLURM_ARRAY_TASK_ID -eq 4 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaMuPlusLambda --algorithm eaMuPlusLambda
elif [ $SLURM_ARRAY_TASK_ID -eq 5 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaMuPlusLambda_all1 --algorithm eaMuPlusLambda --all-1
elif [ $SLURM_ARRAY_TASK_ID -eq 6 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaMuPlusLambda_cv --algorithm eaMuPlusLambda --cv
elif [ $SLURM_ARRAY_TASK_ID -eq 7 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaMuPlusLambda_cv_all1 --algorithm eaMuPlusLambda --cv --all-1
fi
