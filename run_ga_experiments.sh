#!/bin/bash

#SBATCH -J SAE_GA_FULLNODE                            # Experimento GA usando nodo completo
#SBATCH -p muylarga                                   # Cola para ejecutar
#SBATCH --output logs/slurm_ga_%A_%a.out              # Salida específica por tarea
#SBATCH --nodes=1                                     # Un nodo por experimento
#SBATCH --ntasks=1                                    # Una tarea por nodo
#SBATCH --cpus-per-task=48                            # Usar todas las 48 CPUs del nodo
#SBATCH --mem=16GB                                    # Usar toda la memoria disponible del nodo
#SBATCH --error logs/slurm_ga_%A_%a.err               # Errores específicos por tarea
#SBATCH --array=0-7                                   # 8 experimentos, cada uno en un nodo completo
#SBATCH --exclusive                                   # Uso exclusivo del nodo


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
mkdir -p logs/$DATASET/eaSimple_all1
mkdir -p logs/$DATASET/eaSimple_cv
mkdir -p logs/$DATASET/eaSimple_cv_all1

mkdir -p logs/$DATASET/eaMuPlusLambda
mkdir -p logs/$DATASET/eaMuPlusLambda_all1
mkdir -p logs/$DATASET/eaMuPlusLambda_cv
mkdir -p logs/$DATASET/eaMuPlusLambda_cv_all1

export PATH="/opt/anaconda/anaconda3/bin:$PATH"
export PATH="/opt/anaconda/bin:$PATH"

eval "$(conda shell.bash hook)"

conda activate ./envs/env_standard/

if [ $SLURM_ARRAY_TASK_ID -eq 0 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaSimple --algorithm eaSimple --generations 500 --n-jobs 48
elif [ $SLURM_ARRAY_TASK_ID -eq 1 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaSimple_all1 --algorithm eaSimple --all-1 --generations 500 --n-jobs 48
elif [ $SLURM_ARRAY_TASK_ID -eq 2 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaSimple_cv --algorithm eaSimple --cv --generations 500 --n-jobs 48
elif [ $SLURM_ARRAY_TASK_ID -eq 3 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaSimple_cv_all1 --algorithm eaSimple --cv --all-1 --generations 500 --n-jobs 48
elif [ $SLURM_ARRAY_TASK_ID -eq 4 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaMuPlusLambda --algorithm eaMuPlusLambda --generations 500 --n-jobs 48
elif [ $SLURM_ARRAY_TASK_ID -eq 5 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaMuPlusLambda_all1 --algorithm eaMuPlusLambda --all-1 --generations 500 --n-jobs 48
elif [ $SLURM_ARRAY_TASK_ID -eq 6 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaMuPlusLambda_cv --algorithm eaMuPlusLambda --cv --generations 500 --n-jobs 48
elif [ $SLURM_ARRAY_TASK_ID -eq 7 ]
then
    python3 -u ga_deap.py --dataset $DATASET --log-path logs/$DATASET/eaMuPlusLambda_cv_all1 --algorithm eaMuPlusLambda --cv --all-1 --generations 500 --n-jobs 48
fi
