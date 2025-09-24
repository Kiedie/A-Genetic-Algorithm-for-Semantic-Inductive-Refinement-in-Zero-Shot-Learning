# GAZeLa2

## GA-DEAP: Genetic Algorithm for Feature Selection in Zero-Shot Learning

This repository implements a genetic algorithm for feature selection in Semantic Autoencoders (SAE) for zero-shot learning. The algorithm uses DEAP (Distributed Evolutionary Algorithms in Python) to evolve optimal subsets of semantic attributes that improve classification performance on unseen classes.

## How it Works

The genetic algorithm operates on binary chromosomes where each bit represents whether a semantic attribute is selected. It optimizes the subset of attributes used by a Semantic Autoencoder model, which learns projections from visual feature space to semantic space for better zero-shot generalization.

## Supported Datasets

- **CUB**: Caltech-UCSD Birds-200-2011 (fine-grained bird species)
- **AWA2**: Animals with Attributes 2
- **SUN**: SUN Attribute Database  
- **aPY**: Attribute Pascal and Yahoo
- **FLO**: Flowers

## Usage

### Basic Execution

Run the genetic algorithm with default parameters:
```bash
python ga_deap.py --dataset CUB
```

### Key Hyperparameters

#### Genetic Algorithm Parameters
- `--population-size`: Population size (default: 50)
- `--generations`: Number of generations (default: 100)
- `--crossover-probability`: Crossover probability (default: 0.2)
- `--mutation-probability`: Mutation probability (default: 0.8)
- `--tournament-size`: Tournament selection size (default: 3)
- `--seed`: Random seed for reproducibility (default: 42)
- `--algorithm`: GA algorithm ('eaMuPlusLambda' or 'eaSimple')

#### Dataset Parameters
- `--dataset`: Dataset name (CUB, AWA2, SUN, aPY, FLO)
- `--preprocessing`: Apply preprocessing to features
- `--scaler-str`: Scaler to use (default: StandardScaler)

#### Execution Parameters
- `--n-jobs`: Number of parallel jobs (-1 for all cores)
- `--cv`: Use cross-validation
- `--n-splits`: Number of CV folds (default: 5)
- `--verbose`: Print verbose output

### Test Evaluation

Enable periodic test evaluation during evolution:
```bash
python ga_deap.py --dataset CUB --test-eval --test-frequency 10
```

Test evaluation parameters:
- `--test-eval`: Enable periodic test evaluation
- `--test-frequency`: Evaluate every N generations (default: 10)
- `--boundary`: Use boundary-based evaluation
- `--hitk`: Compute top-k accuracy

### Evaluation Metrics

- **Seen Classes**: Standard accuracy on training classes
- **Unseen Classes**: Zero-shot accuracy on novel classes  
- **Harmonic Mean**: Balanced metric between seen and unseen accuracy

## Example Commands

### Basic Experiment
```bash
python ga_deap.py --dataset CUB --generations 100 --population-size 50 --test-eval
```

### With Cross-Validation
```bash
python ga_deap.py --dataset AWA2 --cv --n-splits 5 --n-jobs -1
```

### Full Configuration Example
```bash
python ga_deap.py \
    --dataset CUB \
    --generations 200 \
    --population-size 100 \
    --crossover-probability 0.3 \
    --mutation-probability 0.7 \
    --seed 42 \
    --test-eval \
    --test-frequency 20 \
    --cv \
    --n-splits 5 \
    --n-jobs -1 \
    --verbose
```

### Continue from Previous Run
```bash
python ga_deap.py --continue-from ./logs/ga_run_2023-08-01_12-34-56
```

## Reproducible Seeds

For reproducible experiments, use these seeds (20 different seeds for statistical significance):

```bash
SEEDS=(6139 9401 9012 5278 3064 8888 7815 1593 3562 5678 4680 7891 2856 2351 2024 3491 2348 4782 2468 8719)

# Run experiments with different seeds
for seed in "${SEEDS[@]}"; do
    python ga_deap.py --dataset CUB --seed $seed --test-eval
done
```

## Logging

The script automatically saves:
- Configuration parameters
- Population evolution statistics  
- Best individuals per generation
- Test evaluation results
- Visualizations of the evolutionary process

Logs are saved in `./logs/` directory with timestamp-based naming.
