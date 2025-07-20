# IGPL: Interpretable Genetic Programming for Zero-Shot Learning

## GA-DEAP: Genetic Algorithm for Feature Selection in Zero-Shot Learning

This repository contains an implementation of a genetic algorithm for feature selection in Semantic Autoencoders (SAE) for zero-shot learning. The main script `ga_deap.py` leverages the DEAP (Distributed Evolutionary Algorithms in Python) framework to evolve optimal subsets of semantic attributes that improve classification performance.

## Overview

The `ga_deap.py` script implements a genetic algorithm approach to select the most informative semantic attributes for zero-shot learning tasks. It optimizes the subset of attributes used by a Semantic Autoencoder model, which learns a projection from visual feature space to semantic space. By selecting the most discriminative attributes, the model can achieve better generalization to unseen classes.

## Genetic Algorithm Implementation

### DEAP Framework

The implementation uses DEAP, a robust framework for evolutionary computation. The genetic algorithm operates on binary chromosomes where:
- Each gene (bit) represents whether a specific semantic attribute is selected (1) or not (0)
- The fitness function evaluates the zero-shot learning accuracy on validation data
- Selection uses tournament selection to choose individuals for reproduction
- Crossover combines parent chromosomes with uniform crossover
- Mutation randomly flips bits with a probability of 1/L per bit (where L is chromosome length)

### Evolutionary Algorithms

The script supports two primary evolutionary algorithms:

1. **eaMuPlusLambda** (μ+λ): 
   - Creates λ offspring from μ parents
   - Selects the next generation from both parents and offspring (μ+λ)
   - Implements elitism naturally as the best individuals are always preserved
   - Better suited for maintaining diversity and finding global optima
   - Our implementation includes built-in logging via `eaMuPlusLambdaWithLog`

2. **eaSimple**:
   - Standard generational replacement
   - Creates a new population of the same size in each generation
   - Simpler implementation with fewer parameters
   - May converge more quickly but potentially to local optima

### Feature Selection Process

The genetic algorithm:
1. Initializes a population of random binary feature masks
2. Evaluates each individual by training an SAE with the selected features
3. Selects individuals for reproduction based on fitness (accuracy)
4. Creates new individuals through crossover and mutation
5. Repeats for a specified number of generations
6. Returns the best-performing feature subset

## SAE Model

The Semantic Autoencoder (SAE) learns a projection from visual feature space to semantic attribute space. This enables zero-shot learning by:
1. Projecting visual features of unseen classes to semantic space
2. Finding the nearest semantic prototype (class description) in that space

The `SAEvaluator` class handles:
- Training the SAE model with selected features
- Cross-validation to prevent overfitting
- Computing the fitness score based on classification accuracy

## Command Line Arguments

The script supports numerous configuration options via command line arguments, organized into several groups:

### Dataset Parameters
- `--dataset`: Dataset name (default: CUB)
- `--preprocessing`: Apply preprocessing to features
- `--orig-attribute`: Use original attributes
- `--scaler-str`: Scaler to use (default: StandardScaler)

### Genetic Algorithm Parameters
- `--population-size`: Population size (default: 50)
- `--generations`: Number of generations (default: 100)
- `--crossover-probability`: Crossover probability (default: 0.2)
- `--mutation-probability`: Mutation probability (default: 0.8)
- `--tournament-size`: Tournament selection size (default: 3)
- `--elitism`: Use elitism
- `--max-features`: Maximum number of features to select
- `--algorithm`: GA algorithm to use ('eaMuPlusLambda' or 'eaSimple')

### Cross-validation Parameters
- `--cv`: Use cross-validation
- `--n-splits`: Number of cross-validation folds (default: 5)

### Execution Parameters
- `--n-jobs`: Number of parallel jobs (-1 for all cores)
- `--seed`: Random seed (default: 42)
- `--use-cache`: Cache evaluation results
- `--verbose`: Print verbose output
- `--log-path`: Path for saving logs
- `--continue-from`: Path to a previous run to continue from

### Test Evaluation Parameters
- `--test-eval`: Periodically evaluate on test data
- `--test-frequency`: Test evaluation frequency (every N generations)
- `--boundary`: Use boundary-based evaluation
- `--epsilon`: Epsilon for boundary calculation
- `--hitk`: Top-k accuracy to compute

## Expected Data Structure

The script expects data to be organized in a specific structure not included in the repository:

```
./data/
└── {dataset}/
    ├── att_splits.mat      # Contains attribute data and train/test splits
    ├── features.mat        # Visual features extracted from images
    └── res101.mat          # (Alternative feature file depending on dataset)
```

### Data Components

1. **Visual Features**: High-dimensional representations extracted from images using pre-trained deep neural networks (e.g., ResNet)

2. **Class Attributes**: Semantic descriptions of classes as attribute vectors
   - Binary (0/1) or continuous values indicating presence/strength of attributes
   - Same dimensionality for all classes, seen and unseen

3. **Data Splits**:
   - **Train**: Features and attributes from seen classes for training
   - **Validation**: Features from seen classes for validation
   - **Test Seen**: Features from seen classes for testing
   - **Test Unseen**: Features from unseen classes for zero-shot evaluation

### Supported Datasets

The script is designed to work with standard ZSL datasets like:
- **CUB**: Caltech-UCSD Birds-200-2011 (fine-grained bird species)
- **AWA2**: Animals with Attributes 2
- **SUN**: SUN Attribute Database
- **aPY**: Attribute Pascal and Yahoo

## Logging and Visualization

The script includes comprehensive logging functionality:
- Saves configuration, populations, and statistics for each generation
- Records best individuals and their performance
- Creates visualizations of the evolutionary process
- Enables continuation of previous runs
- Saves test performance metrics

## Testing and Evaluation

When enabled, the script can periodically evaluate models on test data:
- **Seen Classes**: Standard accuracy on classes used in training
- **Unseen Classes**: Zero-shot accuracy on novel classes
- **Harmonic Mean**: Balanced metric between seen and unseen accuracy
- **Boundary-based Evaluation**: Optional method to improve generalization

## Example Usage

Basic usage:
```bash
python ga_deap.py --dataset CUB --generations 100 --population-size 50 --test-eval
```

With cross-validation:
```bash
python ga_deap.py --dataset AWA2 --cv --n-splits 5 --n-jobs -1
```

Continue from previous run:
```bash
python ga_deap.py --continue-from ./logs/ga_run_2023-08-01_12-34-56
```
