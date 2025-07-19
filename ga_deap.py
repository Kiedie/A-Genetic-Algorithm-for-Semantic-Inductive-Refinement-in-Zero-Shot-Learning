import random
import pathlib
import numpy as np
import multiprocessing
import os
import json
import datetime
import uuid
import csv
from copy import deepcopy
import argparse
import glob

from deap import base, creator, tools, algorithms
from deap.algorithms import varOr

from data.datareader import get_data
from data.split import SplitIntoFolds
from models.sae import SAE
from metrics.sae_eval import evaluate
# Import evaluators from their new location
from evaluators.sae_evaluator import SAEvaluator
from evaluators.test_evaluator import TestEvaluator

# --- DEAP Setup ---
# Create a fitness class that maximizes a single objective
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
# Create an individual class that is a list with the FitnessMax fitness
creator.create("Individual", list, fitness=creator.FitnessMax)



# --- Evaluation Function ---
# class SAEvaluator:
#     """
#     A wrapper class to compute fitness for a DEAP-based GA.
#     The fitness is the ZSL accuracy of an SAE model trained on a subset of semantic features.
#     Maintains separate SAE instances for each fold (or single fold in non-CV mode).
#     """
#     def __init__(self, folds, all_attributes, max_features=None, error_score=float('nan'), use_cache=True):
#         self.folds = folds
#         self.all_attributes = all_attributes
#         self.error_score = error_score
#         self.use_cache = use_cache
#         self.max_features = max_features
        
#         # Create one SAE model per fold
#         self.sae_models = [SAE() for _ in range(len(folds))]
        
#         # Simple cache for evaluations
#         if use_cache:
#             self._evaluate_cached = lru_cache(maxsize=10000)(self._evaluate_individual)
        
#     def _evaluate_individual(self, individual_tuple):
#         """
#         Actual evaluation function for a given individual (feature mask).
#         Individual is converted to tuple for hashability when using cache.
#         For cross-validation, it averages results across all folds.
#         """
#         try:
#             # Convert tuple back to numpy array
#             mask = np.array(individual_tuple, dtype=bool)
            
#             # If no features are selected or exceeds max_features, return 0 fitness
#             num_selected = np.sum(mask)
#             if num_selected == 0 or (self.max_features is not None and num_selected > self.max_features):
#                 return 0.0

#             # Evaluate on all folds (could be just one fold for non-CV)
#             fold_accuracies = []
#             for i, (train_dataset, val_dataset) in enumerate(self.folds):
#                 # Select attributes based on the mask
#                 selected_train_attributes = train_dataset.att[:, mask]
#                 selected_all_attributes = self.all_attributes[:, mask]

#                 # Train SAE on this fold
#                 self.sae_models[i].fit(train_dataset.features, selected_train_attributes)

#                 # Evaluate on validation fold
#                 acc, _ = evaluate(
#                     model=self.sae_models[i],
#                     attributes=selected_all_attributes,
#                     eval_features=val_dataset.features,
#                     eval_classes=val_dataset.classes,
#                     eval_labels=val_dataset.labels
#                 )
#                 fold_accuracies.append(acc)
            
#             # Return average accuracy across all folds
#             return np.mean(fold_accuracies)
            
#         except Exception as e:
#             print(f"Error during evaluation: {e}")
#             return self.error_score

#     def evaluate_fitness(self, individual):
#         """
#         Calculates the fitness score for a given individual (feature mask).
#         Handles caching if enabled.
#         """
#         # Convert individual to tuple for hashability
#         individual_tuple = tuple(individual)
        
#         if self.use_cache:
#             result = self._evaluate_cached(individual_tuple)
#         else:
#             result = self._evaluate_individual(individual_tuple)
            
#         return (result,)

# --- Logging Functions ---
def create_log_directory(log_path=None, continue_path=None):
    """Create a unique directory for logging this GA run"""
    if continue_path:
        # If continuing from previous run, use the same directory but append "_continued"
        log_dir = pathlib.Path(continue_path + "_continued")
    else:
        # Create a new directory for a fresh run
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        
        # Use provided log path or default if none
        base_log_dir = pathlib.Path(log_path) if log_path else pathlib.Path("logs")
        log_dir = base_log_dir / f"ga_run_{timestamp}_{unique_id}"
    
    # Create main directory and subdirectories
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "generations").mkdir(exist_ok=True)
    
    return log_dir

def save_config(log_dir, args, dataset_info):
    """Save configuration parameters to a JSON file"""
    # Handle both argparse.Namespace and dict objects
    if not isinstance(args, dict):
        args = vars(args)
        
    config = {
        "dataset": args["dataset"],
        "seed": args["seed"],
        "preprocessing": args["preprocessing"],
        "orig_attribute": args["orig_attribute"],
        "scaler": args["scaler_str"],
        "ga_params": {
            "population_size": args["population_size"],
            "generations": args["generations"],
            "crossover_probability": args["crossover_probability"],
            "mutation_probability": args["mutation_probability"],
            "tournament_size": args["tournament_size"],
            "elitism": args["elitism"],
            "max_features": args["max_features"],
            "algorithm": args["algorithm"],
            "n_jobs": args["n_jobs"]
        },
        "dataset_info": dataset_info
    }
    
    with open(log_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

def log_population(log_dir, generation, population, stats):
    """Save population data for a given generation"""
    gen_dir = log_dir / "generations"
    
    # Extract population data
    pop_data = []
    for i, ind in enumerate(population):
        pop_data.append({
            "id": i,
            "mask": [int(bit) for bit in ind],
            "fitness": ind.fitness.values[0] if ind.fitness.valid else None,
            "num_features": sum(ind)
        })
    
    # Save population data
    with open(gen_dir / f"gen_{generation:03d}.json", "w") as f:
        json.dump(pop_data, f, indent=2)
    
    # Return stats for adding to statistics.csv
    return stats

def save_final_results(log_dir, best_individual, logbook, pop):
    """Save the final results and best individual"""
    # Save best individual
    best_data = {
        "mask": [int(bit) for bit in best_individual],
        "fitness": best_individual.fitness.values[0],
        "num_features": sum(best_individual),
        "feature_indices": [i for i, bit in enumerate(best_individual) if bit]
    }
    
    with open(log_dir / "best_individual.json", "w") as f:
        json.dump(best_data, f, indent=2)
    
    # Save logbook
    with open(log_dir / "logbook.json", "w") as f:
        # Convert logbook to serializable format
        logbook_data = [dict(chapter) for chapter in logbook]
        json.dump(logbook_data, f, indent=2)
    
    # Save final population
    final_pop = []
    for i, ind in enumerate(pop):
        final_pop.append({
            "id": i,
            "mask": [int(bit) for bit in ind],
            "fitness": ind.fitness.values[0] if ind.fitness.valid else None,
            "num_features": sum(ind)
        })
    
    with open(log_dir / "final_population.json", "w") as f:
        json.dump(final_pop, f, indent=2)

def write_statistics_csv(log_dir, stats_history):
    """Write all statistics to a CSV file"""
    with open(log_dir / "statistics.csv", "w", newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        header = ["Generation"]
        if stats_history and len(stats_history) > 0:
            header.extend(stats_history[0].keys())
        writer.writerow(header)
        
        # Write data
        for gen, stats in enumerate(stats_history):
            row = [gen]
            row.extend(stats.values())
            writer.writerow(row)

# --- Test Evaluation Function ---
# class TestEvaluator:
#     """
#     Evaluates models on test data periodically during evolution.
#     Uses an independent SAE instance to avoid contamination.
#     """
#     def __init__(self, train_dataset, test_seen_dataset, test_unseen_dataset, all_attributes, 
#                  eval_frequency=10, boundary=False, epsilon=3.0, hitk=1):
#         self.train_dataset = train_dataset
#         self.test_seen_dataset = test_seen_dataset
#         self.test_unseen_dataset = test_unseen_dataset
#         self.all_attributes = all_attributes
#         self.eval_frequency = eval_frequency
#         self.boundary = boundary
#         self.epsilon = epsilon
#         self.hitk = hitk
        
#         # Create an independent SAE model for test evaluation
#         self.model = SAE()
        
#         # Store results
#         self.test_results = {
#             'generations': [],
#             'seen_acc': [],
#             'unseen_acc': [],
#             'h_mean': []
#         }
    
#     def should_evaluate(self, generation):
#         """Determine if evaluation should be performed at this generation"""
#         return generation % self.eval_frequency == 0
    
#     def evaluate(self, best_individual, generation):
#         """
#         Evaluate the best individual on test data.
        
#         Parameters:
#         -----------
#         best_individual : list or numpy.ndarray
#             Binary mask of selected features
#         generation : int
#             Current generation number
            
#         Returns:
#         --------
#         dict
#             Dictionary containing test metrics
#         """
#         # Convert to numpy array if needed
#         if not isinstance(best_individual, np.ndarray):
#             best_mask = np.array(best_individual, dtype=bool)
#         else:
#             best_mask = best_individual.astype(bool)
        
#         # Extract selected attributes
#         selected_train_attributes = self.train_dataset.att[:, best_mask]
#         selected_all_attributes = self.all_attributes[:, best_mask]
        
#         # Train the model
#         self.model.fit(self.train_dataset.features, selected_train_attributes)
        
#         # Evaluate on test_seen
#         from metrics.sae_eval import evaluate
#         seen_acc, _ = evaluate(
#             model=self.model,
#             attributes=selected_all_attributes,
#             eval_features=self.test_seen_dataset.features,
#             eval_classes=self.test_seen_dataset.classes,
#             eval_labels=self.test_seen_dataset.labels,
#             boundary=self.boundary,
#             epsilon=self.epsilon,
#             hitk=self.hitk
#         )
        
#         # Evaluate on test_unseen
#         unseen_acc, _ = evaluate(
#             model=self.model,
#             attributes=selected_all_attributes,
#             eval_features=self.test_unseen_dataset.features,
#             eval_classes=self.test_unseen_dataset.classes,
#             eval_labels=self.test_unseen_dataset.labels,
#             boundary=self.boundary,
#             epsilon=self.epsilon,
#             hitk=self.hitk
#         )
        
#         # Calculate harmonic mean
#         h_mean = 2 * seen_acc * unseen_acc / (seen_acc + unseen_acc) if (seen_acc + unseen_acc) > 0 else 0
        
#         # Store results
#         self.test_results['generations'].append(generation)
#         self.test_results['seen_acc'].append(float(seen_acc))
#         self.test_results['unseen_acc'].append(float(unseen_acc))
#         self.test_results['h_mean'].append(float(h_mean))
        
#         return {
#             'seen_acc': seen_acc,
#             'unseen_acc': unseen_acc,
#             'h_mean': h_mean
#         }
    
#     def save_results(self, log_dir):
#         """Save test evaluation results to file"""
#         with open(log_dir / "test_evaluation.json", "w") as f:
#             json.dump(self.test_results, f, indent=2)
        
#         # Also generate a plot if matplotlib is available
#         try:
#             self._generate_plot(log_dir)
#         except Exception as e:
#             print(f"Warning: Could not create test progress plot: {e}")
    
#     def _generate_plot(self, log_dir):
#         """Generate a plot of test metrics over generations"""
#         import matplotlib.pyplot as plt
        
#         plt.figure(figsize=(12, 7))
        
#         plt.plot(self.test_results['generations'], self.test_results['seen_acc'], 
#                  'b-', label='Test Seen Accuracy')
#         plt.plot(self.test_results['generations'], self.test_results['unseen_acc'], 
#                  'r-', label='Test Unseen Accuracy')
#         plt.plot(self.test_results['generations'], self.test_results['h_mean'], 
#                  'g-', label='Harmonic Mean')
        
#         plt.xlabel('Generation')
#         plt.ylabel('Accuracy (%)')
#         plt.title('Test Performance Across Generations')
#         plt.legend()
#         plt.grid(True)
        
#         plt.savefig(log_dir / "test_progress_plot.png", dpi=300, bbox_inches='tight')

def eaMuPlusLambdaWithLog(population, toolbox, mu, lambda_, cxpb, mutpb, ngen,
                   stats=None, halloffame=None, verbose=__debug__, log_dir=None, 
                   test_evaluator=None):
    r"""This is the :math:`(\mu + \lambda)` evolutionary algorithm with built-in logging.

    :param population: A list of individuals.
    :param toolbox: A :class:`~deap.base.Toolbox` that contains the evolution
                    operators.
    :param mu: The number of individuals to select for the next generation.
    :param lambda\_: The number of children to produce at each generation.
    :param cxpb: The probability that an offspring is produced by crossover.
    :param mutpb: The probability that an offspring is produced by mutation.
    :param ngen: The number of generation.
    :param stats: A :class:`~deap.tools.Statistics` object that is updated
                  inplace, optional.
    :param halloffame: A :class:`~deap.tools.HallOfFame` object that will
                       contain the best individuals, optional.
    :param verbose: Whether or not to log the statistics.
    :param log_dir: Directory where to save generation logs.
    :param test_evaluator: A TestEvaluator object to evaluate on test data periodically.
    :returns: The final population
    :returns: A class:`~deap.tools.Logbook` with the statistics of the
              evolution.
    :returns: A list with all the statistics for each generation
    """
    logbook = tools.Logbook()
    logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])
    
    # List to store statistics for each generation
    stats_history = []

    # Evaluate the individuals with an invalid fitness
    invalid_ind = [ind for ind in population if not ind.fitness.valid]
    fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit

    if halloffame is not None:
        halloffame.update(population)

    record = stats.compile(population) if stats is not None else {}
    logbook.record(gen=0, nevals=len(invalid_ind), **record)
    
    # Log initial population (generation 0)
    if log_dir is not None:
        stats_history.append(deepcopy(record))
        log_population(log_dir, 0, population, record)
        
    # Initial test evaluation if available
    if test_evaluator is not None and halloffame:
        if test_evaluator.should_evaluate(0):
            test_metrics = test_evaluator.evaluate(halloffame[0], 0)
            if verbose:
                print(f"Gen 0 Test: Seen={test_metrics['seen_acc']:.2f}%, " +
                      f"Unseen={test_metrics['unseen_acc']:.2f}%, " +
                      f"H-mean={test_metrics['h_mean']:.2f}%")
        
    if verbose:
        print(logbook.stream)

    # Begin the generational process
    for gen in range(1, ngen + 1):
        # Vary the population
        offspring = varOr(population, toolbox, lambda_, cxpb, mutpb)

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        # Update the hall of fame with the generated individuals
        if halloffame is not None:
            halloffame.update(offspring)

        # Select the next generation population
        population[:] = toolbox.select(population + offspring, mu)

        # Update the statistics with the new population
        record = stats.compile(population) if stats is not None else {}
        logbook.record(gen=gen, nevals=len(invalid_ind), **record)
        
        # Log this generation
        if log_dir is not None:
            stats_history.append(deepcopy(record))
            log_population(log_dir, gen, population, record)
        
        # Perform test evaluation if it's time
        if test_evaluator is not None and halloffame and test_evaluator.should_evaluate(gen):
            test_metrics = test_evaluator.evaluate(halloffame[0], gen)
            if verbose:
                print(f"Gen {gen} Test: Seen={test_metrics['seen_acc']:.2f}%, " +
                      f"Unseen={test_metrics['unseen_acc']:.2f}%, " +
                      f"H-mean={test_metrics['h_mean']:.2f}%")
            
        if verbose:
            print(logbook.stream)

    # Final test evaluation if evaluator exists
    if test_evaluator is not None and halloffame:
        if not test_evaluator.should_evaluate(ngen):  # Only if not already evaluated
            test_metrics = test_evaluator.evaluate(halloffame[0], ngen)
            if verbose:
                print(f"Final Test: Seen={test_metrics['seen_acc']:.2f}%, " +
                      f"Unseen={test_metrics['unseen_acc']:.2f}%, " +
                      f"H-mean={test_metrics['h_mean']:.2f}%")
        
        # Save test results
        if log_dir is not None:
            test_evaluator.save_results(log_dir)

    return population, logbook, stats_history


def load_previous_run(continue_from):
    """Load configuration and population from a previous run"""
    continue_path = pathlib.Path(continue_from)
    
    if not continue_path.exists():
        raise FileNotFoundError(f"Path {continue_path} does not exist")
    
    # Load configuration
    config_path = continue_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file {config_path} not found")
    
    with open(config_path, "r") as f:
        config = json.load(f)
    
    # Try to load final population or the last generation
    population = None
    gen_number = 0
    
    # First, try to load final_population.json
    final_pop_path = continue_path / "final_population.json"
    if final_pop_path.exists():
        with open(final_pop_path, "r") as f:
            population_data = json.load(f)
        
        # Load logbook to determine the number of generations
        logbook_path = continue_path / "logbook.json"
        if logbook_path.exists():
            with open(logbook_path, "r") as f:
                logbook_data = json.load(f)
                gen_number = len(logbook_data)
    else:
        # If no final_population.json, find the latest generation file
        gen_files = sorted(glob.glob(str(continue_path / "generations" / "gen_*.json")))
        if gen_files:
            last_gen_file = gen_files[-1]
            gen_number = int(last_gen_file.split("_")[-1].split(".")[0])
            
            with open(last_gen_file, "r") as f:
                population_data = json.load(f)
        else:
            raise FileNotFoundError(f"No population data found in {continue_path}")
    
    print(f"Loaded population from generation {gen_number}")
    
    return config, population_data, gen_number

def create_population_from_data(toolbox, population_data):
    """Create DEAP individuals from loaded population data"""
    population = []
    for ind_data in population_data:
        # Create individual from mask
        ind = creator.Individual(ind_data["mask"])
        # Set fitness if available
        if ind_data["fitness"] is not None:
            ind.fitness.values = (ind_data["fitness"],)
        
        population.append(ind)
    
    return population

# --- Main GA execution ---
if __name__ == '__main__':
    # --- Parse Arguments ---
    parser = argparse.ArgumentParser(description='Genetic Algorithm for SAE Feature Selection')
    
    # Dataset parameters
    data_group = parser.add_argument_group('Dataset Parameters')
    data_group.add_argument('--dataset', type=str, default='CUB', help='Dataset name (default: CUB)')
    data_group.add_argument('--preprocessing', action='store_true', help='Apply preprocessing to features')
    data_group.add_argument('--orig-attribute', action='store_true', help='Use original attributes')
    data_group.add_argument('--scaler-str', type=str, default='StandardScaler', help='Scaler to use (default: StandardScaler)')
    
    # GA parameters
    ga_group = parser.add_argument_group('Genetic Algorithm Parameters')
    ga_group.add_argument('--population-size', type=int, default=50, help='Population size (default: 50)')
    ga_group.add_argument('--generations', type=int, default=100, help='Number of generations (default: 100)')
    ga_group.add_argument('--crossover-probability', type=float, default=0.2, help='Crossover probability (default: 0.2)')
    ga_group.add_argument('--mutation-probability', type=float, default=0.8, help='Mutation probability (default: 0.8)')
    ga_group.add_argument('--tournament-size', type=int, default=3, help='Tournament selection size (default: 3)')
    ga_group.add_argument('--elitism', action='store_true', default=True, help='Use elitism')
    ga_group.add_argument('--max-features', type=int, default=None, help='Maximum number of features to select (default: None)')
    ga_group.add_argument('--keep-top-k', type=int, default=1, help='Number of top individuals to keep (default: 1)')
    ga_group.add_argument('--algorithm', type=str, default='eaMuPlusLambda', choices=['eaMuPlusLambda', 'eaSimple'], 
                           help='GA algorithm to use (default: eaMuPlusLambda)')
    ga_group.add_argument('--refit', action='store_true', help='Refit model with best features')
    
    # Cross-validation parameters
    cv_group = parser.add_argument_group('Cross-validation Parameters')
    cv_group.add_argument('--cv', action='store_true', help='Use cross-validation')
    cv_group.add_argument('--n-splits', type=int, default=5, help='Number of cross-validation folds (default: 5)')
    
    # Execution parameters
    exec_group = parser.add_argument_group('Execution Parameters')
    exec_group.add_argument('--n-jobs', type=int, default=1, help='Number of parallel jobs, -1 for all cores (default: 1)')
    exec_group.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    exec_group.add_argument('--error-score', type=float, default=float('nan'), help='Score to return if an error occurs (default: NaN)')
    exec_group.add_argument('--use-cache', action='store_true', default=True, help='Cache evaluation results')
    exec_group.add_argument('--verbose', action='store_true', default=True, help='Print verbose output')
    exec_group.add_argument('--log-path', type=str, default='logs', 
                            help='Path to directory for saving logs (default: ./logs)')
    
    # Add argument for continuing from previous run
    exec_group.add_argument('--continue-from', type=str, help='Path to a previous run log directory to continue from')
    
    # Add test evaluation parameters
    test_group = parser.add_argument_group('Test Evaluation Parameters')
    test_group.add_argument('--test-eval', action='store_true', help='Periodically evaluate on test data')
    test_group.add_argument('--test-frequency', type=int, default=10, help='Test evaluation frequency (every N generations)')
    test_group.add_argument('--boundary', action='store_true', help='Use boundary-based evaluation')
    test_group.add_argument('--epsilon', type=float, default=3.0, help='Epsilon for boundary calculation')
    test_group.add_argument('--hitk', type=int, default=1, help='Top-k accuracy to compute')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Variables to keep track of continuation
    start_gen = 0
    previous_population = None
    
    # Check if continuing from previous run
    if args.continue_from:
        try:
            prev_config, prev_population_data, prev_gen_number = load_previous_run(args.continue_from)
            
            # Copy args for later modification check
            old_args = deepcopy(args)
            
            # Update arguments from loaded config if requested
            if args.verbose:
                print(f"Continuing from previous run: {args.continue_from}")
                print(f"Previous run completed {prev_gen_number} generations")
            
            # Set start generation for continuation
            start_gen = prev_gen_number
            previous_population = prev_population_data
            
            # Update dataset from config
            args.dataset = prev_config["dataset"]
            args.preprocessing = prev_config["preprocessing"]
            args.orig_attribute = prev_config["orig_attribute"]
            args.scaler_str = prev_config["scaler"]
            
            # Update GA parameters
            args.population_size = prev_config["ga_params"]["population_size"]
            args.crossover_probability = prev_config["ga_params"]["crossover_probability"]
            args.mutation_probability = prev_config["ga_params"]["mutation_probability"]
            args.tournament_size = prev_config["ga_params"]["tournament_size"]
            args.elitism = prev_config["ga_params"]["elitism"]
            args.max_features = prev_config["ga_params"]["max_features"]
            args.algorithm = prev_config["ga_params"]["algorithm"]
            
            # Update cross-validation parameters
            args.seed = prev_config["seed"]
            args.cv = prev_config["dataset_info"]["cv"]
            args.n_splits = prev_config["dataset_info"]["n_splits"]
            
            # Check if args have changed comparing args to 
            if args.verbose:
                for key, value in vars(args).items():
                    if key in vars(old_args) and vars(old_args)[key] != value:
                        print(f"Updated argument: {key} changed from {vars(old_args)[key]} to {value}")
            

        except Exception as e:
            print(f"Error loading previous run: {e}")
            print("Starting a new run instead.")
            args.continue_from = None
    
    # --- Random seed ---
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    
    # --- Data Loading ---
    path_data = pathlib.Path(f"data/{args.dataset}")
    trainval_dataset, test_seen_dataset, test_unseen_dataset, attribute = get_data(path_data, args, trainval=True, preprocessing=args.preprocessing)
    
    # --- Create Log Directory ---
    log_dir = create_log_directory(args.continue_from)
    if args.verbose:
        print(f"Logging GA run to {log_dir}")
    
    # Save configuration information
    dataset_info = {
        "num_features": trainval_dataset.features.shape[1],
        "num_attributes": trainval_dataset.att.shape[1],
        "train_size": len(trainval_dataset.features),
        "cv": args.cv,
        "n_splits": args.n_splits if args.cv else 0
    }
    save_config(log_dir, args, dataset_info)
    
    # --- Evaluator Setup ---
    if args.cv:
        # Create folds using the split_via_classes_per_folds method
        splitter = SplitIntoFolds(n_splits=args.n_splits, show=args.verbose, seed=args.seed)
        folds = list(splitter.split_via_classes_per_folds(
            features=trainval_dataset.features,
            labels=trainval_dataset.labels,
            attribute=attribute,
            preprocessing=args.preprocessing
        ))
        
        if args.verbose:
            print(f"Using {args.n_splits}-fold cross-validation")
    else:
        # Use separate train and validation sets - create a single "fold"
        train_dataset, val_dataset, _, _, attribute = get_data(path_data, args, trainval=False, preprocessing=args.preprocessing)
        
        # Create a list with a single fold (train_dataset, val_dataset)
        folds = [(train_dataset, val_dataset)]
        
        if args.verbose:
            print("Using train/validation split as a single fold")
    
    # Create evaluator with folds (same code for both CV and non-CV)
    evaluator = SAEvaluator(
        folds=folds,
        all_attributes=attribute,
        max_features=args.max_features,
        error_score=args.error_score,
        use_cache=args.use_cache
    )
    
    test_evaluator = None
    if args.test_eval:
        # Create test evaluator if test evaluation is enabled
        test_evaluator = TestEvaluator(
            train_dataset=trainval_dataset,
            test_seen_dataset=test_seen_dataset,
            test_unseen_dataset=test_unseen_dataset,
            all_attributes=attribute,
            eval_frequency=args.test_frequency,
            boundary=args.boundary,
            epsilon=args.epsilon,
            hitk=args.hitk
        )

    # --- Toolbox Setup ---
    toolbox = base.Toolbox()
    
    # Set up parallel processing if n_jobs != 1
    if args.n_jobs != 1:
        pool_size = multiprocessing.cpu_count() if args.n_jobs == -1 else args.n_jobs
        pool = multiprocessing.Pool(processes=pool_size)
        toolbox.register("map", pool.map)
    
    # Attribute generator: generates 0 or 1
    toolbox.register("attr_bool", random.randint, 0, 1)
    
    # Structure initializers
    # Individual: a list of 0s/1s of length equal to number of attributes
    num_attributes = trainval_dataset.att.shape[1]
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=num_attributes)
    # Population: a list of individuals
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Genetic operators
    toolbox.register("evaluate", evaluator.evaluate_fitness)
    toolbox.register("mate", tools.cxUniform, indpb=0.5)  # Uniform crossover with 0.5 probability per bit
    toolbox.register("mutate", tools.mutFlipBit, indpb=1.0/num_attributes)  # 1/L probability to flip each bit
    toolbox.register("select", tools.selTournament, tournsize=args.tournament_size)

    # Create population - either new or from previous run
    if previous_population:
        # Create population from loaded data
        pop = create_population_from_data(toolbox, previous_population)
        if args.verbose:
            print(f"Continuing with population of {len(pop)} individuals")
    else:
        # Create a new population
        pop = toolbox.population(n=args.population_size)
    
    # To store the best individuals
    hof = tools.HallOfFame(args.keep_top_k)
    
    # Update hall of fame with existing population if continuing
    if previous_population:
        for ind in pop:
            if ind.fitness.valid:
                hof.update([ind])
    
    # Statistics
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    if args.verbose:
        if previous_population:
            print(f"Continuing DEAP Genetic Algorithm from generation {start_gen}")
        else:
            print("Starting DEAP Genetic Algorithm for feature selection...")
    
    # List to store statistics for each generation
    stats_history = []
    
    # Run the GA using the selected algorithm
    if args.algorithm == 'eaMuPlusLambda' and args.elitism:
        # Use our modified version with built-in logging
        # Note: The algorithm assumes we're starting from generation 0
        # We'll need to adjust the total generations if continuing
        remaining_gens = args.generations - start_gen
        
        pop, logbook, stats_history = eaMuPlusLambdaWithLog(
            pop, toolbox, 
            mu=args.population_size, 
            lambda_=args.population_size, 
            cxpb=args.crossover_probability, 
            mutpb=args.mutation_probability, 
            ngen=remaining_gens, 
            stats=stats, 
            halloffame=hof, 
            verbose=args.verbose,
            log_dir=log_dir,
            test_evaluator=test_evaluator  # Pass test evaluator
        )
    else:
        # Default to eaSimple with manual logging
        for gen in range(args.generations):
            # Evolve population for one generation
            pop, logbook = algorithms.eaSimple(
                pop, toolbox, 
                cxpb=args.crossover_probability, 
                mutpb=args.mutation_probability, 
                ngen=1, 
                stats=stats, 
                halloffame=hof, 
                verbose=False
            )
            
            # Log this generation
            if logbook:
                stats_history.append(deepcopy(logbook[-1]))
                log_population(log_dir, gen, pop, logbook[-1])
            
            # Print progress if verbose
            if args.verbose and gen % 10 == 0:
                print(f"Generation {gen}/{args.generations} - Best fitness: {hof[0].fitness.values[0] if hof else 'N/A'}")

            # Add test evaluation to eaSimple path
            if test_evaluator is not None and test_evaluator.should_evaluate(gen) and hof:
                test_metrics = test_evaluator.evaluate(hof[0], gen)
                if args.verbose:
                    print(f"Gen {gen} Test: Seen={test_metrics['seen_acc']:.2f}%, " +
                          f"Unseen={test_metrics['unseen_acc']:.2f}%, " +
                          f"H-mean={test_metrics['h_mean']:.2f}%")
        
        # Final test evaluation for eaSimple path
        if test_evaluator is not None and hof:
            test_evaluator.save_results(log_dir)
    
    # Close multiprocessing pool if it exists
    if args.n_jobs != 1:
        pool.close()
        pool.join()

    # --- Results ---
    best_individual = hof[0]
    best_mask = np.array(best_individual, dtype=bool)
    
    if args.verbose:
        print("\n--- Results ---")
        print(f"Best individual (feature mask): \n{np.array(best_individual)}")
        print(f"Best validation accuracy: {best_individual.fitness.values[0]:.2f}%")
        print(f"Number of selected features: {np.sum(best_mask)}")
        print(f"Selected feature indices: {np.where(best_mask)[0]}")
    
    # Save final results - stats_history is already populated by eaMuPlusLambdaWithLog
    save_final_results(log_dir, best_individual, logbook, pop)
    write_statistics_csv(log_dir, stats_history)
    
    if args.verbose:
        print(f"\nComplete log saved to: {log_dir}")
    
    best_mask = np.array(best_individual, dtype=bool)
    
    if args.verbose:
        print("\n--- Results ---")
        print(f"Best individual (feature mask): \n{np.array(best_individual)}")
        print(f"Best validation accuracy: {best_individual.fitness.values[0]:.2f}%")
        print(f"Number of selected features: {np.sum(best_mask)}")
        print(f"Selected feature indices: {np.where(best_mask)[0]}")
    
    # Save final results - stats_history is already populated by eaMuPlusLambdaWithLog
    save_final_results(log_dir, best_individual, logbook, pop)
    write_statistics_csv(log_dir, stats_history)
    
    if args.verbose:
        print(f"\nComplete log saved to: {log_dir}")
    
    # Add visualization generation
    try:
        from viz.plots import visualize_ga_run
        print("\nGenerating visualizations...")
        visualize_ga_run(str(log_dir), check_continuations=args.continue_from is not None)  
        print("Visualizations generated successfully!")
    except ImportError:
        print("\nVisualization module not found. Skipping visualization generation.")
        print("To generate visualizations, run: python -m viz.plots " + str(log_dir))
    except Exception as e:
        print(f"\nError generating visualizations: {e}")
        print("You can generate visualizations later by running: python -m viz.plots " + str(log_dir))
    
    # Add a section in the final results printout to show the best test performance if available
    if args.test_eval and test_evaluator and test_evaluator.test_results['h_mean']:
        best_idx = np.argmax(test_evaluator.test_results['h_mean'])
        best_gen = test_evaluator.test_results['generations'][best_idx]
        best_seen = test_evaluator.test_results['seen_acc'][best_idx]
        best_unseen = test_evaluator.test_results['unseen_acc'][best_idx]
        best_hmean = test_evaluator.test_results['h_mean'][best_idx]
        
        print("\n--- Best Test Performance (Gen {}) ---".format(best_gen))
        print(f"Test Seen Accuracy: {best_seen:.2f}%")
        print(f"Test Unseen Accuracy: {best_unseen:.2f}%")
        print(f"Harmonic Mean: {best_hmean:.2f}%")

