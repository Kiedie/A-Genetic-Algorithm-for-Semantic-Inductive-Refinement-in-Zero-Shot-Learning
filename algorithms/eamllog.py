from utils.logging_utils import log_population
from models.sae import SAE
from deap import tools
from copy import deepcopy
from deap.algorithms import varOr

def eaMuPlusLambdaWithLog(population, toolbox, mu, lambda_, cxpb, mutpb, ngen,
                   stats=None, halloffame=None, verbose=__debug__, log_dir=None, 
                   test_evaluator=None, evaluator=None, dynamic_train=False, 
                   fold_change_frequency=10, num_folds=5):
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
        # Dynamic fold change for dynamic training
        if dynamic_train and evaluator and gen % fold_change_frequency == 0:
            current_fold_idx = (gen // fold_change_frequency) % num_folds
            evaluator.set_current_fold(current_fold_idx)
            if verbose:
                print(f"Gen {gen}: Switched to fold {current_fold_idx}/{num_folds-1}")
        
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
