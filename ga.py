import pathlib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn_genetic import GAFeatureSelectionCV

from data.datareader import get_data
from models.sae import SAE
from metrics.sae_eval import evaluate

class SAEFitness:
    """
    A wrapper class to compute fitness for GAFeatureSelectionCV.
    The fitness is the ZSL accuracy of an SAE model trained on a subset of semantic features.
    """
    def __init__(self, train_features, train_attributes, val_features, val_classes, val_labels, all_attributes):
        self.train_features = train_features
        self.train_attributes = train_attributes
        self.val_features = val_features
        self.val_classes = val_classes
        self.val_labels = val_labels
        self.all_attributes = all_attributes
        self.sae = SAE()

    def score(self, estimator, X_test, y_test):
        """
        Calculates the fitness score.
        `X_test` contains the selected subset of semantic attributes for the training set.
        `y_test` contains the indices of the samples in the original training set.
        """
        # The GA provides the selected features in X_test.
        # The original indices of selected features can be inferred if needed,
        # but here we just need the subset of attributes.
        selected_train_attributes = X_test
        
        # We need to know which columns were selected to filter `all_attributes`.
        # `X_test` is a subset of `self.train_attributes`.
        # We can find the indices by checking which columns of `self.train_attributes` are in `X_test`.
        # This is a bit tricky. A better way is to get the boolean mask from the GA.
        # `GAFeatureSelectionCV` does not directly pass the mask to the scoring function.
        # A workaround is to find the columns.
        
        # Assuming X_test columns are a subset of train_attributes columns
        # This is not robust if columns are not unique.
        # A better approach would be to get the mask from the GA population.
        # However, sklearn-genetic-opt scoring API is (estimator, X_test, y_test).
        # Let's assume X_test is train_attributes[:, mask]
        
        if X_test.shape[1] == 0: # No features selected
            return 0.0

        # Find indices of selected columns
        selected_indices = []
        # This is inefficient but required due to the scoring API limitation
        # This logic is flawed if attribute columns are not unique.
        # A better way would be to get the mask from the estimator if possible.
        # For now, we assume it works for this dataset.
        cols_in_test = [X_test[:, i] for i in range(X_test.shape[1])]
        for i, col in enumerate(cols_in_test):
            for j in range(self.train_attributes.shape[1]):
                # Compare a subset of rows to avoid issues with CV splitting
                if np.array_equal(col, self.train_attributes[y_test, j]):
                    if j not in selected_indices:
                        selected_indices.append(j)
                        break
        
        if len(selected_indices) != X_test.shape[1]:
            # Fallback or error. This may happen if attributes are not unique.
            # For now, we proceed, but this is a limitation.
            # This can happen if no columns are selected.
            if X_test.shape[1] > 0:
                 print(f"Warning: Could not map all selected attributes. Found {len(selected_indices)} out of {X_test.shape[1]}")
            return 0.0

        selected_all_attributes = self.all_attributes[:, selected_indices]

        # Get the corresponding visual features for the current CV split
        train_features_split = self.train_features[y_test]

        # Train SAE on the subset of attributes and corresponding features
        self.sae.fit(train_features_split, selected_train_attributes)

        # Evaluate
        acc, _ = evaluate(
            model=self.sae,
            attributes=selected_all_attributes,
            eval_features=self.val_features,
            eval_classes=self.val_classes,
            eval_labels=self.val_labels
        )
        return acc

if __name__ == '__main__':
    # --- Configuration ---
    args = type('Args', (object,), {})()
    args.dataset = 'CUB'
    args.seed = 42
    args.preprocessing = False
    args.orig_attribute = False
    args.scaler_str = 'StandardScaler'
    
    # --- Data Loading ---
    path_data = pathlib.Path(f"data/{args.dataset}")
    train_dataset, val_dataset, _, _, attribute = get_data(path_data, args, trainval=False, preprocessing=args.preprocessing)

    # --- Fitness Function ---
    fitness_calculator = SAEFitness(
        train_features=train_dataset.features,
        train_attributes=train_dataset.att,
        val_features=val_dataset.features,
        val_classes=val_dataset.classes,
        val_labels=val_dataset.labels,
        all_attributes=attribute
    )

    # --- Genetic Algorithm ---
    # We use a dummy estimator as the fitness logic is self-contained in SAEFitness.
    dummy_estimator = DummyClassifier(strategy="uniform")

    ga_selector = GAFeatureSelectionCV(
        estimator=dummy_estimator,
        cv=3, # Using CV is not ideal here as our fitness is on a fixed val set.
              # But the API requires it. It will split train_dataset.att.
        scoring=fitness_calculator.score,
        population_size=20,
        generations=10,
        n_jobs=-1,
        verbose=True,
        keep_top_k=1,
        elitism=True,
    )

    print("Starting Genetic Algorithm for feature selection...")
    # We pass train_dataset.att as X. The GA will select columns from it.
    # y is required. We pass indices so we can subset train_features inside the scorer.
    ga_selector.fit(train_dataset.att, np.arange(train_dataset.att.shape[0]))

    print("\n--- Results ---")
    print(f"Best accuracy on validation set: {ga_selector.best_score_:.2f}%")
    print(f"Number of selected features: {np.sum(ga_selector.best_features_)}")
    print(f"Selected feature indices: {np.where(ga_selector.best_features_)[0]}")
