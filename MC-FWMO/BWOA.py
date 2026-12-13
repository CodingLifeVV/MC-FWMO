import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def evaluate_fitness(whales, X, y, classifier=None, cv=3):
    """
    Evaluate feature-selection solutions using cross-validation.

    Parameters:
    whales: Feature-selection solution matrix (n_whales, n_features).
    X: Input features.
    y: Sample labels.
    classifier: Classifier used for evaluation; LinearDiscriminantAnalysis is used by default.
    cv: Number of cross-validation folds.

    Returns:
    fitness_scores: Fitness score for each whale.
    """

    if classifier is None:
        #classifier = RandomForestClassifier(n_jobs=-1)  # Use a random forest classifier by default.
        #classifier = KNeighborsClassifier()
        # Use LDA as the classifier.
        classifier = LinearDiscriminantAnalysis()

    n_whales = whales.shape[0]

    # Create a Boolean mask indicating the features selected by each whale.
    selected_features_mask = whales.astype(bool)

    # Calculate the fitness of each whale.
    fitness_scores = np.zeros(n_whales)

    # Determine whether each whale selected at least one feature.
    has_features = selected_features_mask.any(axis=1)

    # Evaluate only whales that selected at least one feature.
    if np.any(has_features):
        selected_features_list = [X[:, mask] for mask in selected_features_mask[has_features]]
        scores = [cross_val_score(classifier, selected_features, y, cv=cv, scoring='f1_macro') for selected_features in
                  selected_features_list]
        fitness_scores[has_features] = np.array([score.mean() for score in scores])

    fitness_scores[~has_features] = -np.inf  # Assign negative infinity to whales with no selected features.

    return fitness_scores


class BinaryWhaleOptimization:
    def __init__(self, num_whales, num_features, max_iter, X, y):
        self.num_whales = num_whales  # Number of whales.
        self.num_features = num_features  # Number of features.
        self.max_iter = max_iter  # Maximum number of iterations.
        self.X = X  # Input features.
        self.y = y  # Input labels.


    def optimize(self):
        # Initialize the whale population using binary feature-selection encodings.
        whales = np.random.randint(2, size=(self.num_whales, self.num_features))
        best_whale = None
        best_fitness = -np.inf
        no_improvement_count = 0  # Count consecutive iterations without improvement.
        max_no_improvement = 50  # Stop after this many consecutive iterations without improvement.

        for iteration in range(self.max_iter):
            # Calculate the fitness of each whale.
            fitness = evaluate_fitness(whales, self.X, self.y)

            # Update the best whale.
            current_best_fitness = np.max(fitness)
            if current_best_fitness > best_fitness:
                best_fitness = current_best_fitness
                best_whale = whales[np.argmax(fitness)]
                no_improvement_count = 0  # Reset the no-improvement counter.
            else:
                no_improvement_count += 1  # Record an iteration without improvement.

            # Stop early when there is no improvement for consecutive iterations.
            if no_improvement_count >= max_no_improvement:
                print(
                    f"Early stopping at iteration {iteration} due to no improvement for {max_no_improvement} consecutive iterations.")
                break

            # Linearly decrease the value of a.
            a = 2 - 2 * iteration / self.max_iter

            # Update whale positions.
            #whales = self.update_whales(whales, best_whale, a)
            whales = self.update_whales(whales, best_whale, a, iteration)

        return best_whale

    def update_whales(self, whales, best_whale, a, iteration):
        num_whales, num_features = whales.shape

        # Random values r1 and r2.
        r1 = np.random.rand(num_whales)
        r2 = np.random.rand(num_whales)

        # Calculate the new control factor theta.
        theta_max = 2.0  # Maximum value of theta; adjust if needed.
        theta_min = 0.0  # Minimum value of theta; adjust if needed.
        l = iteration
        l_max = self.max_iter
        theta = theta_max - (theta_max - theta_min) * np.log(1 + (np.e - 1) * l / l_max)

        # Calculate A and C.
        A = 2 * theta * r1 - theta  # Use theta in place of the previous nu term.
        #A = 2 * a * r1 - a
        C = 2 * r2

        # Calculate D, the distance between each whale and the prey (best solution).
        D = np.abs(C[:, np.newaxis] * best_whale - whales)  # Broadcasting operation.

        # Randomly select the update strategy.
        update_mask = np.random.rand(num_whales) < 0.5

        # Shrinking-encircling mechanism.
        new_positions = np.where(update_mask[:, np.newaxis],
                                 best_whale - A[:, np.newaxis] * D,
                                 whales)  # Select the corresponding update method.

        # Binarize the updated feature selections using the sigmoid function.
        whales = (np.random.rand(num_whales, num_features) <
                  1 / (1 + np.exp(-new_positions))).astype(int)

        return whales


