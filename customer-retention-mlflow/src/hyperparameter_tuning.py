"""Hyperparameter tuning utilities."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV


def tune_random_forest(X_train, y_train, n_iter: int = 10, cv: int = 3):
    """Tune Random Forest parameters using RandomizedSearchCV.

    The search space is intentionally small so this demo project runs quickly.
    """
    param_grid = {
        "n_estimators": [50, 100, 150, 200],
        "max_depth": [3, 5, 8, None],
        "min_samples_split": [2, 4, 6],
        "min_samples_leaf": [1, 2, 3],
        "bootstrap": [True, False],
    }

    base_model = RandomForestClassifier(random_state=42)
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        n_iter=n_iter,
        scoring="f1",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )

    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_
