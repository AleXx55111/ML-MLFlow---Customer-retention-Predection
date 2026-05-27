"""Model training utilities."""

from sklearn.ensemble import RandomForestClassifier


def train_random_forest(X_train, y_train, n_estimators: int = 100, max_depth: int | None = 5):
    """Train a Random Forest classifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model
