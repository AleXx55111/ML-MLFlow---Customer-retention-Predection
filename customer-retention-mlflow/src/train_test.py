"""Train-test split utility."""

from sklearn.model_selection import train_test_split


def split_data(X, y, test_size: float = 0.25, random_state: int = 42):
    """Split data into train and test sets."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
