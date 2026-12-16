import numpy as np
from sklearn.linear_model import LinearRegression


def fit_ar(X_train, y_next_train):
    """fit a pooled AR(12) and return the model and its training residuals."""
    model = LinearRegression()
    model.fit(X_train, y_next_train)

    train_predictions = model.predict(X_train)
    train_residuals = y_next_train - train_predictions

    return model, train_residuals


def generate_ar_paths(model, histories, residuals, n_paths, seed=42):
    rng = np.random.default_rng(seed)

    #give each simulated path its own copy of the starting history.
    rolling = np.repeat(histories, n_paths, axis=0)
    paths = np.empty((len(rolling), 12))

    for step in range(12):
        prediction = model.predict(rolling)
        sampled_error = rng.choice(residuals, size=len(rolling), replace=True)
        next_reading = np.clip(prediction + sampled_error, 40.0, 400.0)
        paths[:, step] = next_reading

        #drop the oldest reading and append each path's new simulated reading.
        rolling = np.column_stack((rolling[:, 1:], next_reading))

    return paths.reshape(len(histories), n_paths, 12)
