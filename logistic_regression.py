import numpy as np

def sigmoid(z):
    """Squash any number into the range (0, 1), so it can act as a probability."""
    z = np.clip(z, -500, 500)           # stop np.exp from overflowing on huge values
    return 1.0 / (1.0 + np.exp(-z))     # the sigmoid formula


def log_loss(X, y, w, b):
    """Log loss (binary cross-entropy): the cost function for logistic regression."""
    p = sigmoid(X @ w + b)              # predicted probability of class 1, shape (m,)
    eps = 1e-12                         # tiny number so we never take log(0)
    # y * log(p)         counts when the true label is 1
    # (1-y) * log(1-p)   counts when the true label is 0
    return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))


def gradients_logistic(X, y, w, b):
    """Gradient of log loss. Same shape as linear regression's gradient."""
    m = len(y)                          # number of examples
    errors = sigmoid(X @ w + b) - y     # predicted probability minus true label
    dw = (X.T @ errors) / m             # shape (n,)
    db = np.sum(errors) / m             # single number
    return dw, db
