import numpy as np

# Data: X shape (m, n), y shape (m,)
def predict(X, w, b): # def defines a function
    return X @ w + b # input, matrix multiplication, weight, bias

def cost(X, y, w, b): # Mean squared error cost 
    m = len(y) # number of examples
    return np.sum((predict(X, w, b) - y) ** 2) / (2 * m) # square each error, add up, average

def gradients(X, y, w, b): #Compute the gradient of the cost with respect to w and b.
    m = len(y)
    err = predict(X, w, b) - y  # prediction minus truth, shape (m,)
    dw = (X.T @ err) / m  # shape (n,): for each feature, how the
                          # errors line up with that feature's values
    db = np.sum(err) / m  # single number: the average error
    return dw, db 

def gradient_descent(X, y, lr=0.01, iters=1000):
    w = np.zeros(X.shape[1]) ## number of features start with all weights at 0
    b = 0.0  # start with bias at 0
    history = []  # will store the cost at every step
    for _ in range(iters):               # repeat the update many times
        dw, db = gradients(X, y, w, b)  # 1. find which direction increases cost
        w -= lr * dw  # 2. step the OPPOSITE way to reduce cost
        b -= lr * db  # (lr controls how big the step is)
        history.append(cost(X, y, w, b)) # 3. record the cost to watch it fal
        
    return w, b, history
