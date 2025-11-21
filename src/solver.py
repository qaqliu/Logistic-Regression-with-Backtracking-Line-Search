from model import LogisticRegression
from linesearch import stepforward
import numpy as np

def solver(
    model: LogisticRegression,
    alpha_0,
    gamma,
    c,
    iter: int,
    initial_x: np.ndarray,
    log_freq: int,
    ):
    """
    Solve the logistic regression problem using gradient descent with backtracking line search.

    Parameters
    ----------
    model : LogisticRegression
        Logistic regression model instance.
    alpha_0 : float
        Initial step size for line search.
    gamma : float
        Shrink factor for line search.
    c : float
        Armijo condition constant.
    iter : int
        Number of iterations.
    initial_x : np.ndarray
        Initial solution vector.
    log_freq : int
        Frequency of logging loss and trajectory.

    Returns
    -------
    x : np.ndarray
        Solution vector.
    loss_log : list
        Log of loss values.
    traj_log : list
        Log of solution vectors.
    """
    x = initial_x.copy()
    loss_log = []
    traj_log = []
    for i in range(iter):
        grad = model.backward(x)
        d_k = -grad
        
        alpha, _ = stepforward(
            model,
            x,
            alpha_0,
            gamma,
            c,
            d_k,
        )
        
        x = x + alpha * d_k
        loss = model.forward(x)
        if (i+1) % log_freq == 0:
            print(f"Iteration {i+1}: Loss = {loss}")
        loss_log.append(loss)
        traj_log.append(x.copy())
    
    return x, loss_log, traj_log