from model import LogisticRegression
import numpy as np

def backtracking_linesearch(
    model: LogisticRegression, 
    current_x: np.ndarray, 
    alpha_0: float, 
    gamma: float, 
    c: float,
    d_k: np.ndarray,
    ):
    """
    Perform backtracking line search to find a suitable step size alpha.

    This function implements the Armijo (sufficient decrease) condition:

        f(x + alpha * d) <= f(x) + c * alpha * ∇f(x)^T d

    Parameters
    ----------
    model : object
        Object that provides `forward(x)` for loss evaluation 
        and `grad(x)` for gradient computation.

    current_x : np.ndarray
        Current iterate x_k, shape (n,).

    alpha_0 : float
        Initial step size (typically 1.0).

    gamma : float
        Shrink factor for reducing step size. Must satisfy 0 < gamma < 1.
        Each backtracking step uses alpha ← gamma * alpha.

    c : float
        Armijo condition constant (typically small, e.g., 1e-4). Must satisfy 0 < c < 1.
        
    d_k : np.ndarray
        Descent direction at current_x, shape (n,).

    Returns
    -------
    rate : float
        Step size satisfying the Armijo condition.
    t : int
        Number of backtracking iterations performed.
    """
    flag = True # To indicate if we need to keep searching
    t = 0
    f_current = model.forward(current_x)
    grad_current = model.backward(current_x)
    grad_dot_dk = np.dot(grad_current, d_k)
    while flag:
        x = current_x + (gamma ** t) * alpha_0 * d_k
        lhs = model.forward(x)
        rhs = f_current + c * (gamma ** t) * alpha_0 * grad_dot_dk
        if lhs <= rhs:
            flag = False
        else:
            t += 1
            
        if t > 1000:
            raise ValueError("Line search failed to find a suitable step size after 1000 iterations.")
    rate = (gamma ** t) * alpha_0
    return rate, t

def stepforward(
    model: LogisticRegression,
    current_x: np.ndarray,
    alpha_0: float,
    gamma: float,
    c: float,
    d_k: np.ndarray,
    ):
    """
    Update the current point.
    
    Returns
    -------
    new_x : np.ndarray
        Updated point after taking a step in direction d_k with step size found by backtracking line search.
    t : int
        Number of backtracking iterations performed.
    """
    rate, t = backtracking_linesearch(model, current_x, alpha_0, gamma, c, d_k)
    new_x = current_x + rate * d_k
    return new_x, t


if __name__ == "__main__":
    # Example usage
    A = np.array([[1, 2], [3, 4], [5, 6]])
    b = np.array([1, -1, 1])
    lmbd = 0.1
    model = LogisticRegression(A, b, lmbd)
    
    x_k = np.array([0.5, -0.5])
    d_k = -model.backward(x_k)  # Descent direction (negative gradient)
    
    alpha_0 = 1.0
    gamma = 0.5
    c = 1e-4
    
    new_x, t = stepforward(model, x_k, alpha_0, gamma, c, d_k)
    print("New x:", new_x)
    print("Number of backtracking iterations:", t)