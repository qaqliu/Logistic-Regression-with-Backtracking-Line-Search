from model import LogisticRegression
import numpy as np
from scipy.optimize import minimize

def solve_with_scipy(
    model: LogisticRegression,
    x0: np.ndarray,
    method: str = "BFGS",
    gtol: float = 1e-8,
    maxiter: int = 1000,
):
    """
    Solve the logistic regression optimization problem using SciPy's optimizer.

    This function treats SciPy's result as a high-quality baseline to
    verify the correctness of our own solver (gradient descent + line search).

    Parameters
    ----------
    model : LogisticRegression
        Model that provides `forward(x)` (loss) and `backward(x)` (gradient).

    x0 : np.ndarray
        Initial point, shape (n,).

    method : str, optional
        Optimization method used by scipy.optimize.minimize.
        Common choices: "BFGS", "L-BFGS-B", "CG". Default is "BFGS".

    gtol : float, optional
        Gradient norm tolerance for convergence. Default is 1e-8.

    maxiter : int, optional
        Maximum number of iterations. Default is 1000.

    Returns
    -------
    x_star : np.ndarray
        Approximate minimizer found by SciPy, shape (n,).

    f_star : float
        Loss value at x_star.
    """

    def fun(x: np.ndarray) -> float:
        return model.forward(x)

    def jac(x: np.ndarray) -> np.ndarray:
        return model.backward(x)

    res = minimize(
        fun=fun,
        x0=x0,
        jac=jac,
        method=method,
        options={"gtol": gtol, "maxiter": maxiter},
    )

    if not res.success:
        print("[baseline_solver] SciPy optimizer did not fully converge:")
        print("  message:", res.message)

    x_star = res.x
    f_star = float(res.fun)

    return x_star, f_star