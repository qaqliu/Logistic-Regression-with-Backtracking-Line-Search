import numpy as np
import yaml
from src.solver import solver
from src.model import LogisticRegression
from src.visualize import plot_loss_contour_with_traj, plot_loss_curve, plot_delta_x_curve
import os
from src.baseline_solver import solve_with_scipy

with open("configs/2D_test.yaml") as f:
    config = yaml.safe_load(f)
    
n = config["n"]
d = config["d"]
lmbd = config["lmbd"]
random_seed = config["random_seed"]

alpha_0 = config["alpha_0"]
gamma = config["gamma"]
c = config["c"]
iter = config["iter"]
log_freq = config["log_freq"]
initial_x = np.array(config["initial_x"])

save_dir = config["save_dir"]
os.makedirs(save_dir, exist_ok=True)

# Generate synthetic 2D data
np.random.seed(random_seed)
mean_pos = np.array([2, 2])
mean_neg = np.array([-2, -2])
cov = np.array([[1, 0.3],
                [0.3, 1]])

X_pos = np.random.multivariate_normal(mean_pos, cov, size=n//2)
X_neg = np.random.multivariate_normal(mean_neg, cov, size=n//2)

A = np.vstack([X_pos, X_neg])
print(A.shape)
b = np.hstack([np.ones(n//2), -1*np.ones(n//2)])


# Solve and visualize
model = LogisticRegression(A, b, lmbd)
x_optim, loss_log, traj_log = solver(
    model,
    alpha_0,
    gamma,
    c,
    iter,
    initial_x,
    log_freq,
    )

x_star, f_star = solve_with_scipy(
    model,
    initial_x,
    method="BFGS",
    gtol=1e-8,
    maxiter=1000,
    )

plot_loss_contour_with_traj(model, traj=traj_log, ground_truth=x_star, save_dir=save_dir)
plot_delta_x_curve(traj_log, ground_truth=x_star, save_dir=save_dir)
plot_loss_curve(loss_log, ground_truth=f_star, d=d, save_dir=save_dir)

print("\nMy Solver Final x:", x_optim)
print("Ground Truth x:", x_star)
print("Δx =", np.linalg.norm(x_optim - x_star))
print("Δf =", abs(loss_log[-1] - f_star))