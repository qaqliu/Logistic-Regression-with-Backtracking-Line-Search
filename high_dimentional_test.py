import numpy as np
import yaml
from src.solver import solver
from src.model import LogisticRegression
from src.visualize import plot_loss_contour_with_traj, plot_loss_curve, plot_delta_x_curve
import os
from src.baseline_solver import solve_with_scipy
with open("configs/High_dimentional_test.yaml") as f:
    config = yaml.safe_load(f)

def generate_high_dim_data(n, d, seed):
    np.random.seed(seed)
    mean_pos = np.ones(d) * 2
    mean_neg = np.ones(d) * -2
    cov = np.eye(d)
    
    X_pos = np.random.multivariate_normal(mean_pos, cov, size=n//2)
    X_neg = np.random.multivariate_normal(mean_neg, cov, size=n//2)
    A = np.vstack((X_pos, X_neg))
    b = np.hstack((np.ones(n//2), -np.ones(n//2)))
    return A, b

for i in range(4):
    experiment_config = config["experiment_" + str(i+1)]
    print("Running experiment: d=", experiment_config["d"])
    n = experiment_config["n"]
    d = experiment_config["d"]
    lmbd = experiment_config["lmbd"]
    random_seed = experiment_config["random_seed"]

    alpha_0 = experiment_config["alpha_0"]
    gamma = experiment_config["gamma"]
    c = experiment_config["c"]
    iter = experiment_config["iter"]
    log_freq = experiment_config["log_freq"]
    initial_x = np.zeros(d)

    save_dir = experiment_config["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    A, b = generate_high_dim_data(n, d, random_seed)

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

    plot_delta_x_curve(traj_log, x_star, save_dir=save_dir)
    plot_loss_curve(loss_log, f_star, d, save_dir=save_dir)