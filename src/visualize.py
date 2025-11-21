import numpy as np
import matplotlib.pyplot as plt
from model import LogisticRegression

def plot_loss_contour_with_traj(model: LogisticRegression, x_range=(1, 1.3), y_range=(1, 1.5), steps=200, traj=None, ground_truth=None, save_dir=None):
    # Mesh grid
    x_vals = np.linspace(x_range[0], x_range[1], steps)
    y_vals = np.linspace(y_range[0], y_range[1], steps)

    X, Y = np.meshgrid(x_vals, y_vals)
    Z = np.zeros_like(X)

    # Compute loss at each grid point
    for i in range(steps):
        for j in range(steps):
            x_vec = np.array([X[i, j], Y[i, j]])
            Z[i, j] = model.forward(x_vec)

    # Plot contour
    plt.figure(figsize=(6, 6))
    cs = plt.contour(X, Y, Z, levels=20, colors='black', linewidths=0.7)
    plt.clabel(cs, inline=True, fontsize=8)
    plt.xlabel("x1")
    plt.ylabel("x2")
    if traj is not None:
        traj = np.array(traj)
        plt.plot(traj[:, 0], traj[:, 1], marker='o', color='black', markersize=4, label='Trajectory')
 
    if ground_truth is not None:
        plt.plot(ground_truth[0], ground_truth[1], 'r*', markersize=12, label='Ground Truth')
    if save_dir is not None:
        plt.title("Trajectory")
        plt.legend()
        plt.savefig(f"{save_dir}/2D_training_traj.png")
    plt.close()

def plot_delta_x_curve(traj, ground_truth, save_dir=None):
    traj = np.array(traj)
    delta_x = np.linalg.norm(traj - ground_truth, axis=1)

    plt.figure(figsize=(6, 6))
    plt.plot(delta_x, marker='o', color='blue', markersize=4)
    plt.xlabel("Iteration")
    plt.ylabel("||x_k - x*||_2")
    plt.title(f"Delta x(d={ground_truth.shape[0]})")
    plt.yscale('log')
    plt.grid(True)
    if save_dir is not None:
        plt.savefig(f"{save_dir}/delta_x(d={ground_truth.shape[0]}).png")
    plt.close()

def plot_loss_curve(loss_log, ground_truth, d, save_dir=None):
    plt.figure(figsize=(10, 6))
    plt.plot(loss_log, marker='o', color='blue', markersize=4, label='Training Loss')
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve (d={d})")
    plt.yscale('log')
    if ground_truth is not None:
        plt.axhline(y=ground_truth, color='r', linestyle='--', label='Ground Truth')
        plt.legend()
    plt.grid(True)
    if save_dir is not None:
        plt.savefig(f"{save_dir}/loss_curve(d={d}).png")
    plt.close()