# Logistic Regression with Backtracking Line Search

An implementation of logistic regression optimization using gradient descent with backtracking line search algorithm.

## Overview

This project implements an L2-regularized logistic regression model optimized using gradient descent combined with backtracking line search. The project includes:

- Custom gradient descent solver with backtracking line search
- Vectorized NumPy operations for efficient gradient and loss computation
- SciPy-based baseline solver for result verification
- Test cases for both 2D and high-dimensional data

## Optimization Problem

The goal is to solve the following optimization problem:

$$\min_{x \in \mathbb{R}^d} f(x) = \frac{1}{n} \sum_{i=1}^{n} \log(1 + e^{-b_i a_i^T x}) + \lambda \|x\|^2$$

where:
- $A = (a_1, a_2, \ldots, a_n)^T \in \mathbb{R}^{n \times d}$ is the feature matrix
- $b = (b_1, b_2, \ldots, b_n)^T \in \{-1, 1\}^n$ is the label vector
- $\lambda > 0$ is the regularization parameter

## Project Structure

```
├── configs/                           # Configuration files
│   ├── 2D_test.yaml                  # 2D test configuration
│   └── High_dimentional_test.yaml    # High-dimensional test configuration
├── src/                              # Source code
│   ├── model.py                      # LogisticRegression model (forward/backward pass)
│   ├── solver.py                     # Gradient descent solver (main algorithm)
│   ├── linesearch.py                 # Backtracking line search algorithm
│   ├── baseline_solver.py            # SciPy baseline solver
│   └── visualize.py                  # Visualization utilities
├── results/                          # Output directory (auto-generated)
├── 2D_test.py                        # 2D data test script
├── high_dimentional_test.py          # High-dimensional data test script
├── requirements.txt                  # pip dependencies
└── .gitignore                        # Git ignore file
```

## Environment Setup


```bash
pip install -r requirements.txt
```

### Dependencies

- Python >= 3.8
- NumPy >= 1.20.0
- SciPy >= 1.7.0
- Matplotlib >= 3.4.0
- PyYAML >= 5.4.0

## Usage

### 1. 2D Data Test

Run the 2D logistic regression test to visualize optimization trajectory and loss curves:

```bash
python 2D_test.py
```

**Configuration Parameters** (`configs/2D_test.yaml`):
- `n`: Number of samples (200)
- `d`: Feature dimension (2)
- `lmbd`: L2 regularization coefficient (0.01)
- `alpha_0`: Initial step size (1.0)
- `gamma`: Step size reduction factor (0.5)
- `c`: Armijo condition constant (0.0001)
- `iter`: Number of iterations (200)

The result is shown below:

<div align="center">
  <img src="pictures/2D_training_traj.png" alt="2D Training Trajectory" width="45%"/>
  <img src="pictures/delta_x(d=2).png" alt="Loss Curve" width="45%"/>
</div>
<div align="center">
  <img src="pictures/loss_curve(d=2).png" alt="Distance to Optimal Solution" width="80%"/>
</div>


**Figure 1**: Optimization results for 2D logistic regression. (Top Left) Loss function contour with optimization trajectory converging to the optimal solution. (Top Right) Distance between current solution and ground truth solution. (Bottom) Loss value decreasing over iterations. 

### 2. High-Dimensional Data Test

Run multiple high-dimensional experiments to test algorithm performance across different dimensions:

```bash
python high_dimentional_test.py
```

**Experiment Configurations** (`configs/High_dimentional_test.yaml`):
- Experiment 1: n=4000, d=40
- Experiment 2: n=8000, d=80
- Experiment 3: n=16000, d=160
- Experiment 4: n=32000, d=320



## Algorithm Description

### Gradient Descent + Backtracking Line Search

Algorithm workflow:

1. **Initialize**: Given initial point $x_0$
2. **Iterate** (k = 0, 1, 2, ...):
   - Compute gradient: $g_k = \nabla f(x_k)$
   - Determine descent direction: $d_k = -g_k$
   - **Backtracking line search**: Find step size $\alpha_k$ satisfying Armijo condition
     $$f(x_k + \alpha_k d_k) \leq f(x_k) + c \cdot \alpha_k \cdot g_k^T d_k$$
   - Update: $x_{k+1} = x_k + \alpha_k d_k$

### Backtracking Line Search

Starting from initial step size $\alpha_0$, if Armijo condition is not satisfied, reduce step size by $\alpha \leftarrow \gamma \alpha$ until the condition is met.

## Example Output

After running the 2D test, console output example:

```
Iteration 40: Loss = 0.06132793048092079
Iteration 80: Loss = 0.0613178005142085
...

My Solver Final x: [1.10071655 1.25635554]
Ground Truth x: [1.10068322 1.25639033]
Δx = 4.8174465807148146e-05
Δf = 3.788575703156383e-11
```

## Module Documentation

### Core Modules

- **`model.py`**: Defines `LogisticRegression` class
  - `forward(x)`: Computes loss function value
  - `backward(x)`: Computes gradient

- **`solver.py`**: Gradient descent main algorithm
  - Iterative optimization with backtracking line search
  - Records loss and optimization trajectory

- **`linesearch.py`**: Backtracking line search implementation
  - Step size selection based on Armijo condition

- **`baseline_solver.py`**: SciPy baseline solver
  - Uses BFGS method for solving
  - Serves as high-precision reference solution

- **`visualize.py`**: Visualization utilities
  - Loss contour plot with optimization trajectory
  - Loss curves
  - Convergence analysis

