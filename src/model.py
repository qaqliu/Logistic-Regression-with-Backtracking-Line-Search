import numpy as np

class LogisticRegression:
    def __init__(self, A, b, lmbd):
        """
        Logistic regression model with L2 regularization.
        
        Parameters
        ----------
        A : ndarray (n, d)
            Data matrix.
        b : ndarray (n,)
            Labels in {+1, -1}.
        lmbd : float
            Regularization parameter.
        """
        self.A = A # A = (a_1, a_2, ..., a_n)^T
        self.b = b # b = (b_1, b_2, ..., b_n)^T
        self.lmbd = lmbd
        
    def forward(self, x):
        Ax = self.A @ x
        z = self.b * Ax

        loss_data = np.log1p(np.exp(-z)).mean()
        loss_reg = self.lmbd * np.dot(x, x)

        return loss_data + loss_reg
        
    def backward(self,x):
        Ax = self.A @ x
        z = self.b * Ax
        sigma = self.b / (1 + np.exp(z))
    
        grad_data = -(self.A.T @ sigma) / self.A.shape[0]
        grad_reg  = 2 * self.lmbd * x
    
        return grad_data + grad_reg
    
if __name__ == "__main__":
    # Example usage
    A = np.array([[1, 2], [3, 4], [5, 6]])
    b = np.array([1, -1, 1])
    lmbd = 0.1
    model = LogisticRegression(A, b, lmbd)
    
    x = np.array([0.5, -0.5])
    loss = model.forward(x)
    print("Loss:", loss)
    grad = model.backward(x)
    print(f"Gradient:{grad}")
    grad_x_aprox = (model.forward(x + 1e-8 * np.eye(2)[0]) - model.forward(x)) / 1e-8
    print(f"Gradient Approximation (first component):{grad_x_aprox}")
    
    grad_y_aprox = (model.forward(x + 1e-8 * np.eye(2)[1]) - model.forward(x)) / 1e-8
    print(f"Gradient Approximation (second component):{grad_y_aprox}")