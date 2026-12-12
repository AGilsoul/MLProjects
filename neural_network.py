import numpy as np

def layer_out(W: np.ndarray, b: np.ndarray, X: np.ndarray):
    """Computes output for a layer, with n neurons and m inputs

    Args:
        W (np.ndarray): m x n weight matrix.
        b (np.ndarray): 1 x n bias vector.
        X (np.ndarray): batch_size x m input matrix.

    Returns:
        np.ndarray: batch_size x n output matrix (each row is output for one input vector).
    """
    Z = X @ W + b
    return Z

def layer_grad(W: np.ndarray, b: np.ndarray, x: np.ndarray, grad: np.ndarray):
    """Returns the gradients for the weights and biases for a layer, and the gradients for the inputs

    Args:
        W (np.ndarray): n x m weight matrix.
        b (np.ndarray): n x 1 bias vector.
        x (np.ndarray): m x 1 input vector.
        grad (np.ndarray): n x 1 gradient from next layer.
    Returns:
        tuple: numpy arrays for the gradients of weights, biases, and inputs.
    """
    dW = x.T @ grad
    db = grad.sum(axis=0, keepdims=True)
    dx = grad @ W.T

    return dW, db, dx

def ReLu(Z: np.ndarray):
    """ Applies Leaky ReLu activation to layer outputs.

    Args:
        Z (np.ndarray): batch_size x n layer output matrix.

    Returns:
        np.ndarray: batch_size x n activated layer output matrix.
    """
    A = np.where(Z > 0, Z, 0.01 * Z)
    return A

def ReLu_grad(Z: np.ndarray, grad: float | np.ndarray):
    """Computes the gradient of the ReLu function.

    Args:
        Z (np.ndarray): Unactivated layer outputs.
        grad (float | np.ndarray): Gradients from next layer.

    Returns:
        np.ndarray: ReLu gradients for the current layer.
    """
    dZ = grad * np.where(Z > 0, 1, 0.01)
    return dZ

def mse_loss(A: np.ndarray, Y: np.ndarray):
    """Returns the mean squared error of an output.

    Args:
        A (np.ndarray): Model output labels.
        Y (np.ndarray): Actual labels.

    Returns:
        float: mean squared error.
    """
    return np.mean((A - Y)**2)

def mse_grad(A: np.ndarray, Y:np.ndarray):
    """Returns the gradient of the mean squared error w.r.t A - Y

    Args:
        A (np.ndarray): Model output.
        Y (np.ndarray): Target labels.

    Returns:
        float: Gradient of MSE.
    """
    return 2 * (A - Y) / A.size

LR = 0.01
TRAIN_ITERS = 10000
BATCH_SIZE = 1
INPUT_SIZE = 1
LAYER_SIZES = [INPUT_SIZE, 32, 32, 1]
LAYER_ACT = [ReLu, ReLu, lambda Z: Z]
LAYER_ACT_GRAD = [ReLu_grad, ReLu_grad, lambda Z, g: g]

def init_model():
    weights = []
    biases = []
    for lay_idx in range(len(LAYER_SIZES)-1):
        weights.append(np.random.random((LAYER_SIZES[lay_idx], LAYER_SIZES[lay_idx+1])) - 0.5)
        biases.append(np.zeros((1, LAYER_SIZES[lay_idx+1])))

    return weights, biases

def train(weights: list, biases: list, inputs: np.ndarray, labels: np.ndarray):
    """Trains a model based on the initial weights and biases, and returns the new weights and biases.

    Args:
        weights (list): (prev_layer_size) x (cur_layer_size) size weight numpy matrix for each layer.
        biases (list): 1 x (cur_layer_size) bias numpy vector for each layer.
        inputs (np.array): (batch_size) x (input_size) numpy matrix of inputs.
        labels (np.array): (batch_size) x 1 numpy matrix of labels for each input.
    
    Returns:
        tuple: New trained weights and biases for the model.
    """
    for iter in range(TRAIN_ITERS):
        cur_inputs = inputs
        layer_in = []
        layer_Z = []  # Unactivated layer outputs
        layer_A = []  # Activated layer outputs
        # Forward pass
        for lay_idx in range(len(weights)):
            layer_in.append(cur_inputs)
            layer_Z.append(layer_out(weights[lay_idx], biases[lay_idx], cur_inputs))
            layer_A.append(LAYER_ACT[lay_idx](layer_Z[-1]))
            cur_inputs = layer_A[-1]

        # Backward pass
        # Get starting gradient
        grad = mse_grad(layer_A[-1], labels)
        for lay_idx in reversed(range(len(weights))):
            # Get the gradient from the activation function
            act_grad = LAYER_ACT_GRAD[lay_idx](layer_Z[lay_idx], grad)
            # Now get the gradients from the unactivated layer output
            dW, db, dX = layer_grad(weights[lay_idx], biases[lay_idx], layer_in[lay_idx], act_grad)
            # Apply the gradients update the gradient
            weights[lay_idx] -= LR * dW 
            biases[lay_idx] -= LR * db
            grad = dX
        if iter % 4 == 0:
            print(f'Iter {iter} MSE: {mse_loss(layer_A[-1], labels)}')
    return weights, biases


inputs = np.array(
    [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1]
    ]
)

X = np.linspace(-np.pi, np.pi, 200).reshape(-1, 1)
Y = np.sin(X)


W, b = init_model()
train(W, b, X, Y)

