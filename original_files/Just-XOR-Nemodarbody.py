# Import Python Libraries
import numpy as np
import matplotlib.pyplot as plt

# Sigmoid Function


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Initialize the neural network parameters


def initializeParameters(inputFeatures, neuronsInHiddenLayers, outputFeatures):
    W1 = np.random.randn(neuronsInHiddenLayers, inputFeatures)
    W2 = np.random.randn(outputFeatures, neuronsInHiddenLayers)
    b1 = np.zeros((neuronsInHiddenLayers, 1))
    b2 = np.zeros((outputFeatures, 1))
    parameters = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
    return parameters

# Forward Propagation


def forwardPropagation(X, parameters):
    W1 = parameters["W1"]
    W2 = parameters["W2"]
    b1 = parameters["b1"]
    b2 = parameters["b2"]
    Z1 = np.dot(W1, X) + b1
    A1 = sigmoid(Z1)
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)
    return A2, A1


# Model to learn the XOR truth table
X = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])  # XOR input
Y = np.array([[0, 1, 1, 0]])  # XOR output

# Define model parameters
neuronsInHiddenLayers = 2  # number of hidden layer neurons (2)
inputFeatures = X.shape[0]  # number of input features (2)
outputFeatures = Y.shape[0]  # number of output features (1)
parameters = initializeParameters(
    inputFeatures, neuronsInHiddenLayers, outputFeatures)
epoch = 100000
learningRate = 0.01
losses = np.zeros((epoch, 1))

for i in range(epoch):
    A2, A1 = forwardPropagation(X, parameters)
    losses[i, 0] = -np.sum(np.multiply(np.log(A2), Y) +
                           np.multiply(np.log(1 - A2), (1 - Y))) / X.shape[1]
    dZ2 = A2 - Y
    dW2 = np.dot(dZ2, A1.T) / X.shape[1]
    db2 = np.sum(dZ2, axis=1, keepdims=True) / X.shape[1]
    dA1 = np.dot(parameters["W2"].T, dZ2)
    dZ1 = np.multiply(dA1, A1 * (1 - A1))
    dW1 = np.dot(dZ1, X.T) / X.shape[1]
    db1 = np.sum(dZ1, axis=1, keepdims=True) / X.shape[1]
    parameters["W2"] = parameters["W2"] - learningRate * dW2
    parameters["b2"] = parameters["b2"] - learningRate * db2
    parameters["W1"] = parameters["W1"] - learningRate * dW1
    parameters["b1"] = parameters["b1"] - learningRate * db1

# Testing
X_test = np.array([[1, 1, 0, 0], [1, 1, 0, 1]])  # XOR test input main
Y_test = np.array([[1, 0, 0, 1]])  # XOR test output
A2_test, _ = forwardPropagation(X_test, parameters)

# Plotting the decision boundary
plt.scatter(X_test[0, :], X_test[1, :],
            c=Y_test.reshape(-1), cmap=plt.cm.Spectral)
plt.colorbar()

# Generate a grid of points within the input space
x_min, x_max = X_test[0, :].min() - 0.5, X_test[0, :].max() + 0.5
y_min, y_max = X_test[1, :].min() - 0.5, X_test[1, :].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))
Z, _ = forwardPropagation(np.c_[xx.ravel(), yy.ravel()].T, parameters)
Z = Z > 0.5
Z = Z.reshape(xx.shape)

# Plot the decision boundary
plt.contourf(xx, yy, Z, alpha=0.3)

plt.title("XOR Output Diagram")
plt.xlabel("Input 1")
plt.ylabel("Input 2")
plt.show()

print("Predictions:")
print(A2_test > 0.5)
