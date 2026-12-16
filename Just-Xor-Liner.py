import numpy as np
import matplotlib.pyplot as plt

# Sigmoid Function


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Initialization of the neural network parameters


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

    return A2


# Model to learn the XOR truth table
X = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])  # XOR input
Y = np.array([[0, 1, 1, 0]])  # XOR output

neuronsInHiddenLayers = 2  # number of hidden layer neurons
inputFeatures = X.shape[0]  # number of input features
outputFeatures = Y.shape[0]  # number of output features
parameters = initializeParameters(
    inputFeatures, neuronsInHiddenLayers, outputFeatures)

# Testing
X_test = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])  # XOR input for testing
predictions = forwardPropagation(X_test, parameters)
rounded_predictions = np.round(predictions)

# Print XOR results
xor_results = X_test[0] ^ X_test[1]
print("XOR Results:")
for i in range(len(xor_results)):
    print(f"{X_test[0][i]} XOR {X_test[1][i]} = {xor_results[i]}")


# Plotting the output diagram and Peterson line
plt.scatter(X_test[0], X_test[1], c=rounded_predictions[0])
plt.plot([0, 1], [1, 0], 'r--', label='Peterson Line')
plt.xlabel('Input 1')
plt.ylabel('Input 2')
plt.title('XOR Output Diagram')
plt.legend()
plt.show()
