
import numpy as np

# Inputs
inputs = np.array([5, 8])

# Weights
weights = np.array([0.7, 0.2])

# Bias
bias = -2

# Calculate weighted sum
z = np.dot(inputs, weights) + bias

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Calculate neuron output
output = sigmoid(z)

print("Weighted sum:", z)
print("Neuron output:", output)
