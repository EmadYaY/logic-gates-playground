import numpy as np
import tensorflow as tf

# Define the input and output data for the logic gates

# AND gate
X_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y_and = np.array([[0], [0], [0], [1]], dtype=np.float32)

# OR gate
X_or = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y_or = np.array([[0], [1], [1], [1]], dtype=np.float32)

# XOR gate
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y_xor = np.array([[0], [1], [1], [0]], dtype=np.float32)

# Build the neural network model
model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(
    units=1, activation='sigmoid', input_shape=(2,)))

# Compile and train the model for the AND gate
model.compile(loss='mean_squared_error',
              optimizer=tf.keras.optimizers.SGD(learning_rate=0.1))
model.fit(X_and, Y_and, epochs=1000, verbose=0)

# Test the model for the AND gate
test_data_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
predictions_and = np.round(model.predict(test_data_and))
print("AND Gate Predictions:")
print(predictions_and)

# Compile and train the model for the OR gate
model.compile(loss='mean_squared_error',
              optimizer=tf.keras.optimizers.SGD(learning_rate=0.1))
model.fit(X_or, Y_or, epochs=1000, verbose=0)

# Test the model for the OR gate
test_data_or = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
predictions_or = np.round(model.predict(test_data_or))
print("OR Gate Predictions:")
print(predictions_or)

# Build a new neural network model for the XOR gate
model_xor = tf.keras.Sequential()
model_xor.add(tf.keras.layers.Dense(
    units=2, activation='sigmoid', input_shape=(2,)))
model_xor.add(tf.keras.layers.Dense(units=1, activation='sigmoid'))

# Compile and train the model for the XOR gate
model_xor.compile(loss='mean_squared_error',
                  optimizer=tf.keras.optimizers.SGD(learning_rate=0.1))
model_xor.fit(X_xor, Y_xor, epochs=1000, verbose=0)

# Test the model for the XOR gate
test_data_xor = np.array([[1, 1], [0, 0], [1, 0], [1, 1]], dtype=np.float32)
predictions_xor = np.round(model_xor.predict(test_data_xor))
print("XOR Gate Predictions:")
print(predictions_xor)
