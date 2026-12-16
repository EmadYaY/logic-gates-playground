import numpy as np
import tensorflow as tf

# Define the input and output data for the logic gates

# AND gate
X_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y_and = np.array([[0], [0], [0], [1]], dtype=np.float32)

# Build the neural network model for the AND gate
model_and = tf.keras.Sequential()
model_and.add(tf.keras.layers.Dense(
    units=1, activation='sigmoid', input_shape=(2,)))

# Compile and train the model for the AND gate
model_and.compile(loss='mean_squared_error',
                  optimizer=tf.keras.optimizers.SGD(learning_rate=0.1))
model_and.fit(X_and, Y_and, epochs=1000, verbose=0)

# Test the model for the AND gate
test_data_and = np.array([[1, 1], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
predictions_and = model_and.predict(test_data_and)
print("AND Gate Predictions:")
print(np.round(predictions_and))
