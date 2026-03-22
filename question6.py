from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# Load the Fashion MNIST dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# Normalize the pixel values to the range [0,1]
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Reshape the images to include the channel dimension
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# Build a CNN
model = Sequential()

# Include one Conv2D layer
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))

# Include one MaxPooling2D layer
model.add(MaxPooling2D(pool_size=(2, 2)))

# Include one Dense output layer
model.add(Flatten())
model.add(Dense(10, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model for at least 15 epochs
model.fit(X_train, y_train, epochs = 15, batch_size = 64, validation_split = 0.1, verbose = 1)

# Report the test accuracy
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose = 0)
print("Test Accuracy: ", test_accuracy)

"""
CNNs are preferred because they can automatically learn spatial patterns and reduce the number of parameters comped to
flattening the image

The convolution layer is leanring local features like edges and textures
"""