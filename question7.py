from matplotlib import pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

import numpy
import matplotlib.pyplot
from sklearn.metrics import confusion_matrix

(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

model = Sequential()
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(10, activation='softmax'))
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=15, batch_size=64, validation_split=0.1, verbose=1)

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print("Test Accuracy: ", test_accuracy)

# Generate predictions on the test set.
y_probability = model.predict(X_test)
y_predict = numpy.argmax(y_probability, axis=1)
y_true = numpy.argmax(y_test, axis=1)

# Compute and display the confusion matrix
confusion_matrix = confusion_matrix(y_true, y_predict)
print("Confusion Matrix")
print(confusion_matrix)

# Identify and visualize at least three misclassified images
misclassified_index = numpy.where(y_predict != y_true)[0]

class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

for i in range(3):
    index = misclassified_index[i]

    plt.imshow(X_test[index].reshape(28, 28), cmap=plt.get_cmap('gray'))
    plt.title(f"True: {class_names[y_true[index]]}, Prediction: {class_names[y_predict[index]]}")
    plt.show()

"""
One pattern that stands out is some items like shirts and t shirts for example can be misclassified due to how
similar they are in shape

The performance could be improved if more layers were added
"""
