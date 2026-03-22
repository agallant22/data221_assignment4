from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

# Standardize the input features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential()
model.add(Dense(12, activation="relu", input_shape = (X_train.shape[1],)))
model.add(Dense(6, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

model.compile(optimizer = "adam", loss = "binary_crossentropy", metrics = ["accuracy"])

# Train a neural network with at least one hidden layer and a sigmoid output unit
model.fit(X_train, y_train, epochs = 50, batch_size = 10, verbose = 0)

train_loss, train_accuracy = model.evaluate(X_train, y_train, verbose = 0)
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose = 0)

# Report training accuracy and test accuracy
print("Train Accuracy:", train_accuracy)
print("Test Accuracy:", test_accuracy)

"""
Feature scaling is necessary for optimization. If features are different scales, the model may not get
optimal results.

An epoch is one pass through the entire training dataset.
"""