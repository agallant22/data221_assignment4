from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

# Decision Tree
decisionTree = DecisionTreeClassifier(criterion = "entropy", max_depth = 3, random_state = 42)

decisionTree.fit(X_train, y_train)

decisionTree_prediction = decisionTree.predict(X_test)
decisionTree_confusionMatrix = confusion_matrix(y_test, decisionTree_prediction)

print("Decision Tree Confusion Matrix:")
print(decisionTree_confusionMatrix)


# Neural Network
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = Sequential()
model.add(Dense(12, activation="relu", input_shape = (X_train.shape[1],)))
model.add(Dense(6, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

model.compile(optimizer = "adam", loss = "binary_crossentropy", metrics = ["accuracy"])

# Train a neural network with at least one hidden layer and a sigmoid output unit
model.fit(X_train_scaled, y_train, epochs = 50, batch_size = 10, verbose = 0)

neural_network_prediction = (model.predict(X_test_scaled) > 0.5).astype(int)
neural_network_confusion_Matrix = confusion_matrix(y_test, neural_network_prediction)

print("Neural Network Confusion Matrix:")
print(neural_network_confusion_Matrix)

"""
The decision tree is easier to understand because it has clear decision rules that you can follow so you can
understand how predictions are made.

An advantage for decision trees would be that it is easy to interpret but has the disadvantage of being prone to overfitting.

An advantage for neural networks is that it has really strong performance but a disadvantage can be that it isn't as
easy to understand what it is doing to get the results.
"""