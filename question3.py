from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import numpy

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

# Train the constrained model and report training and test accuracy
decisionTree = DecisionTreeClassifier(criterion = "entropy", max_depth = 3, random_state = 42)

decisionTree.fit(X_train, y_train)

y_train_prediction = decisionTree.predict(X_train)
y_test_prediction = decisionTree.predict(X_test)

train_accuracy = accuracy_score(y_train, y_train_prediction)
test_accuracy = accuracy_score(y_test, y_test_prediction)

print("Train Accuracy:", train_accuracy)
print("Test Accuracy:", test_accuracy)

# Display the top five most important features according to the model
important_features = decisionTree.feature_importances_
feature_names = data.feature_names

list_of_features = numpy.argsort(important_features)[::-1][:5]

print("\nTop 5 Important Features:")
for i in list_of_features:
    print(f"{feature_names[i]}, {important_features[i]:.4f}")


"""
By controlling model complexity, overfitting is affected because it will be less likely that the model memorizes
the training data.

Feature importance will tell us which features are most influential to the model's decision making.
"""