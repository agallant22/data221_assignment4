from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = load_breast_cancer()

X = data.data
y = data.target

# Train-test split 80/20 with stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

# Train a Decision Tree classifier using entropy as the splitting criterion
decisionTree = DecisionTreeClassifier(criterion = "entropy", random_state = 42)

decisionTree.fit(X_train, y_train)

y_train_prediction = decisionTree.predict(X_train)
y_test_prediction = decisionTree.predict(X_test)

# Report the training accuracy and test accuracy of the model
train_accuracy = accuracy_score(y_train, y_train_prediction)
test_accuracy = accuracy_score(y_test, y_test_prediction)

print("Train Accuracy:", train_accuracy)
print("Test Accuracy:", test_accuracy)

"""
Entropy is how much uncertainty there is with the dataset. It is used to determine which features
are used that will give us the best result

The model has very high training accuracy but lower test accuracy meaning it is overfitted
"""