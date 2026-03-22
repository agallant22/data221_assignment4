from sklearn.datasets import load_breast_cancer
import numpy

data = load_breast_cancer()

#  Construct the feature matrix X and target vector y
X = data.data
y = data.target

# Report the shape of X and y
print("Shape of X: ", X.shape)
print("Shape of y: ", y.shape)

# Report the number of samples belonging to each class
unique, counts = numpy.unique(y, return_counts=True)
class_counts = dict(zip(unique, counts))

print("Class distribution: ", class_counts)

for label, count in class_counts.items():
    print(f"{data.target_names[label]}: {count}")

"""
The dataset is imbalanced because there are more benign samples than there are malignant (357 vs 212)

Class balance is important because of how machine learning models can be biased towards the majority. If a model
predicts all benign cases correctly for example but fails to predict malignant cases, the model could have a higher
accuracy because of this but in reality, the model isn't producing results that are actually reliable.
"""