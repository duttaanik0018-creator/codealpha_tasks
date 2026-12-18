
import pandas as pd
import numpy as np

from sklearn.datasets import load_iris

# Load Iris Dataset
iris = load_iris()

# Convert into DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add Species Column
df['species'] = iris.target

# Display First 5 Rows
print("First 5 Rows:")
print(df.head())

# Display Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Display Species Names
print("\nSpecies Names:")
print(iris.target_names)


import matplotlib.pyplot as plt
import seaborn as sns

# Create Scatter Plot
plt.figure(figsize=(8, 5))

sns.scatterplot(
    x='petal length (cm)',
    y='petal width (cm)',
    hue='species',
    data=df,
    palette='viridis'
)

plt.title("Iris Flower Classification")
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")

plt.show()


from sklearn.model_selection import train_test_split

# Input Features
X = iris.data

# Output Labels
y = iris.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


from sklearn.neighbors import KNeighborsClassifier

# Create Model
model = KNeighborsClassifier(n_neighbors=3)

# Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")


from sklearn.metrics import accuracy_score, classification_report

# Predict Test Data
y_pred = model.predict(X_test)

# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))


# Predict New Flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("\nPredicted Flower Species:")
print(iris.target_names[prediction[0]])
