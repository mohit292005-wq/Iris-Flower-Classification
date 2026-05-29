# Step 1: Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import load_iris

print("Libraries imported successfully!")

iris = load_iris()

# Convert it to a pandas DataFrame so it's easy to view
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target  # 0, 1, or 2 representing the flower types

print("\n--- First 5 rows of the dataset ---")
print(df.head())

X = df.drop('target', axis=1) # Input features
y = df['target']              # Output target


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")


model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model using the training data
model.fit(X_train, y_train)
print("\nModel training completed!")


y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Detailed report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Format: [sepal length, sepal width, petal length, petal width]
new_flower = [[7.2, 3.6, 6.1, 2.5]] 
prediction = model.predict(new_flower)
predicted_species = iris.target_names[prediction[0]]

print(f"\nPredicted species for measurements {new_flower[0]}: {predicted_species.upper()}")