"""
Train and save Iris flower classifier model
"""
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Create and train model
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
model.fit(X_scaled, y)

# Calculate accuracy
accuracy = model.score(X_scaled, y)
print(f"Model trained successfully!")
print(f"Training Accuracy: {accuracy * 100:.2f}%")
print(f"Number of samples: {len(X)}")
print(f"Number of classes: {len(iris.target_names)}")
print(f"Classes: {iris.target_names.tolist()}")

# Save model and scaler
joblib.dump(model, 'svm_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model saved to svm_model.pkl and scaler.pkl")
