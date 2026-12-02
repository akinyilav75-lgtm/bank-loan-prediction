import pandas as pd
from sklearn.model_selection import train_test_split

# Load the dataset
data = pd.read_csv("loan_data.csv")

# Separate input features (X) from the target (y)
X = data.drop("loan_status", axis=1)
y = data["loan_status"]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Display the dataset sizes
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Create the machine learning model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

# Make predictions using test data
predictions = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))
print("\nActual values:", list(y_test))
print("Predicted values:", list(predictions))