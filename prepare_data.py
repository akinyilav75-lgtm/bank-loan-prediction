import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.preprocessing import StandardScaler
# Load the credit card dataset
data = pd.read_excel(
    "default of credit card clients.xls",
    header=1
)

# 1. Dataset dimensions
print("DATASET SIZE:")
print(data.shape)

# 2. Missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())

# 3. Duplicate records
print("\nDUPLICATE RECORDS:")
print(data.duplicated().sum())

# 4. Data types
print("\nDATA TYPES:")
print(data.dtypes)

# 5. Target distribution
print("\nDEFAULT DISTRIBUTION:")
print(data["default payment next month"].value_counts())
# 6. Check duplicate records
print("\nDUPLICATE RECORDS:")
print(data.duplicated().sum())

# 7. Preview the column names
print("\nCOLUMN NAMES:")
print(data.columns.tolist())

# 8. Display statistical summaries
print("\nSTATISTICAL SUMMARY:")
print(data.describe())
# Inspect repayment status values
print("\nREPAYMENT STATUS VALUES:")

payment_columns = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

for column in payment_columns:
    print(f"\n{column}:")
    print(data[column].value_counts().sort_index())
    # Inspect categorical variables

categorical_columns = [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

for column in categorical_columns:
    print(f"\n{column} DISTRIBUTION:")
    print(data[column].value_counts().sort_index())
    # Remove customer ID

data_clean = data.drop(columns=["ID"])

print("\nDATASET AFTER REMOVING ID:")
print(data_clean.shape)

print("\nREMAINING COLUMNS:")
print(data_clean.columns.tolist())
# Investigate unusual categorical values

print("\nUNUSUAL EDUCATION VALUES:")
print(data_clean[data_clean["EDUCATION"].isin([0, 5, 6])]["EDUCATION"].value_counts())

print("\nUNUSUAL MARRIAGE VALUES:")
print(data_clean[data_clean["MARRIAGE"] == 0]["MARRIAGE"].value_counts())
# Handle unusual education categories
data_clean["EDUCATION"] = data_clean["EDUCATION"].replace({
    0: 4,
    5: 4,
    6: 4
})

# Handle unusual marriage category
data_clean["MARRIAGE"] = data_clean["MARRIAGE"].replace({
    0: 3
})

# Verify the changes
print("\nEDUCATION AFTER CLEANING:")
print(data_clean["EDUCATION"].value_counts().sort_index())

print("\nMARRIAGE AFTER CLEANING:")
print(data_clean["MARRIAGE"].value_counts().sort_index())
# Separate features (X) and target (y)

X = data_clean.drop(columns=["default payment next month"])

y = data_clean["default payment next month"]

# Check the results
print("\nFEATURES (X):")
print(X.shape)

print("\nTARGET (y):")
print(y.shape)

print("\nTARGET DISTRIBUTION:")
print(y.value_counts())
# STEP 6: Split the dataset

# First, separate 60% training data from 40% remaining data
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Divide the remaining 40% equally into validation and testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Display dataset sizes
print("\nDATASET SPLIT RESULTS:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
# STEP 7: Encode categorical variables

categorical_columns = [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

# Encode training data
X_train_encoded = pd.get_dummies(
    X_train,
    columns=categorical_columns,
    dtype=int
)

# Encode validation data
X_val_encoded = pd.get_dummies(
    X_val,
    columns=categorical_columns,
    dtype=int
).reindex(columns=X_train_encoded.columns, fill_value=0)

# Encode testing data
X_test_encoded = pd.get_dummies(
    X_test,
    columns=categorical_columns,
    dtype=int
).reindex(columns=X_train_encoded.columns, fill_value=0)

# Check the results
print("\nSHAPES AFTER ENCODING:")
print("Training:", X_train_encoded.shape)
print("Validation:", X_val_encoded.shape)
print("Testing:", X_test_encoded.shape)

print("\nENCODED COLUMN NAMES:")
print(X_train_encoded.columns.tolist())
# STEP 8: Feature Scaling

scaler = StandardScaler()

# Fit the scaler using training data only
X_train_scaled = scaler.fit_transform(X_train_encoded)

# Apply the same scaling to validation and testing data
X_val_scaled = scaler.transform(X_val_encoded)
X_test_scaled = scaler.transform(X_test_encoded)

# Check the results
print("\nSHAPES AFTER SCALING:")
print("Training:", X_train_scaled.shape)
print("Validation:", X_val_scaled.shape)
print("Testing:", X_test_scaled.shape)

print("\nFIRST FIVE SCALED ROWS:")
print(X_train_scaled[:5])
# STEP 9: Train Logistic Regression

model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

# Train the model
model.fit(X_train_scaled, y_train)

print("\nMODEL TRAINING COMPLETED!")

# Make predictions on validation data
# STEP 11: Probability Threshold Tuning

# Get the probability of default for each customer
y_val_prob = model.predict_proba(X_val_scaled)[:, 1]

# Set the decision threshold to 40%
threshold = 0.40

# Convert probabilities into predictions
y_val_pred = (y_val_prob >= threshold).astype(int)

# Evaluate the model
print("\nTHRESHOLD:", threshold)

print("\nVALIDATION ACCURACY:")
print(accuracy_score(y_val, y_val_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_val, y_val_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_val, y_val_pred))

print("\nFIRST 10 VALIDATION PREDICTIONS:")
print(y_val_pred[:10])
# STEP 10: Evaluate the model

print("\nVALIDATION ACCURACY:")
print(accuracy_score(y_val, y_val_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_val, y_val_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_val, y_val_pred))
# STEP 12: FINAL TESTING AND MODEL SAVING

# Predict default probabilities on unseen test data
y_test_prob = model.predict_proba(X_test_scaled)[:, 1]

# Use the selected 50% threshold
y_test_pred = (y_test_prob >= 0.50).astype(int)

# Evaluate the final model
print("\nFINAL TEST ACCURACY:")
print(accuracy_score(y_test, y_test_pred))

print("\nFINAL CONFUSION MATRIX:")
print(confusion_matrix(y_test, y_test_pred))

print("\nFINAL CLASSIFICATION REPORT:")
print(classification_report(y_test, y_test_pred))

# Save the model and preprocessing objects
joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "feature_columns": X_train_encoded.columns.tolist()
    },
    "credit_default_model.joblib"
)

print("\nMODEL A SAVED SUCCESSFULLY!")