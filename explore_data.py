import pandas as pd

# Load our loan dataset
data = pd.read_csv("loan_data.csv")

# Display the first five records
print(data.head())

# Display information about the dataset
print(data.info())

# Display basic statistical information
print(data.describe())