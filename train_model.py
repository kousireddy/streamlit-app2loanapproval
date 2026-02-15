import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("loan_data.csv")

# Drop Loan_ID column
data = data.drop("Loan_ID", axis=1)

# Handle missing values
data = data.fillna(method="ffill")

# Convert categorical columns
data = pd.get_dummies(data, drop_first=True)

# Split features & target
X = data.drop("Loan_Status_Y", axis=1)
y = data["Loan_Status_Y"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

# Save column names
pickle.dump(X.columns, open("columns.pkl", "wb"))

print("Model trained & saved")
