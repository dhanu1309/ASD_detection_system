import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("AUTISM_DATASET.csv")

# Preprocessing: Map Categorical to Numeric
data['Sex'] = data['Sex'].map({'M': 1, 'F': 0})
# Ensure all columns are numeric (handling potential strings in other columns if any)
for col in ['Jaundice', 'Family_mem_with_ASD']:
    if data[col].dtype == 'object':
        data[col] = data[col].map({'Yes': 1, 'No': 0, '1': 1, '0': 0})

# Features (X) and Target (y)
# We drop the target 'ASD_traits'
X = data.drop("ASD_traits", axis=1)
y = data["ASD_traits"]

# Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model and the list of feature names to stay synced
pickle.dump(model, open("ASD_model.sav", "wb"))
print("Model trained and saved successfully with features:", list(X.columns))