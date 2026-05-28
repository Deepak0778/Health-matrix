import pandas as pd
import numpy as np
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('diabetes_prediction_dataset.csv')
df = df.drop_duplicates()

# Remove outliers (IQR method)
def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_filtered = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)].copy()
    return df_filtered

numerical_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
for col in numerical_cols:
    df = remove_outliers_iqr(df, col)

# Encode smoking history
df['smoking_history_encoded'] = df['smoking_history'].replace({
    'never': 0, 'No Info': 0, 'former': 1, 'ever': 1, 'not current': 1, 'current': 2
})

# Select only needed features
X = df[['age', 'hypertension', 'bmi', 'blood_glucose_level', 'smoking_history_encoded']]
y = df['heart_disease']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

# Standardize features
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(X_train)
x_test_scaled = scaler.transform(X_test)

# Train KNN classifier
knn = KNeighborsClassifier()
knn.fit(x_train_scaled, y_train)

# Evaluate on scaled data
accuracy = accuracy_score(y_test, knn.predict(x_test_scaled))
print(f"✅ Model Accuracy: {accuracy * 100:.2f}%")

# Save model and scaler
with open("knn_heartmodel.pkl", "wb") as f:
    pickle.dump(knn, f)

with open("scaler_heart.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ Model and Scaler saved successfully.")
