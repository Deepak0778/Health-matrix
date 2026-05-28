
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv('Book1.csv')

# Features and target
X = df[['Disease', 'Severity', 'Age']]
y = df['Premium_INR']

# Preprocessing for categorical data
categorical_features = ['Disease', 'Severity']
numeric_features = ['Age']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', 'passthrough', numeric_features)
    ]
)

# Create pipeline with Linear Regression
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model.fit(X_train, y_train)

# Save the model
with open('insurance_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as insurance_model.pkl")

# Evaluate model
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
