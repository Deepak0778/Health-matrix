import pandas as pd
import numpy as np
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('parkinsons.csv')
df = df.drop_duplicates()
numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]


knn=KNeighborsClassifier()
x=df.drop(['name','status'],axis=1)
y=df['status']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=2)
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)
scaler.fit(x_train)
x_train=scaler.transform(x_train)
x_test=scaler.transform(x_test)
knn.fit(x_train,y_train)

# Evaluate accuracy
pred = knn.predict(x_test)
print("Model Accuracy:", accuracy_score(y_test, pred))

# Save the model
with open("knn_parkinsonsmodel.pkl", "wb") as f:
    pickle.dump(knn, f)

print("✅ Model saved as knn_park_model.pkl")
