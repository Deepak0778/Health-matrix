import pandas as pd
import numpy as np
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv('diabetes_prediction_dataset.csv')
df = df.drop_duplicates()
knn=KNeighborsClassifier()
x=df.drop(['gender','hypertension','heart_disease',	'smoking_history','diabetes'],axis=1)
y=df['diabetes']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=2)
knn.fit(x_train,y_train)
pred=knn.predict(x_test)


# Evaluate accuracy
pred = knn.predict(x_test)
print("Model Accuracy:", accuracy_score(y_test, pred))

# Save the model
with open("knn_diabetesmodel.pkl", "wb") as f:
    pickle.dump(knn, f)

print("✅ Model saved as knn_diabetes_model.pkl")
