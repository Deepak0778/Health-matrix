from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

with open("knn_heartmodel.pkl", "rb") as f:
    knn1 = pickle.load(f)

with open("knn_diabetesmodel.pkl", "rb") as f:
    knn2 = pickle.load(f)
with open("scaler_heart.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("knn_parkinsonsmodel.pkl", "rb") as f:
    knn3 = pickle.load(f)
with open("insurance_model.pkl", "rb") as f:
    model= pickle.load(f)
app = Flask(__name__)

@app.route("/")
@app.route("/home")
def home():
    return render_template("home.html", title="Home")

@app.route("/about")
def about():
    return render_template("about.html", title="About")

@app.route("/diabetes", methods=['GET', 'POST'])
def diabetes():
   if request.method == 'POST':
    try:
        age = float(request.form['age'])
        bmi = float(request.form['bmi'])
        hba1c = float(request.form['hba1c'])
        glucose = float(request.form['glucose'])

        # Prepare input for the model (same feature order)
        input_data = np.array([[age, bmi, hba1c, glucose]])

        # Make prediction
        prediction_class = knn2.predict(input_data)[0]

        if prediction_class == 1:
            result = "High risk"

            # Determine severity based on HbA1c or glucose
            if hba1c >= 9 or glucose >= 250:
                severity = "Severe"
            elif hba1c >= 7.5 or glucose >= 180:
                severity = "Moderate"
            else:
                severity = "Mild"

            recommendation = (
                f"⚠️ You may have a **{severity}** level of diabetes risk. "
                f"Please consult an endocrinologist and follow a healthy lifestyle."
            )

        else:
            result = "Low risk"
            severity = "None"
            recommendation = "✅ Your diabetes risk appears low. Maintain a balanced diet and regular exercise."

    except Exception as e:
        return render_template('diabetes_prediction.html', error=f"Error: {e}")

    # Render template with both
    return render_template(
        'diabetes_prediction.html',
        prediction=result,
        recommendation=recommendation,
        severity=severity
    )

   return render_template("diabetes_prediction.html", title="Diabetes_Prediction")


@app.route("/heart", methods=['GET', 'POST'])
def heart():
    if request.method == 'POST':
        try:
            age = float(request.form['age'])
            hypertension = int(request.form['hypertension'])
            bmi = float(request.form['bmi'])
            glucose = float(request.form['blood'])
            smoking = int(request.form['smoking'])

            # Create a DataFrame matching training feature names
            input_data = pd.DataFrame([{
                'age': age,
                'hypertension': hypertension,
                'bmi': bmi,
                'blood_glucose_level': glucose,
                'smoking_history_encoded': smoking
            }])

            # Scale input if you used StandardScaler
            scaled_input = scaler.transform(input_data)

            # Make prediction
            prediction_class = knn1.predict(scaled_input)[0]

            if prediction_class == 1:
                result = "High risk"

                # Assign severity based on features
                severity_score = 0
                if age >= 60:
                    severity_score += 1
                if bmi >= 30:
                    severity_score += 1
                if glucose >= 200:
                    severity_score += 1
                if hypertension == 1:
                    severity_score += 1

                if severity_score >= 3:
                    severity = "Severe"
                elif severity_score == 2:
                    severity = "Moderate"
                else:
                    severity = "Mild"

                recommendation = (
                    f"⚠️ You may have a **{severity}** risk of heart disease. "
                    f"Please consult a cardiologist and monitor your lifestyle."
                )
            else:
                result = "Low risk"
                severity = "None"
                recommendation = "✅ Your heart disease risk appears low. Maintain a healthy lifestyle."

            return render_template(
                'heart_prediction.html',
                prediction=result,
                recommendation=recommendation,
                severity=severity
            )

        except Exception as e:
            return render_template('heart_prediction.html', error=f"Error: {e}")

    return render_template('heart_prediction.html')

        

 

@app.route("/parkinsons", methods=['GET', 'POST'])
def parkinsons():
    if request.method == 'POST':
        try:
            # Collect inputs from form
            features = [
                'MDVP_Fo_Hz','MDVP_Fhi_Hz','MDVP_Flo_Hz','MDVP_Jitter_percent','MDVP_Jitter_Abs',
                'MDVP_RAP','MDVP_PPQ','Jitter_DDP','MDVP_Shimmer','MDVP_Shimmer_dB','Shimmer_APQ3',
                'Shimmer_APQ5','MDVP_APQ','Shimmer_DDA','NHR','HNR','RPDE','DFA','spread1','spread2','D2','PPE'
            ]

            input_values = [float(request.form[feature]) for feature in features]

            # Create DataFrame with same columns as training
            input_df = pd.DataFrame([input_values], columns=features)

            # Scale input
            scaled_input = scaler.transform(input_df)

            # Make prediction
            prediction = knn3.predict(scaled_input)[0]

            # Determine risk and severity
            if prediction == 1:
                result = "High risk"
                # Optional: estimate severity based on feature thresholds
                avg_freq = input_df['MDVP_Fo_Hz'][0]
                if avg_freq < 130:
                    severity = "Severe"
                elif avg_freq < 160:
                    severity = "Moderate"
                else:
                    severity = "Mild"
                recommendation = f"⚠️ Parkinson's risk detected. Severity: {severity}. Please consult a neurologist."
            else:
                result = "Low risk"
                recommendation = "✅ Your Parkinson's risk appears low. Maintain a healthy lifestyle."

            return render_template("parkinsons_prediction.html", prediction=result, recommendation=recommendation)

        except Exception as e:
            return render_template("parkinsons_prediction.html", error=f"Error: {e}")
    return render_template("parkinsons_prediction.html",title="Parkisons_Prediction")

@app.route("/insurance",methods=['POST','GET'])
def insurance():
    if request.method == 'POST':
        try:
            # Get form data
            disease = request.form['disease']
            severity = request.form['severity']
            age = float(request.form['age'])

            # Prepare input for the model
            input_data = pd.DataFrame([{
                'Disease': disease,
                'Severity': severity,
                'Age': age
            }])
            premium = model.predict(input_data)[0]
            premium = round(premium, 2)

            return render_template('insurance_prediction.html', prediction=f"Estimated Premium: ₹{premium}")

        except Exception as e:
            return render_template('insurance_prediction.html', error=f"Error: {e}")

    return render_template("insurance_prediction.html",title="Insurance_Prediction")








if __name__ == "__main__":
    app.run(debug=True)