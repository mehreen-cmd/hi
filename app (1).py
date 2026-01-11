import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC

# 1️⃣ Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
df = pd.read_csv(url, names=columns)

# 2️⃣ Handle invalid zero values
invalid_zero_cols = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
for col in invalid_zero_cols:
    df[col] = df[col].replace(0, df[col].median())

# 3️⃣ Features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 4️⃣ Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5️⃣ PCA (95% variance)
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# 6️⃣ Train SVM (best model)
model = SVC(kernel='rbf', random_state=42)
model.fit(X_pca, y)

# 7️⃣ Streamlit interface
st.title("🩺 Diabetes Prediction App")
st.write("Enter patient medical details below to predict whether they are Diabetic or Non-Diabetic.")

# 8️⃣ User Inputs
pregnancies = st.number_input("Pregnancies", 0, 20, 0)
glucose = st.number_input("Glucose", 0.0, 300.0, 120.0)
blood_pressure = st.number_input("Blood Pressure", 0.0, 200.0, 70.0)
skin_thickness = st.number_input("Skin Thickness", 0.0, 100.0, 20.0)
insulin = st.number_input("Insulin", 0.0, 900.0, 79.0)
bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = st.number_input("Age", 1, 120, 33)

# 9️⃣ Prepare input for prediction
input_data = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
                          columns=X.columns)

# 10️⃣ Scale + PCA transform
input_scaled = scaler.transform(input_data)
input_pca = pca.transform(input_scaled)

# 11️⃣ Predict
if st.button("Predict"):
    prediction = model.predict(input_pca)[0]
    
    if prediction == 1:
        st.error("❌ Prediction: The patient is **Diabetic**", icon="⚠️")
    else:
        st.success("✅ Prediction: The patient is **Non-Diabetic**", icon="✅")
    
    st.markdown(f"**Predicted class (0 = Non-Diabetic, 1 = Diabetic): {prediction}**")
