import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title='Heart Disease Prediction', layout='wide')

model = joblib.load('models/heart_disease_model.pkl')

st.title('Heart Disease Prediction Dashboard')
st.write('Enter patient details below to predict heart disease risk.')
st.info('This is a machine learning demo built using a small dataset to demonstrate data preprocessing, model training, and pipeline development skills. It is not intended for medical diagnosis.')

col1, col2 = st.columns(2)

with col1:
    age = st.number_input('Age', 1, 120, 50)
    gender = st.selectbox('Gender', ['male', 'female'])
    cholesterol = st.number_input('Cholesterol', 50, 500, 200)
    st.caption('Healthy range: 125–200 mg/dL')
    blood_pressure = st.number_input('Blood Pressure', 50, 250, 120)
    st.caption('Normal range: 120–130 mmHg')
    heart_rate = st.number_input('Heart Rate', 30, 200, 70)
    st.caption('Normal resting range: 60–100 bpm')
    smoking = st.selectbox('Smoking', ['never', 'former', 'current'])
    alcohol_intake = st.selectbox('Alcohol Intake', ['moderate', 'heavy'])

with col2:
    exercise_hours = st.number_input('Exercise Hours', 0, 24, 2)
    st.caption('Recommended: 1–2 hrs daily')
    family_history = st.selectbox('Family History', ['yes', 'no'])
    diabetes = st.selectbox('Diabetes', ['yes', 'no'])
    obesity = st.selectbox('Obesity', ['yes', 'no'])
    stress_level = st.number_input('Stress Level', 1, 10, 5)
    st.caption('Healthy range: 1–4')
    blood_sugar = st.number_input('Blood Sugar', 50, 400, 100)
    st.caption('Normal fasting: 70–100 mg/dL')
    exercise_induced_angina = st.selectbox('Exercise Induced Angina', ['yes', 'no'])
    st.caption('Angina means chest pain due to reduced blood flow to heart. Exercise induced angina = chest pain triggered during physical activity')
    chest_pain_type = st.selectbox('Chest Pain Type', ['typical angina', 'atypical angina'])
    st.caption('Typical: chest pressure during activity, relieved by rest | Atypical: unusual discomfort not clearly linked to activity')

if st.button('Predict Risk'):
    input_data = pd.DataFrame({
        'age': [age],
        'gender': [gender],
        'cholesterol': [cholesterol],
        'blood pressure': [blood_pressure],
        'heart rate': [heart_rate],
        'smoking': [smoking],
        'alcohol intake': [alcohol_intake],
        'exercise hours': [exercise_hours],
        'family history': [family_history],
        'diabetes': [diabetes],
        'obesity': [obesity],
        'stress level': [stress_level],
        'blood sugar': [blood_sugar],
        'exercise induced angina': [exercise_induced_angina],
        'chest pain type': [chest_pain_type]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0].max()

    st.subheader('Prediction Result')

    if prediction == 1:
        st.error(f'High Risk of Heart Disease ({probability:.2%})')
    else:
        st.success(f'Low Risk of Heart Disease ({probability:.2%})')
