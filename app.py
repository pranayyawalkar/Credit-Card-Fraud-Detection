import streamlit as st
import numpy as np
import joblib

model = joblib.load('models/fraud_model.pkl')

st.title("💳 Credit Card Fraud Detection")

st.write("Enter 30 feature value separated by comma")

input_data = st.text_area("Input Features")

if st.button("Predict"):
    try:
        # Remove newlines and extra spaces
        cleaned_input = input_data.replace("\n", "").strip()

        # Split and convert
        values = [float(x.strip()) for x in cleaned_input.split(",")]

        if len(values) != 30:
            st.error("Please enter exactly 30 values.")
        else:
            features = np.array(values).reshape(1, -1)
            prediction = model.predict(features)

            if prediction[0] == 1:
                st.error("Fraud Transaction 🚨")
            else:
                st.success("Normal Transaction ✅")

    except:
        st.error("Please enter valid numeric values.")
        