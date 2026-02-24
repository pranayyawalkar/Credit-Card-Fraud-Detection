# 💳 Credit Card Fraud Detection

## 📌 Overview
This project detects fraudulent credit card transactions using Machine Learning.
The dataset is highly imbalanced, so SMOTE was applied to improve fraud detection.

## 🚀 Features
- Data preprocessing & scaling
- SMOTE for imbalance handling
- Random Forest classifier
- Model evaluation (Precision, Recall, F1-score)
- Streamlit web deployment

## 📂 Project Structure
See folder structure above.

## ▶ How to Run

1. Install dependencies:
pip install -r requirements.txt

2. Train model:
cd src
python train.py

3. Evaluate:
python evaluate.py

4. Run app:
streamlit run app.py
