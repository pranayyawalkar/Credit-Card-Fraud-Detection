import joblib
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from preprocess import load_and_preprocess

# Load
x_train, x_test, y_train, y_test = load_and_preprocess('data/creditcard.csv')

# Load Model
model = joblib.load("models/fraud_model.pkl")

# Predict
y_pred = model.predict(x_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nAccuracy: ")
print(accuracy_score(y_test, y_pred))