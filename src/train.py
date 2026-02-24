import joblib
from sklearn.ensemble import RandomForestClassifier
from preprocess import load_and_preprocess

# Load
x_train, x_test, y_train, y_test = load_and_preprocess('data/creditcard.csv')

# Train Model
model = RandomForestClassifier(n_estimators=100, max_depth=None,random_state=42)
model.fit(x_train, y_train)

# Save Model
joblib.dump(model, "models/fraud_model.pkl")

print("Model trained and saved successfully")