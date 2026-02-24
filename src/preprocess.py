import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    
    # Scale Amount and Time
    scaler = StandardScaler()
    df['scaled_amount'] = scaler.fit_transform(df[["Amount"]])
    df['scaled_time'] = scaler.fit_transform(df[["Time"]])
    df.drop(["Amount", "Time"], axis=1, inplace=True)

    # Feature and target
    x = df.drop("Class", axis=1)
    y = df["Class"]
    
    # Split data
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # Handle Imbalance using SMOTE
    smote = SMOTE(random_state=42)
    x_train_resample, y_train_resample = smote.fit_resample(x_train, y_train)
    
    return x_train_resample, x_test, y_train_resample, y_test