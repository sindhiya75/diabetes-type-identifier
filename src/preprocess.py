import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_features(df):

    # Features and target (remove Pregnancies column)
    X = df.drop(["Outcome", "Pregnancies"], axis=1)
    y = df["Outcome"]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler