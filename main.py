import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("data/diabetes.csv")

# Split features and target (drop Pregnancies)
X = df.drop(["Outcome", "Pregnancies"], axis=1)
y = df["Outcome"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

print("\nModel trained successfully!\n")

# ---- USER INPUT ----

# collect inputs for remaining features

glucose = float(input("Enter Glucose: "))
bp = float(input("Enter Blood Pressure: "))
skin = float(input("Enter Skin Thickness: "))
insulin = float(input("Enter Insulin: "))
bmi = float(input("Enter BMI: "))
dpf = float(input("Enter Diabetes Pedigree Function: "))
age = float(input("Enter Age: "))

# Convert input to dataframe (columns already match X after drop)
user_data = pd.DataFrame(
    [[glucose, bp, skin, insulin, bmi, dpf, age]],
    columns=X.columns
)

# Scale input
user_scaled = scaler.transform(user_data)

# Predict
prediction = model.predict(user_scaled)

print()

if prediction[0] == 1:
    print("Prediction: Diabetic")
else:
    print("Prediction: Not Diabetic")