# Diabetes Type Identifier

A machine learning project that predicts diabetes outcomes using patient health metrics and a Random Forest classifier.

## Project Overview

This project builds and trains a Random Forest model to classify whether a patient has diabetes based on various health indicators. The model uses features such as glucose levels, blood pressure, BMI, insulin levels, and other clinical measurements.

## Features Used

The model uses the following 7 features (Pregnancies column has been removed):

- **Glucose** – Plasma glucose concentration
- **Blood Pressure** – Diastolic blood pressure
- **Skin Thickness** – Triceps skin fold thickness
- **Insulin** – 2-hour serum insulin level
- **BMI** – Body mass index
- **Diabetes Pedigree Function** – Genetic diabetes risk factor
- **Age** – Patient age in years

## Project Structure

```
diabetes type identifier/
├── main.py                 # Main script with interactive predictions
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── data/
│   └── diabetes.csv       # Dataset (331 records)
└── src/
    ├── preprocess.py      # Data preprocessing and scaling
    └── model.py           # Model training (legacy - integrated into main.py)
```

## Installation

### Prerequisites
- Python 3.7 or higher
- pip (Python package manager)

### Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd "c:\Users\HAI\Downloads\diabetes type identifier"
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Or install manually:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn
   ```

## Usage

### Run the Project

Execute the main script:

```bash
python main.py
```

### Interactive Prediction

After the model trains, you'll be prompted to enter patient health values:

```
Model trained successfully!

Enter Glucose: 120
Enter Blood Pressure: 70
Enter Skin Thickness: 30
Enter Insulin: 0
Enter BMI: 25
Enter Diabetes Pedigree Function: 0.5
Enter Age: 45

Prediction: Not Diabetic
```

The model will output either **"Prediction: Diabetic"** or **"Prediction: Not Diabetic"**.

## Model Performance

The Random Forest classifier achieves approximately **74.6% accuracy** on the test set:

```
              precision    recall  f1-score   support

           0       0.80      0.85      0.82        46
           1       0.61      0.52      0.56        21

    accuracy                           0.75        67
   macro avg       0.70      0.69      0.69        67
weighted avg       0.74      0.75      0.74        67
```

- **Class 0 (No Diabetes):** High precision (80%) and recall (85%)
- **Class 1 (Diabetes):** Moderate precision (61%) and recall (52%)

## Dataset

- **File:** `data/diabetes.csv`
- **Records:** 331 patient samples
- **Features:** 8 columns (7 features + 1 target variable)
- **Target Variable:** `Outcome` (0 = No diabetes, 1 = Diabetes)

## Dependencies

See `requirements.txt` for all dependencies:

- **pandas** – Data manipulation and CSV handling
- **numpy** – Numerical computations
- **scikit-learn** – Machine learning models and preprocessing
- **matplotlib** – Data visualization
- **seaborn** – Statistical visualization
- **imbalanced-learn** – Handling imbalanced datasets

## Recent Changes

- **Removed Pregnancies feature** – The `Pregnancies` column has been excluded from the model to improve predictions and simplify user input

## Files Description

### main.py
Main entry point that:
1. Loads the diabetes dataset
2. Preprocesses and scales features (excluding Pregnancies)
3. Trains a Random Forest model
4. Collects user input for predictions
5. Makes and displays predictions

### src/preprocess.py
Preprocessing utilities:
- `load_data(path)` – Load CSV data
- `preprocess_features(df)` – Scale features and separate X, y

### src/model.py
Model training (legacy file, functionality moved to main.py)

## Troubleshooting

**Issue:** `ModuleNotFoundError: No module named 'pandas'`
- **Solution:** Install dependencies with `pip install -r requirements.txt`

**Issue:** `FileNotFoundError: data/diabetes.csv`
- **Solution:** Ensure you're running the script from the project root directory

**Issue:** Model predictions seem off
- **Solution:** Verify data types match (all numeric inputs for health metrics)

## Future Improvements

- Add data validation for user inputs
- Implement cross-validation for better model evaluation
- Test other classification algorithms (Logistic Regression, SVM)
- Add feature importance analysis
- Create a web interface for easier predictions
- Handle missing values in the dataset

## License

This project is open source and available for educational purposes.

## Author

Created for diabetes risk prediction using machine learning.
