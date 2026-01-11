# Machine Learning - Data Preprocessing (AUTO TARGET COLUMN)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


data = pd.read_csv(r"C:\Users\shanm\Downloads\ML_project\dataset.csv")

print("Dataset Loaded Successfully\n")
print(data.head())

TARGET_COLUMN = data.columns[-1]   # LAST column
print("\nTarget Column Automatically Selected:", TARGET_COLUMN)

X = data.iloc[:, :-1]   
y = data.iloc[:, -1]    

numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

print("\nNumerical Columns:", list(numerical_features))
print("Categorical Columns:", list(categorical_features))

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nData Preprocessing Completed Successfully!")

print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)
