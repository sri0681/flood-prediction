import joblib
import os

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# =========================================================
# 1. LOAD DATASET
# =========================================================

df = pd.read_csv("dataset/flood_dataset_classification.csv")

print("Dataset Shape:")
print(df.shape)


# =========================================================
# 2. SELECT FEATURES
# =========================================================

features = [
    "Latitude",
    "Longitude",
    "time",
    "Rainfall",
    "Elevation",
    "Slope",
    "distance"
]

X = df[features]
y = df["occured"]

print("\nFeatures used:")
print(features)

print("\nX shape:")
print(X.shape)

print("\ny shape:")
print(y.shape)


# =========================================================
# 3. TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:")
print(X_train.shape)

print("\nTesting data:")
print(X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


# =========================================================
# 4. DECISION TREE
# =========================================================

dt_model = DecisionTreeClassifier(
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

print("\nDecision Tree Accuracy:")
print(accuracy_score(y_test, dt_pred))


# =========================================================
# 5. RANDOM FOREST
# =========================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Accuracy:")
print(accuracy_score(y_test, rf_pred))


# =========================================================
# 6. KNN
# =========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_model = KNeighborsClassifier(
    n_neighbors=5
)

knn_model.fit(X_train_scaled, y_train)

knn_pred = knn_model.predict(X_test_scaled)

print("\nKNN Accuracy:")
print(accuracy_score(y_test, knn_pred))


# =========================================================
# 7. XGBOOST
# =========================================================

xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

print("\nXGBoost Accuracy:")
print(accuracy_score(y_test, xgb_pred))


# =========================================================
# 8. MODEL EVALUATION
# =========================================================

models = {
    "Decision Tree": dt_pred,
    "Random Forest": rf_pred,
    "KNN": knn_pred,
    "XGBoost": xgb_pred
}


print("\n\n========================================")
print("        MODEL PERFORMANCE")
print("========================================")


results = []

for name, predictions in models.items():

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions
    )

    recall = recall_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions
    )

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1
    ])

    print("\n----------------------------------------")
    print(name)
    print("----------------------------------------")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions
        )
    )


# =========================================================
# 9. SUMMARY TABLE
# =========================================================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

print("\n\n========================================")
print("             FINAL RESULTS")
print("========================================")

print(
    results_df.to_string(
        index=False
    )
)

# =========================================================
# 10. SAVE BEST MODEL
# =========================================================

os.makedirs("model", exist_ok=True)

joblib.dump(
    rf_model,
    "model/flood_model.pkl"
)

joblib.dump(
    features,
    "model/features.pkl"
)

print("\nBest model saved successfully!")

print("Model: Random Forest")
print("Saved to: model/flood_model.pkl")