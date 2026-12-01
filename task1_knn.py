import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("bank.csv", sep=";")

numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])

knn = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3)),
])
knn.fit(X_train, y_train)

predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]

lines = [
    "TASK 1: KNN Subscription Classifier (n_neighbors=3)",
    f"Dataset rows: {len(df)}",
    f"Train/test rows: {len(X_train)} / {len(X_test)}",
    "Confusion matrix (rows = actual, columns = predicted; order 0 = no, 1 = yes):",
    str(confusion_matrix(y_test, predicted)),
    f"Precision: {precision_score(y_test, predicted, zero_division=0):.3f}",
    f"Recall: {recall_score(y_test, predicted, zero_division=0):.3f}",
    f"F1-score: {f1_score(y_test, predicted, zero_division=0):.3f}",
    f"ROC-AUC: {roc_auc_score(y_test, probability):.3f}",
    "",
    "False positive: the model predicts that a client will subscribe, but the client does not, so the bank wastes time and money contacting that client.",
    "False negative: the model predicts that a client will not subscribe, but the client would have, so the bank misses a real sales opportunity.",
]

text = "\n".join(lines)
print(text)
with open("task1_results.txt", "w", encoding="utf-8") as f:
    f.write(text + "\n")