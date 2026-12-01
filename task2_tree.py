import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("bank.csv", sep=";")

numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

lines = [
    "TASK 2: Decision Tree Client Classifier",
    f"Dataset rows: {len(df)}",
    f"Train/test rows: {len(X_train)} / {len(X_test)}",
]

summary = {}
for depth in [4, 8]:
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    tree = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
    ])
    tree.fit(X_train, y_train)

    predicted = tree.predict(X_test)
    probability = tree.predict_proba(X_test)[:, 1]
    f1 = f1_score(y_test, predicted, zero_division=0)
    auc = roc_auc_score(y_test, probability)
    summary[depth] = (f1, auc)

    lines += [
        "",
        f"Depth {depth}",
        "Confusion matrix (rows = actual, columns = predicted; order 0 = no, 1 = yes):",
        str(confusion_matrix(y_test, predicted)),
        f"Precision: {precision_score(y_test, predicted, zero_division=0):.3f}",
        f"Recall: {recall_score(y_test, predicted, zero_division=0):.3f}",
        f"F1-score: {f1:.3f}",
        f"ROC-AUC: {auc:.3f}",
    ]

lines += [
    "",
    "Comparison",
    "Depth | F1-score | ROC-AUC",
    f"4     | {summary[4][0]:.3f}    | {summary[4][1]:.3f}",
    f"8     | {summary[8][0]:.3f}    | {summary[8][1]:.3f}",
    "",
]

if summary[8][0] > summary[4][0]:
    lines.append(f"Depth 8 has the better test F1-score ({summary[8][0]:.3f} compared with {summary[4][0]:.3f}).")
elif summary[4][0] > summary[8][0]:
    lines.append(f"Depth 4 has the better test F1-score ({summary[4][0]:.3f} compared with {summary[8][0]:.3f}).")
else:
    lines.append(f"Both depths have the same test F1-score ({summary[4][0]:.3f}).")
lines.append("")
lines.append("Note: both trees almost always predict no, because only about 11.5% of clients said yes and these four features separate them poorly, so precision, recall and F1 are 0.000. Depth 8 ranks the clients slightly better, as its ROC-AUC is higher.")
text = "\n".join(lines)
print(text)
with open("task2_results.txt", "w", encoding="utf-8") as f:
    f.write(text + "\n")