import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("bank.csv", sep=";")

numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)


def build_pipeline(model):
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prepare", preprocessing), ("model", model)])


candidates = []
for k in [3, 5, 9]:
    candidates.append(("KNN", f"n_neighbors={k}", build_pipeline(KNeighborsClassifier(n_neighbors=k))))
for depth in [3, 5, 8]:
    candidates.append(("Decision Tree", f"max_depth={depth}", build_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42))))

lines = [
    "TASK 3: Compare Two Classifiers Fairly",
    f"Dataset rows: {len(df)}",
    f"Train/validation/test rows: {len(X_train)} / {len(X_val)} / {len(X_test)}",
    "",
    "Validation F1-scores of the six candidates:",
]

best = None
for name, setting, pipeline in candidates:
    pipeline.fit(X_train, y_train)
    val_f1 = f1_score(y_val, pipeline.predict(X_val), zero_division=0)
    lines.append(f"{name} ({setting}): {val_f1:.3f}")
    if best is None or val_f1 > best[0]:
        best = (val_f1, name, setting, pipeline)

val_f1, name, setting, chosen = best
lines += [
    "",
    f"Chosen classifier: {name} ({setting}) with validation F1-score {val_f1:.3f}",
]

predicted = chosen.predict(X_test)
probability = chosen.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, predicted)
tn, fp, fn, tp = cm.ravel()
precision = precision_score(y_test, predicted, zero_division=0)
recall = recall_score(y_test, predicted, zero_division=0)
f1 = f1_score(y_test, predicted, zero_division=0)
auc = roc_auc_score(y_test, probability)

lines += [
    "",
    "Final test results of the chosen pipeline (untouched test data):",
    "Confusion matrix (rows = actual, columns = predicted; order 0 = no, 1 = yes):",
    str(cm),
    f"Precision: {precision:.3f}",
    f"Recall: {recall:.3f}",
    f"F1-score: {f1:.3f}",
    f"ROC-AUC: {auc:.3f}",
    "",
    "Conclusion:",
    f"The chosen model produced {fn} false negatives, which means it missed {fn} of the {fn + tp} clients who really subscribed, and its recall was {recall:.3f}. "
    "False negatives are costly for the bank because each one is a potential customer who would have accepted the term deposit but was never contacted, so recall matters more than overall accuracy here. "
    "To find more of these clients, the bank could lower the decision threshold or use class weights, accepting more false positives in return.",
]

text = "\n".join(lines)
print(text)
with open("task3_results.txt", "w", encoding="utf-8") as f:
    f.write(text + "\n")