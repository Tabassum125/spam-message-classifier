import os, re, json, glob, joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, ConfusionMatrixDisplay)
from preprocess import clean_text

# ---------- 1. Load data: reads EVERY .csv and .txt file in the data folder ----------
def normalize_label(x):
    x = str(x).strip().lower()
    if x in ("spam", "smishing", "1", "1.0", "junk"):
        return "spam"
    if x in ("ham", "0", "0.0", "not spam", "legit", "legitimate"):
        return "ham"
    return None

def load_file(path):
    """Load one file and return a table with 'label' and 'message' columns."""
    with open(path, encoding="latin-1") as f:
        first_line = f.readline().lower().strip()

    # SMS Spam Collection formats: a "v1,v2" header, or lines like "ham<TAB>message"
    if "v1" in first_line[:10] or re.match(r'^\W*(ham|spam)\b', first_line):
        rows = []
        with open(path, encoding="latin-1") as f:
            for line in f:
                m = re.match(r'^\W*(ham|spam)\W*(.*)$', line.strip(), re.IGNORECASE)
                if m:
                    rows.append((m.group(1).lower(), m.group(2).strip().strip('"')))
        return pd.DataFrame(rows, columns=["label", "message"])

    # Any other CSV: find the label column and the text column by name
    try:
        d = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    except UnicodeDecodeError:
        d = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    cols = {c.lower().strip(): c for c in d.columns}
    label_col = next((cols[k] for k in ("label", "category", "class", "target", "spam") if k in cols), None)
    text_col = next((cols[k] for k in ("text", "message", "sms", "email", "body", "content") if k in cols), None)
    if label_col is None or text_col is None:
        print("  Skipped (could not find label and text columns):", path, list(d.columns))
        return pd.DataFrame(columns=["label", "message"])
    out = pd.DataFrame({"label": d[label_col].map(normalize_label),
                        "message": d[text_col].astype(str)})
    return out.dropna()

frames = []
for path in glob.glob("data/*.csv") + glob.glob("data/*.txt"):
    part = load_file(path)
    print(f"{path}: {len(part)} messages")
    frames.append(part)

if not frames:
    raise SystemExit("No files found in the data folder. Put your dataset CSV files in it.")

df = pd.concat(frames, ignore_index=True).drop_duplicates()
df["target"] = (df["label"] == "spam").astype(int)   # ham = 0, spam = 1
print("Total after removing duplicates:", len(df))
print(df["label"].value_counts())

if df["target"].nunique() < 2:
    raise SystemExit("Need both spam and ham messages. Check your files in the data folder.")

# ---------- 2. Clean text and split into train (80%) and test (20%) ----------
print("Cleaning text...")
df["clean"] = df["message"].apply(clean_text)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["target"], test_size=0.2, random_state=42, stratify=df["target"])

# ---------- 3. TF-IDF (words to numbers) + Logistic Regression ----------
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Try several settings and keep the one with the best F1 score
base = LogisticRegression(max_iter=2000, class_weight="balanced")
grid = GridSearchCV(base, {"C": [0.5, 1, 3, 10, 30]}, scoring="f1", cv=5)
grid.fit(X_train_vec, y_train)
model = grid.best_estimator_
print("Best setting:", grid.best_params_)

# ---------- 4. Evaluate on the hidden test data ----------
pred = model.predict(X_test_vec)
metrics = {
    "accuracy": round(accuracy_score(y_test, pred) * 100, 2),
    "precision": round(precision_score(y_test, pred) * 100, 2),
    "recall": round(recall_score(y_test, pred) * 100, 2),
    "f1": round(f1_score(y_test, pred) * 100, 2),
}
print(metrics)

# Show some messages the model got wrong (to understand its mistakes)
wrong = X_test.index[pred != y_test.values]
print("\nWrong predictions:", len(wrong))
for i in list(wrong)[:15]:
    print(df.loc[i, "label"], "->", df.loc[i, "message"][:100])

# ---------- 5. Save model, confusion matrix and metrics ----------
os.makedirs("model", exist_ok=True)
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["Not Spam", "Spam"], cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("model/confusion_matrix.png", dpi=150, bbox_inches="tight")

joblib.dump(model, "model/model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f)

print("\nDone! Model saved in the 'model' folder.")