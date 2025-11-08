import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib, os

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sample_tabular.csv")
MODEL_OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "models", "tabular_rf.joblib"))

df = pd.read_csv(DATA)
features = ["age","sex","heart_rate","bp_sys","bp_dia","spo2","cholesterol"]
X = df[features]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

pred = clf.predict(X_test)
print(classification_report(y_test, pred))
print("Accuracy:", accuracy_score(y_test, pred))

joblib.dump(clf, MODEL_OUT)
print("Saved model to", MODEL_OUT)
