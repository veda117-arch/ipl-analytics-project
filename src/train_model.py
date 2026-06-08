import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


df = pd.read_csv("data/processed/ipl_matches.csv")

df = df.dropna(subset=["team1", "team2", "venue", "toss_winner", "toss_decision", "team1_win"])

df["toss_winner_is_team1"] = (df["toss_winner"] == df["team1"]).astype(int)

features = [
    "team1",
    "team2",
    "venue",
    "toss_decision",
    "toss_winner_is_team1",
]

X = df[features]
y = df["team1_win"]

categorical_features = ["team1", "team2", "venue", "toss_decision"]
numeric_features = ["toss_winner_is_team1"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features),
    ]
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
probs = pipeline.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, preds))
print("ROC-AUC:", roc_auc_score(y_test, probs))

joblib.dump(pipeline, "outputs/ipl_match_model.pkl")

print("Saved outputs/ipl_match_model.pkl")
