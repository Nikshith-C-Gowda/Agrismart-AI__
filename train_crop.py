import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv(r"Smart_Agri\backend\data\crop.csv")
df.columns = [c.strip() for c in df.columns]

features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
X, y = df[features], df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
print("Accuracy:", round(model.score(X_test, y_test), 4))

out = r"models\crop_recommendation\best_crop_model.pkl"
with open(out, "wb") as f:
    pickle.dump(model, f)
print("Saved to", out)
