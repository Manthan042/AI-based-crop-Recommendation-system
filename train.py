import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ---------- Load Dataset ----------
# Replace with your dataset path
data = pd.read_csv("Crop_recommendation.csv")

# Features and target
X = data.drop("label", axis=1)
y = data["label"]

# ---------- Scaling ----------
sc = StandardScaler()
ms = MinMaxScaler()

X_scaled = ms.fit_transform(X)
X_scaled = sc.fit_transform(X_scaled)

# ---------- Train/Test Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- Train Model ----------
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ---------- Evaluate ----------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model trained with accuracy: {accuracy:.2f}")

# ---------- Save Pickle Files ----------
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("standscaler.pkl", "wb") as f:
    pickle.dump(sc, f)

with open("minmaxscaler.pkl", "wb") as f:
    pickle.dump(ms, f)

print("✅ Pickle files saved: model.pkl, standscaler.pkl, minmaxscaler.pkl")
