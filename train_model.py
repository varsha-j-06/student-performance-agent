"""Trains two models, compares them and saves the better one."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("students.csv")
X, y = df.drop(columns="final_score"), df["final_score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = mean_absolute_error(y_test, pred)
    print(f"{name}: MAE={results[name]:.2f}  R2={r2_score(y_test, pred):.3f}")

best = min(results, key=results.get)
joblib.dump(models[best], "model.pkl")
print("Saved best model:", best)
