import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Example data: number of patients waiting and average consult time → wait time
data = {
    "num_patients": [1, 2, 3, 4, 5, 6],
    "avg_consult_time": [10, 15, 20, 20, 25, 30],
    "wait_time": [10, 30, 60, 80, 110, 130]
}

df = pd.DataFrame(data)

X = df[["num_patients", "avg_consult_time"]]
y = df["wait_time"]

model = LinearRegression()
model.fit(X, y)

# Save the model to a file
joblib.dump(model, "wait_time_model.pkl")
print("Model trained and saved!")
