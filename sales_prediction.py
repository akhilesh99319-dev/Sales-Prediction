import pandas as pd
import matplotlib
from pathlib import Path

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "advertising.csv")

print("Dataset Loaded Successfully\n")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nMissing Values")
print(df.isnull().sum())

plt.figure(figsize=(8,5))

plt.scatter(df["TV"], df["Sales"])

plt.title("TV Advertising vs Sales")
plt.xlabel("TV Advertising Budget")
plt.ylabel("Sales")

plt.savefig(BASE_DIR / "sales_graph.png")
plt.close()

X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nModel Evaluation")

print("MAE:", round(mean_absolute_error(y_test, predictions), 2))

print("R2 Score:", round(r2_score(y_test, predictions), 2))

print("\nEnter Advertising Budget")

tv = float(input("TV Budget: "))
radio = float(input("Radio Budget: "))
newspaper = float(input("Newspaper Budget: "))

sample = pd.DataFrame(
    [[tv, radio, newspaper]],
    columns=["TV", "Radio", "Newspaper"]
)

result = model.predict(sample)

print("\nPredicted Sales:")
print(round(result[0], 2))
