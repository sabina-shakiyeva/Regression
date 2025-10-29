
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_excel("youtube_data.xlsx")
print("Dataset head:")
print(df.head())


print("\nDescriptive Statistics:")
print(df.describe())

print("\nCorrelation Matrix:")
# print(df.corr())
print(df[["Likes", "Comments", "Views"]].corr())


print("\nLikes vs Views correlation:", df["Likes"].corr(df["Views"]))
print("Comments vs Views correlation:", df["Comments"].corr(df["Views"]))


X = df[["Likes", "Comments"]]
y = df["Views"]

lin_reg = LinearRegression()
lin_reg.fit(X, y)

print("\nLinear Regression Coefficients:")
print("Coefficients:", lin_reg.coef_)
print("Intercept:", lin_reg.intercept_)


print(f"Views ≈ {lin_reg.coef_[0]:.2f}*Likes + {lin_reg.coef_[1]:.2f}*Comments + {lin_reg.intercept_:.2f}")


X_gd = df["Likes"].values
Y_gd = df["Views"].values

m, b = 0, 0
L = 0.00000001
epochs = 1000
n = len(X_gd)
errors = []

for i in range(epochs):
    Y_pred = m * X_gd + b
    error = (1 / n) * sum((Y_gd - Y_pred) ** 2)
    errors.append(error)

    D_m = (-2 / n) * sum(X_gd * (Y_gd - Y_pred))
    D_b = (-2 / n) * sum(Y_gd - Y_pred)

    m = m - L * D_m
    b = b - L * D_b

    if i % 500 == 0:
        print(f"Epoch {i}: Error = {error:.2f}")

print(f"\nGradient Descent Result: Views ≈ {m:.2f}*Likes + {b:.2f}")


plt.plot(errors)
plt.xlabel("Epochs")
plt.ylabel("MSE")
plt.title("Gradient Descent Error over Iterations")
plt.show()

like_input = int(input("Like sayını daxil et: "))
comment_input = int(input("Comment sayını daxil et: "))


X_new = np.array([[like_input, comment_input]])
pred_views = lin_reg.predict(X_new)
print(f"Təxmin edilən Views (Linear Regression): {int(pred_views[0])}")


pred_views_gd = m * like_input + b
print(f"Təxmin edilən Views (Gradient Descent): {int(pred_views_gd)}")


y_pred = lin_reg.predict(X)
mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print("\nPerformance Metrics (Linear Regression):")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.2f}")
