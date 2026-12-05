
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import ttest_ind
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.read_csv("week2_housing_analysis_dataset.csv")

print(df.head())
print(df.shape)
print(df.dtypes)
print(df.isnull().sum())
print(df.duplicated().sum())

sample_df = df.sample(n=50, random_state=42)

price_mean = df["price"].mean()
price_median = df["price"].median()
price_range = df["price"].max() - df["price"].min()
price_std = df["price"].std()
bedrooms_mode = df["bedrooms"].mode()[0]

print(price_mean)
print(price_median)
print(price_range)
print(price_std)
print(bedrooms_mode)

plt.hist(df["price"], bins=20, edgecolor="black")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

ac_summary = df.groupby("airconditioning")["price"].agg(
    count="count",
    mean="mean",
    median="median"
)

overall_mean = df["price"].mean()
group_mean = ac_summary["mean"].mean()

print(ac_summary)
print(overall_mean)
print(group_mean)

for ac_value, group_df in df.groupby("airconditioning"):
    plt.scatter(
        group_df["area"],
        group_df["price"],
        label=ac_value,
        alpha=0.7
    )

plt.xlabel("Area")
plt.ylabel("Price")
plt.legend(title="Air Conditioning")
plt.tight_layout()
plt.show()

cov_matrix = df[["area", "price"]].cov()
corr_value = df["area"].corr(df["price"])

print(cov_matrix)
print(corr_value)

x = df[["area", "bedrooms", "bathrooms"]]
y = df["price"]

print(x.iloc[0].tolist())

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

baseline_price = y_train.median()
baseline_pred = np.full(len(y_test), baseline_price)
baseline_mae = mean_absolute_error(y_test, baseline_pred)

print(baseline_mae)

lr_model = LinearRegression()
lr_model.fit(x_train, y_train)

lr_pred = lr_model.predict(x_test)

lr_mae = mean_absolute_error(y_test, lr_pred)
lr_mse = mean_squared_error(y_test, lr_pred)

print(lr_mae)
print(lr_mse)

residuals = y_test.iloc[:2].to_numpy() - lr_pred[:2]

residual_df = pd.DataFrame({
    "actual": y_test.iloc[:2].to_numpy(),
    "predicted": lr_pred[:2],
    "residual": residuals
})

print(residual_df)

l1_norm = np.sum(np.abs(residuals))
l2_norm = np.sqrt(np.sum(residuals ** 2))

print(l1_norm)
print(l2_norm)

ac_yes = df.loc[df["airconditioning"] == "yes", "price"]
ac_no = df.loc[df["airconditioning"] == "no", "price"]

t_stat, p_value = ttest_ind(
    ac_yes,
    ac_no,
    equal_var=False
)

print(t_stat)
print(p_value)

ridge_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RidgeCV(alphas=[0.01, 0.1, 1, 10, 100], cv=5))
])

ridge_model.fit(x_train, y_train)
ridge_pred = ridge_model.predict(x_test)
ridge_mae = mean_absolute_error(y_test, ridge_pred)

lasso_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LassoCV(cv=5, max_iter=100000))
])

lasso_model.fit(x_train, y_train)
lasso_pred = lasso_model.predict(x_test)
lasso_mae = mean_absolute_error(y_test, lasso_pred)

lasso_coef = lasso_model.named_steps["model"].coef_

print(ridge_mae)
print(lasso_mae)
print(lasso_coef)
print(np.any(np.isclose(lasso_coef, 0)))

model_results = pd.DataFrame({
    "model": ["Baseline", "Linear Regression", "Ridge", "Lasso"],
    "test_mae": [baseline_mae, lr_mae, ridge_mae, lasso_mae]
})

print(model_results)