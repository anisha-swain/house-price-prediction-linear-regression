import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# -------------------------------
# 1. Load Data
# -------------------------------
print("First 5 Rows of Dataset")
data = pd.read_csv('housing-data.csv')
print(data.head().T)

# -------------------------------
# 2. Check Missing Values
# -------------------------------
print("\nMissing Values Count:")
print(data.isnull().sum())

# -------------------------------
# 3. Handle Binary Categorical Variables
# -------------------------------
categorical_col = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
def binary_map(x):
    """
    Function to map 'yes' and 'no' values to 1 and 0, respectively.
    
    Parameters:
    x (pandas Series): Input Series containing 'yes' and 'no' values.
    
    Returns:
    pandas Series: Mapped Series with 'yes' mapped to 1 and 'no' mapped to 0.
    """
    return x.map({'yes': 1, 'no': 0})

data[categorical_col] = data[categorical_col].apply(binary_map)


# -------------------------------
# 4. Handle Multi-class Categorical Variable
# -------------------------------
dummy_col = pd.get_dummies(data['furnishingstatus'], drop_first=True)

# Concatenate and drop original column
data = pd.concat([data, dummy_col], axis=1)
data.drop(['furnishingstatus'], axis=1, inplace=True)

# -------------------------------
# 5. Train-Test Split
# -------------------------------
np.random.seed(0)

df_train, df_test = train_test_split(
    data, train_size=0.7, test_size=0.3, random_state=100
)

print("\nFirst 5 Rows of Train Dataset")
print(df_train.head().T)

print("\nFirst 5 Rows of Test Dataset")
print(df_test.head().T)

# -------------------------------
# 6. Separate Features & Target
# -------------------------------
y_train = df_train['price']
x_train = df_train.drop('price', axis=1)

y_test = df_test['price']
x_test = df_test.drop('price', axis=1)

# -------------------------------
# 7. Feature Scaling (ONLY features, not target)
# -------------------------------
scaler = MinMaxScaler()

col_to_scale = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']

x_train[col_to_scale] = scaler.fit_transform(x_train[col_to_scale])
x_test[col_to_scale] = scaler.transform(x_test[col_to_scale])

# -------------------------------
# 8. Train Model
# -------------------------------
print("\nTraining the Linear Regression Model")
linear_regression = LinearRegression()
linear_regression.fit(x_train, y_train)

# -------------------------------
# 9. Predictions
# -------------------------------
print("Testing the Linear Regression Model")
prediction = linear_regression.predict(x_test)

# -------------------------------
# 10. Model Evaluation
# -------------------------------
coefficients = linear_regression.coef_
print(f"\nCoefficients: {coefficients}")

# Use TEST data for evaluation
score = linear_regression.score(x_test, y_test)
print(f"Model Score (R² on test data): {score}")

r2 = r2_score(y_test, prediction)
print(f"R2 Score: {r2}")

mse = mean_squared_error(y_test, prediction)
print(f"Mean Squared Error: {mse}")

rmse = np.sqrt(mse)
print(f"RMSE: {rmse}")

# -------------------------------
# 11. Feature Importance
# -------------------------------
feature_importance = pd.DataFrame({
    'Feature': x_train.columns,
    'Coefficient': coefficients
}).sort_values(by='Coefficient', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# -------------------------------
# 12. Actual vs Predicted
# -------------------------------
comparison_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': prediction
})

print("\nActual vs Predicted:")
print(comparison_df.head(10))

# -------------------------------
# 13. Visualization
# -------------------------------

# Scatter plot
plt.figure()
plt.scatter(y_test, prediction)

min_val = min(y_test.min(), prediction.min())
max_val = max(y_test.max(), prediction.max())

plt.plot([min_val, max_val], [min_val, max_val])

plt.title('Actual vs Predicted')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.show()

# Residual plot
residuals = y_test - prediction

plt.figure()
plt.scatter(prediction, residuals)
plt.axhline(y=0)

plt.title("Residual Plot")
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.show()