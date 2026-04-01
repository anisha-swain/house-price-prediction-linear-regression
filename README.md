# 🏠 House Price Prediction using Linear Regression

This project is part of my learning journey in AI & Machine Learning, where I explore and apply data preprocessing and regression techniques to predict house prices. As a beginner, this project helped me understand how real-world data is prepared and used to build a predictive model.

## 📂 Dataset

- Source: [Kaggle Housing Dataset](https://www.kaggle.com/datasets/ashydv/housing-dataset)
- File used: `housing-data.csv`

## ✅ Task Objectives

- Load and explore the dataset
- Handle categorical variables (binary & multi-class)
- Perform feature scaling
- Split data into training and testing sets
- Train a Linear Regression model
- Evaluate model performance using regression metrics
- Visualize predictions and residuals

## 🧠 Key Concepts Applied

- Data preprocessing
- Binary encoding & one-hot encoding
- Feature scaling using Min-Max Scaler
- Train-test split
- Linear Regression modeling
- Model evaluation (R², MSE, RMSE)
- Data visualization with Matplotlib

## 🛠️ Tools & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## 📊 Results

- R² Score: ~0.67
- RMSE: ~1.13 million

The model explains around **67% of the variance** in house prices, indicating a reasonably good fit for a basic Linear Regression model. Key influencing features include:

- Area
- Number of bathrooms
- Number of stories

## 🔍 Step-by-Step Breakdown

### 🧾 1. Data Loading & Exploration

- Loaded dataset using Pandas
- Displayed first few rows
- Checked for missing values

### 🧼 2. Data Preprocessing

#### 🔹 Binary Encoding

- Converted categorical features (`yes` / `no`) into numerical format (1 / 0)

#### 🔹 One-Hot Encoding

- Applied one-hot encoding on `furnishingstatus`
- Used `drop_first=True` to avoid dummy variable trap

### ⚖️ 3. Feature Scaling

- Applied **Min-Max Scaling** on numerical features:
  - `area`, `bedrooms`, `bathrooms`, `stories`, `parking`
- Ensured scaling is applied only on training data and then transformed on test data

### 🔀 4. Train-Test Split

- Split dataset into:
  - 70% training data
  - 30% testing data

### 🤖 5. Model Training

- Used **Linear Regression** from Scikit-learn
- Trained model on scaled training data

### 📈 6. Model Evaluation

- Evaluated model using:
  - R² Score
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)

### 📊 7. Visualization

#### 🔹 Actual vs Predicted Plot

- Compared predicted values with actual values

#### 🔹 Residual Plot

- Checked error distribution to evaluate model performance

## 📉 Visualizations

### 🔹 Actual vs Predicted

![Actual vs Predicted](figure_1.png)

### 🔹 Residual Plot

![Residual Plot](figure_2.png)

## 🚀 Conclusion

This project helped me build a strong foundation in:

- Data preprocessing techniques
- Regression modeling
- Model evaluation and interpretation

It serves as a stepping stone towards more advanced machine learning models and real-world applications.

## 📌 Future Improvements

- Apply Ridge and Lasso Regression
- Perform feature selection
- Try advanced models like Random Forest
- Hyperparameter tuning

## 🧑‍💻 Contributor

| Name         | Linkedin Profile                                                   | Role      |
| ------------ | ------------------------------------------------------------------ | --------- |
| Anisha Swain | [anisha-swain](https://www.linkedin.com/in/anisha-swain-81594a360) | Developer |
