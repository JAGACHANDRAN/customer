import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# STEP 1: GENERATE HISTORICAL SALES DATA
# ==========================================
print("Step 1: Generating 5 years of historical monthly sales data...")

# Generate a continuous monthly timeline from Jan 2021 to Dec 2025 (60 months)
dates = pd.date_range(start='2021-01-01', end='2025-12-01', freq='MS')

np.random.seed(42)
base_sales = 50000
trend_growth = 800  # Monthly upward trend
noise = np.random.normal(0, 3000, len(dates)) # Random fluctuations

# Generate realistic monthly seasonality factors (e.g., higher sales in Nov/Dec holidays)
seasonality = np.array([0.9, 0.85, 0.95, 1.0, 1.05, 1.1, 1.0, 0.95, 1.05, 1.15, 1.3, 1.45])
seasonality_repeated = np.tile(seasonality, 5) # Repeat for 5 years

# Construct synthetic sales
sales_values = (base_sales + (np.arange(len(dates)) * trend_growth)) * seasonality_repeated + noise

df = pd.DataFrame({'Date': dates, 'Sales_USD': sales_values})
df.to_csv('historical_sales.csv', index=False)
print("-> Saved historical data to 'historical_sales.csv'\n")

# ==========================================
# STEP 2: FEATURE ENGINEERING FOR TIME-SERIES
# ==========================================
print("Step 2: Engineering time-based features from dates...")

# Extract basic components
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month

# Create a continuous sequential index (Time Index) to capture overall upward/downward trend
df['Time_Index'] = np.arange(len(df))

# Convert the categorical months into 'dummy/one-hot' binary variables to capture seasonality
df = pd.get_dummies(df, columns=['Month'], drop_first=True)

# Separate features (X) and target variable (y)
# Feature columns include Time_Index and the Month dummy columns (Month_2 through Month_12)
feature_cols = ['Time_Index'] + [col for col in df.columns if 'Month_' in col]
X = df[feature_cols]
y = df['Sales_USD']

# ==========================================
# STEP 3: TRAIN-TEST SPLIT (CHRONOLOGICAL)
# ==========================================
print("Step 3: Splitting data sequentially into training and testing sets...")

# In time series, always split chronologically (don't shuffle randomly!)
# We use the first 48 months for training and the final 12 months (2025) for evaluation
split_point = 48
X_train, X_test = X.iloc[:split_point], X.iloc[split_point:]
y_train, y_test = y.iloc[:split_point], y.iloc[split_point:]

# ==========================================
# STEP 4: MODEL TRAINING & EVALUATION
# ==========================================
print("Step 4: Training Linear Regression model with Trend & Seasonality...")

model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Calculate Evaluation Metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n==============================================")
print("             MODEL ACCURACY REPORT            ")
print("==============================================")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"R-squared Score (R²):       {r2:.2f}")
print("==============================================\n")

# ==========================================
# STEP 5: FORECASTING THE FUTURE (YEAR 2026)
# ==========================================
print("Step 5: Forecasting sales for the next 12 months (Year 2026)...")

future_dates = pd.date_range(start='2026-01-01', end='2026-12-01', freq='MS')
future_df = pd.DataFrame({'Date': future_dates})
future_df['Time_Index'] = np.arange(len(df), len(df) + len(future_dates))
future_df['Month'] = future_df['Date'].dt.month

# Apply identical one-hot encoding structure to future data
future_df = pd.get_dummies(future_df, columns=['Month'], drop_first=True)

# Ensure future data frame matches all columns from training data
for col in feature_cols:
    if col not in future_df.columns:
        future_df[col] = 0

# Reorder columns to match exactly
X_future = future_df[feature_cols]

# Predict future values
future_predictions = model.predict(X_future)
future_df['Forecasted_Sales_USD'] = future_predictions

# Save forecasted expectations
future_df[['Date', 'Forecasted_Sales_USD']].to_csv('sales_forecast_2026.csv', index=False)
print("-> Saved future forecast predictions to 'sales_forecast_2026.csv'\n")

# ==========================================
# STEP 6: VISUALIZATION
# ==========================================
print("Step 6: Displaying visualization...")
print("-> Close the graph window to complete script execution.")

plt.figure(figsize=(12, 6))

# Plot historical actuals used for training
plt.plot(df['Date'][:split_point], y_train, label='Historical Training Data', color='black', lw=2)

# Plot actual test baseline vs what our model guessed
plt.plot(df['Date'][split_point:], y_test, label='Actual 2025 Test Data', color='green', lw=2)
plt.plot(df['Date'][split_point:], y_pred, label='Model 2025 Predictions', color='orange', linestyle='--', lw=2)

# Plot future predictions
plt.plot(future_df['Date'], future_predictions, label='2026 Future Forecast', color='blue', linestyle=':', lw=2.5)

plt.title('Retail Sales Performance: Historical Trends vs Predictions & Future Forecast')
plt.xlabel('Timeline')
plt.ylabel('Revenue (USD)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

print("\nProject Execution Finished Successfully!")