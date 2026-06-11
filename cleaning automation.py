import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# STEP 1: GENERATE DIRTY RAW DATASET
# ==========================================
print("Step 1: Generating a dirty dataset (simulating raw business data)...")
np.random.seed(10)
records = 200

raw_data = {
    'TransactionID': [100 + i for i in range(records)],
    'Product_Name': np.random.choice([' Laptop ', 'Smartphone', '  Headphones', 'Tablet', 'Monitor ', None], size=records),
    'Units_Sold': np.random.choice([1, 2, 3, 4, 5, np.nan, -10], size=records, p=[0.4, 0.3, 0.1, 0.1, 0.05, 0.03, 0.02]),
    'Unit_Price_USD': np.random.choice([1200, 800, 150, 400, 300, 0, np.nan], size=records, p=[0.2, 0.3, 0.2, 0.1, 0.1, 0.05, 0.05]),
    'Region': np.random.choice(['North', 'south', 'NORTH', 'East', 'West', 'west'], size=records)
}

df_dirty = pd.DataFrame(raw_data)

# Inject intentional duplicate rows to test cleaning script
df_dirty = pd.concat([df_dirty, df_dirty.iloc[:15]], ignore_index=True)
df_dirty.to_csv('dirty_raw_data.csv', index=False)
print(f"-> Created 'dirty_raw_data.csv' with {len(df_dirty)} rows containing errors.\n")

# ==========================================
# STEP 2: AUTOMATED CLEANING PIPELINE
# ==========================================
print("Step 2: Executing automated data cleaning pipeline...")

def clean_data(filepath):
    # Load dataset
    df = pd.read_csv(filepath)
    initial_rows = len(df)
    
    # 1. Handle Duplicates
    df.drop_duplicates(inplace=True)
    duplicate_count = initial_rows - len(df)
    
    # 2. Standardize Text Strings (Remove whitespaces and fix mismatched casing)
    df['Product_Name'] = df['Product_Name'].str.strip().str.title()
    df['Region'] = df['Region'].str.strip().str.upper()
    
    # 3. Handle Missing Values
    # Fill missing product names with a fallback label
    df['Product_Name'] = df['Product_Name'].fillna('Unknown Product')
    
    # 4. Filter Out Logical Anomalies / Invalid Data
    # Drop rows where units sold are missing, 0, or negative numbers
    df = df[df['Units_Sold'] > 0]
    # Drop rows where unit price is missing or less than or equal to 0
    df = df[df['Unit_Price_USD'] > 0]
    
    # 5. Feature Engineering (Calculate Total Sales)
    df['Total_Revenue_USD'] = df['Units_Sold'] * df['Unit_Price_USD']
    
    print(f"   [Clean Log] Removed {duplicate_count} duplicate rows.")
    print(f"   [Clean Log] Filtered anomalies. Rows retained: {len(df)} out of {initial_rows}.")
    return df

df_clean = clean_data('dirty_raw_data.csv')
df_clean.to_csv('cleaned_sales_data.csv', index=False)
print("-> Cleaned dataset exported to 'cleaned_sales_data.csv'\n")

# ==========================================
# STEP 3: AUTOMATED METRICS REPORTING
# ==========================================
print("Step 3: Calculating business metrics and generating summaries...")

# Calculate key performance indicators (KPIs)
total_revenue = df_clean['Total_Revenue_USD'].sum()
total_units = df_clean['Units_Sold'].sum()
avg_order_value = df_clean['Total_Revenue_USD'].mean()

# Aggregate revenue summaries
regional_summary = df_clean.groupby('Region')['Total_Revenue_USD'].sum().reset_index()
product_summary = df_clean.groupby('Product_Name')['Units_Sold'].sum().sort_values(ascending=False).reset_index()

# Write a text-based Executive Summary report
report_filename = "Executive_Sales_Report.txt"
with open(report_filename, "w") as report:
    report.write("==================================================\n")
    report.write("          AUTOMATED BUSINESS PERFORMANCE REPORT   \n")
    report.write("==================================================\n")
    report.write(f"Report Generated On: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    report.write(f"• Total Revenue Generated: ${total_revenue:,.2f}\n")
    report.write(f"• Total Volume Units Sold: {int(total_units):,}\n")
    report.write(f"• Average Order Transaction Value: ${avg_order_value:,.2f}\n\n")
    report.write("--- Regional Performance Breakdown ---\n")
    report.write(regional_summary.to_string(index=False))
    report.write("\n\n--- Product Unit Volume Ranking ---\n")
    report.write(product_summary.to_string(index=False))
    report.write("\n==================================================")

print(f"-> Text dashboard summary saved to '{report_filename}'")

# ==========================================
# STEP 4: AUTOMATED CHART GENERATION
# ==========================================
print("Step 4: Compiling visual reporting charts...")
print("-> Close the graph window to complete script execution.")

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Chart 1: Revenue by Region
ax[0].bar(regional_summary['Region'], regional_summary['Total_Revenue_USD'], color='#1f77b4', edgecolor='black')
ax[0].set_title('Total Revenue Contribution by Region')
ax[0].set_ylabel('Revenue ($)')
ax[0].grid(axis='y', linestyle='--', alpha=0.4)

# Chart 2: Product Performance
ax[1].barh(product_summary['Product_Name'], product_summary['Units_Sold'], color='#2ca02c', edgecolor='black')
ax[1].set_title('Product Volume Distribution')
ax[1].set_xlabel('Units Sold')
ax[1].invert_yaxis()  # Put highest selling item on top
ax[1].grid(axis='x', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('sales_insights_dashboard.png', dpi=300)
plt.show()

print("\nProject Pipeline Completed Successfully!")