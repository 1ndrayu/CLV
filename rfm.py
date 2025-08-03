import pandas as pd

# Assuming 'df' is the cleaned DataFrame from the previous step
# (Re-running initial loading and cleaning to ensure df is available)
file_path = 'OnlineRetail.xlsx'
try:
    df = pd.read_excel(file_path)
    df.dropna(subset=['CustomerID'], inplace=True)
    df['CustomerID'] = df['CustomerID'].astype(int)
    df = df[df['Quantity'] > 0]
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
except Exception as e:
    print(f"Error during re-loading and cleaning: {e}")
    exit()

print("\n--- Preparing Data for CLV Target and Model Training ---")

# Define the cutoff date for training and prediction periods
# We'll use data before this date for RFM features, and data after for CLV target
cutoff_date = pd.to_datetime('2011-10-31')
print(f"Cutoff date for training/prediction split: {cutoff_date}")

# 1. Create the training dataset (for RFM features)
df_train = df[df['InvoiceDate'] <= cutoff_date].copy()

# 2. Create the prediction dataset (for CLV target calculation)
df_predict_clv = df[df['InvoiceDate'] > cutoff_date].copy()

print(f"Transactions in training period: {df_train.shape[0]}")
print(f"Transactions in CLV prediction period: {df_predict_clv.shape[0]}")

# --- Calculate RFM features on the training dataset ---
# This is similar to the previous step, but only on df_train
snapshot_date_train = df_train['InvoiceDate'].max() + pd.Timedelta(days=1)
rfm_features = df_train.groupby('CustomerID').agg(
    Recency=('InvoiceDate', lambda date: (snapshot_date_train - date.max()).days),
    Frequency=('InvoiceDate', 'nunique'), # Number of unique invoices
    Monetary=('TotalPrice', 'sum')
)
print("\nRFM features calculated for the training period.")

# --- Calculate CLV (total spend) for the prediction period ---
# We sum up TotalPrice for each customer in the df_predict_clv
clv_target = df_predict_clv.groupby('CustomerID')['TotalPrice'].sum().reset_index()
clv_target.rename(columns={'TotalPrice': 'CLV'}, inplace=True)
print("\nCLV target calculated for the prediction period.")

# --- Merge RFM features and CLV target ---
# We'll inner merge to keep only customers present in both periods (or at least in the training period with future activity)
# An outer merge might also be considered if we want to predict CLV for customers who didn't buy in the future period (CLV=0)
# For MVP, let's start with customers who have some activity in the prediction period for clearer demonstration.
# Later, we can include all customers and assign 0 CLV to those not present in clv_target
clv_dataset = rfm_features.merge(clv_target, on='CustomerID', how='inner')
# Let's consider all customers from rfm_features and set CLV to 0 for those not in clv_target
clv_dataset = rfm_features.merge(clv_target, on='CustomerID', how='left').fillna(0)


print("\nFinal dataset for CLV prediction (RFM features + CLV target) created.")
print(f"Shape of CLV dataset: {clv_dataset.shape}")
print("\nFirst 5 rows of CLV dataset:")
print(clv_dataset.head())
print("\nDescriptive statistics for CLV target:")
print(clv_dataset['CLV'].describe())
print(f"\nNumber of customers with CLV > 0: {(clv_dataset['CLV'] > 0).sum()}")
print(f"Number of customers with CLV = 0: {(clv_dataset['CLV'] == 0).sum()}")