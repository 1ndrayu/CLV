import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib

# --- Step 0: Initial Data Loading and Cleaning ---
file_path = 'OnlineRetail.xlsx'
try:
    df = pd.read_excel(file_path)
    df.dropna(subset=['CustomerID'], inplace=True)
    df['CustomerID'] = df['CustomerID'].astype(int)
    df = df[df['Quantity'] > 0]
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
except Exception as e:
    print(f"Error during re-loading and cleaning for Transformer data prep: {e}")
    exit()

df.sort_values(by=['CustomerID', 'InvoiceDate'], inplace=True)
print("Data loaded, cleaned, and sorted.")

# --- Step 1: Define Training and Prediction Periods ---
cutoff_date = pd.to_datetime('2011-10-31')
df_train = df[df['InvoiceDate'] <= cutoff_date].copy()
df_predict_clv = df[df['InvoiceDate'] > cutoff_date].copy()

# --- Step 2: Define Sequence Features and Target ---
sequence_features = ['TotalPrice', 'Quantity', 'DayOfWeek', 'Month', 'time_since_last_purchase']
customer_sequences = []
customer_ids = []
clv_targets = []
clv_for_app_data = [] # New list to store data for the CSV file

for customer_id, group in df_train.groupby('CustomerID'):
    if len(group) > 1:
        # Calculate time_since_last_purchase for each transaction
        group['time_since_last_purchase'] = group['InvoiceDate'].diff().dt.total_seconds() / (24 * 3600)
        group['time_since_last_purchase'].fillna(0, inplace=True)

        # Extract Day of Week and Month as additional features
        group['DayOfWeek'] = group['InvoiceDate'].dt.dayofweek
        group['Month'] = group['InvoiceDate'].dt.month
        
        sequence = group[sequence_features].values
        
        customer_sequences.append(sequence)
        customer_ids.append(customer_id)

        future_spend = df_predict_clv[df_predict_clv['CustomerID'] == customer_id]['TotalPrice'].sum()
        clv_targets.append(future_spend)

        # Store data for the new CSV file
        clv_for_app_data.append({
            'CustomerID': customer_id,
            'CLV': future_spend,
            'Recency': (pd.to_datetime('2011-10-31') - group['InvoiceDate'].max()).days,
            'Frequency': group['InvoiceDate'].nunique(),
            'Monetary': group['TotalPrice'].sum(),
            'DayOfWeek': group['DayOfWeek'].iloc[-1], # Use last transaction's day of week
            'Month': group['Month'].iloc[-1] # Use last transaction's month
        })

print(f"\nGenerated sequences for {len(customer_sequences)} customers.")

# --- Step 3: Padding Sequences for the Transformer Model ---
MAX_SEQUENCE_LENGTH = 20
X = pad_sequences(customer_sequences, maxlen=MAX_SEQUENCE_LENGTH, dtype='float32', padding='pre', truncating='pre')
y = np.array(clv_targets)

# --- Step 4: Normalizing the Data ---
X_flat = X.reshape(-1, X.shape[-1])
scaler = StandardScaler()
X_flat_scaled = scaler.fit_transform(X_flat)
X_scaled = X_flat_scaled.reshape(X.shape)

# --- Step 5: Save the Prepared Data and new CSV for the app ---
np.save('X_scaled_transformer.npy', X_scaled)
np.save('y_transformer.npy', y)
joblib.dump(scaler, 'transformer_scaler.pkl')
joblib.dump(customer_ids, 'customer_ids_transformer.pkl')

# Create and save the new CSV for the visualizations
clv_app_df = pd.DataFrame(clv_for_app_data)
clv_app_df.to_csv('clv_dataset_for_app.csv', index=False)
print("\nPrepared sequential data saved.")
print("New 'clv_dataset_for_app.csv' with enhanced features saved for app visualizations.")