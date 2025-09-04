import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.metrics import r2_score
import joblib
import json

                                                                    
file_path = 'OnlineRetail.xlsx'
try:
    df = pd.read_excel(file_path)
    df.dropna(subset=['CustomerID'], inplace=True)
    df['CustomerID'] = df['CustomerID'].astype(int)
    df = df[df['Quantity'] > 0]
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

    cutoff_date = pd.to_datetime('2011-10-31')
    df_train = df[df['InvoiceDate'] <= cutoff_date].copy()
    df_predict_clv = df[df['InvoiceDate'] > cutoff_date].copy()

    snapshot_date_train = df_train['InvoiceDate'].max() + pd.Timedelta(days=1)
    rfm_features = df_train.groupby('CustomerID').agg(
        Recency=('InvoiceDate', lambda date: (snapshot_date_train - date.max()).days),
        Frequency=('InvoiceDate', 'nunique'),
        Monetary=('TotalPrice', 'sum')
    )

    clv_target = df_predict_clv.groupby('CustomerID')['TotalPrice'].sum().reset_index()
    clv_target.rename(columns={'TotalPrice': 'CLV'}, inplace=True)

    clv_dataset = rfm_features.merge(clv_target, on='CustomerID', how='left').fillna(0)
except Exception as e:
    print(f"Error during re-loading and data preparation for model training: {e}")
    exit()
                       

print("\n--- Starting Neural Network Model Building and Training ---")

                           
print("\n--- Removing Outliers based on 99th Percentile ---")
                                                                        
recency_cap = clv_dataset['Recency'].quantile(0.99)
frequency_cap = clv_dataset['Frequency'].quantile(0.99)
monetary_cap = clv_dataset['Monetary'].quantile(0.99)
clv_cap = clv_dataset['CLV'].quantile(0.99)

print(f"Original dataset size: {len(clv_dataset)}")

                                               
clv_dataset = clv_dataset[
    (clv_dataset['Recency'] <= recency_cap) &
    (clv_dataset['Frequency'] <= frequency_cap) &
    (clv_dataset['Monetary'] <= monetary_cap) &
    (clv_dataset['CLV'] <= clv_cap)
]

print(f"Filtered dataset size: {len(clv_dataset)}")

                                                
print("Applying log transformation to RFM features...")
clv_dataset['Recency_log'] = np.log1p(clv_dataset['Recency'])
clv_dataset['Frequency_log'] = np.log1p(clv_dataset['Frequency'])
clv_dataset['Monetary_log'] = np.log1p(clv_dataset['Monetary'])

                                                                 
X = clv_dataset[['Recency_log', 'Frequency_log', 'Monetary_log']]
y = clv_dataset['CLV']

                                                           
X.columns = ['Recency', 'Frequency', 'Monetary']

                 
                               
scaler = StandardScaler()
                                    
X_scaled = scaler.fit_transform(X)

print("\nFeatures scaled using StandardScaler.")
print(f"Shape of scaled features: {X_scaled.shape}")

                     
                                                                           
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print(f"\nTraining set shape (X_train, y_train): {X_train.shape}, {y_train.shape}")
print(f"Testing set shape (X_test, y_test): {X_test.shape}, {y_test.shape}")

                                                          
                                                              
                                                                   
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),                                   
    Dense(32, activation='relu'),                                                       
    Dense(1)                                                                                                         
])

print("\nNeural Network Model Architecture:")
model.summary()

                      
                                                                      
                                                                  
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
print("\nModel compiled.")

                   
                                          
                                                                                        
                                                            
print("\nTraining the model...")
history = model.fit(X_train, y_train,
                    epochs=50,                                                      
                    batch_size=32,                        
                    validation_split=0.1,                                                          
                    verbose=1)

print("\nModel training complete.")

                                            
loss, mae = model.evaluate(X_test, y_test, verbose=0)
y_pred_for_metrics = model.predict(X_test)
r2 = r2_score(y_test, y_pred_for_metrics.ravel())

print(f"\nModel Evaluation on Test Set:")
print(f"Mean Squared Error (MSE): {loss:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"R-squared (R²): {r2:.2f}")

metrics = {
    'mse': loss,
    'mae': mae,
    'r2': r2
}
with open('model_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)
 
# Persist the trained model and scaler for later use
model.save('clv_prediction_model.h5')
joblib.dump(scaler, 'clv_scaler.pkl')
print("\nModel saved as 'clv_prediction_model.h5'")
print("Scaler saved as 'clv_scaler.pkl'")

                                                            
clv_dataset.to_csv('clv_dataset_for_app.csv', index=False)
joblib.dump(X_test, 'X_test_for_app.pkl')
joblib.dump(y_test, 'y_test_for_app.pkl')

                                                    
y_pred = model.predict(X_test)
joblib.dump(y_pred, 'y_pred_for_app.pkl')

print("\nSaved clv_dataset_for_app.csv, X_test_for_app.pkl, y_test_for_app.pkl, y_pred_for_app.pkl for Streamlit app.")