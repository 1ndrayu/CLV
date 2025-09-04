import pandas as pd

                                                               
                                                                     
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

                                                            
                                                                                 
cutoff_date = pd.to_datetime('2011-10-31')
print(f"Cutoff date for training/prediction split: {cutoff_date}")

                                                   
df_train = df[df['InvoiceDate'] <= cutoff_date].copy()

                                                               
df_predict_clv = df[df['InvoiceDate'] > cutoff_date].copy()

print(f"Transactions in training period: {df_train.shape[0]}")
print(f"Transactions in CLV prediction period: {df_predict_clv.shape[0]}")

                                                        
                                                            
snapshot_date_train = df_train['InvoiceDate'].max() + pd.Timedelta(days=1)
rfm_features = df_train.groupby('CustomerID').agg(
    Recency=('InvoiceDate', lambda date: (snapshot_date_train - date.max()).days),
    Frequency=('InvoiceDate', 'nunique'),                            
    Monetary=('TotalPrice', 'sum')
)
print("\nRFM features calculated for the training period.")

                                                               
                                                              
clv_target = df_predict_clv.groupby('CustomerID')['TotalPrice'].sum().reset_index()
clv_target.rename(columns={'TotalPrice': 'CLV'}, inplace=True)
print("\nCLV target calculated for the prediction period.")

                                           
                                                                                                                            
                                                                                                                             
                                                                                                                
                                                                                         
clv_dataset = rfm_features.merge(clv_target, on='CustomerID', how='inner')
                                                                                             
clv_dataset = rfm_features.merge(clv_target, on='CustomerID', how='left').fillna(0)


print("\nFinal dataset for CLV prediction (RFM features + CLV target) created.")
print(f"Shape of CLV dataset: {clv_dataset.shape}")
print("\nFirst 5 rows of CLV dataset:")
print(clv_dataset.head())
print("\nDescriptive statistics for CLV target:")
print(clv_dataset['CLV'].describe())
print(f"\nNumber of customers with CLV > 0: {(clv_dataset['CLV'] > 0).sum()}")
print(f"Number of customers with CLV = 0: {(clv_dataset['CLV'] == 0).sum()}")