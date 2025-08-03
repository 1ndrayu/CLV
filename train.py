import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# --- Re-run previous steps to ensure 'clv_dataset' is available ---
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
# --- End of re-run ---

print("\n--- Starting Neural Network Model Building and Training ---")

# Define features (X) and target (y)
X = clv_dataset[['Recency', 'Frequency', 'Monetary']]
y = clv_dataset['CLV']

# 1. Data Scaling
# Initialize the StandardScaler
scaler = StandardScaler()
# Fit on features and transform them
X_scaled = scaler.fit_transform(X)

print("\nFeatures scaled using StandardScaler.")
print(f"Shape of scaled features: {X_scaled.shape}")

# 2. Train-Test Split
# Split the data into training and testing sets (e.g., 80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print(f"\nTraining set shape (X_train, y_train): {X_train.shape}, {y_train.shape}")
print(f"Testing set shape (X_test, y_test): {X_test.shape}, {y_test.shape}")

# 3. Model Architecture (Feedforward Neural Network - MLP)
# We'll use a simple sequential model with a few dense layers.
# The number of input features is 3 (Recency, Frequency, Monetary).
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)), # Input layer + first hidden layer
    Dense(32, activation='relu'),                                  # Second hidden layer
    Dense(1)                                                       # Output layer for regression (single output: CLV)
])

print("\nNeural Network Model Architecture:")
model.summary()

# 4. Model Compilation
# Using 'adam' optimizer, 'mean_squared_error' as loss for regression,
# and 'mean_absolute_error' as a metric for easier interpretation.
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
print("\nModel compiled.")

# 5. Model Training
# Train the model using the training data.
# 'epochs' is the number of times the model will go through the entire training dataset.
# 'batch_size' is the number of samples per gradient update.
print("\nTraining the model...")
history = model.fit(X_train, y_train,
                    epochs=50,       # You can adjust this; 50 is a reasonable start
                    batch_size=32,   # You can adjust this
                    validation_split=0.1, # Use 10% of training data for validation during training
                    verbose=1)

print("\nModel training complete.")

# --- Evaluate the model on the test set ---
loss, mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\nModel Evaluation on Test Set:")
print(f"Mean Squared Error (MSE): {loss:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")

# Save the trained model and scaler for later use (e.g., deployment)
model.save('clv_prediction_model.h5')
import joblib
joblib.dump(scaler, 'clv_scaler.pkl')

print("\nModel saved as 'clv_prediction_model.h5'")
print("Scaler saved as 'clv_scaler.pkl'")

# Save clv_dataset and test set for Streamlit visualizations
clv_dataset.to_csv('clv_dataset_for_app.csv', index=False)
joblib.dump(X_test, 'X_test_for_app.pkl')
joblib.dump(y_test, 'y_test_for_app.pkl')

# Generate predictions on the test set and save them
y_pred = model.predict(X_test)
joblib.dump(y_pred, 'y_pred_for_app.pkl')

print("\nSaved clv_dataset_for_app.csv, X_test_for_app.pkl, y_test_for_app.pkl, y_pred_for_app.pkl for Streamlit app.")