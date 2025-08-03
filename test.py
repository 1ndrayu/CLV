import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# --- Load the saved model and scaler ---
try:
    model = tf.keras.models.load_model('clv_prediction_model.h5')
    scaler = joblib.load('clv_scaler.pkl')
    print("Model and Scaler loaded successfully!")
except Exception as e:
    print(f"Error loading model or scaler: {e}")
    print("Please ensure 'clv_prediction_model.h5' and 'clv_scaler.pkl' are in the current directory.")
    exit()

print("\n--- Implementing Prediction Functionality ---")

def predict_clv(recency, frequency, monetary):
    """
    Predicts Customer Lifetime Value for a single customer using the trained model.

    Args:
        recency (int): Recency value for the customer.
        frequency (int): Frequency value for the customer.
        monetary (float): Monetary value for the customer.

    Returns:
        float: Predicted CLV.
    """
    # Create a DataFrame for the new customer's RFM features
    # The column names must match those used during training ('Recency', 'Frequency', 'Monetary')
    customer_data = pd.DataFrame([[recency, frequency, monetary]],
                                 columns=['Recency', 'Frequency', 'Monetary'])

    # Scale the input data using the trained scaler
    # It's crucial to use the SAME scaler that was fit on the training data.
    customer_data_scaled = scaler.transform(customer_data)

    # Make the prediction
    # The model expects a batch of inputs, so we use [0] to get the single prediction value
    predicted_clv = model.predict(customer_data_scaled)[0][0]

    # Ensure CLV is not negative (though the model might predict slightly negative in some cases,
    # as spend cannot be negative). For MVP, we can cap it at 0.
    return max(0, predicted_clv)

# --- Test the prediction function with hypothetical customers ---

print("\n--- Testing with Hypothetical Customers ---")

# Example 1: A recent, frequent, high-spending customer (likely high CLV)
r1, f1, m1 = 10, 50, 2500.0
clv1 = predict_clv(r1, f1, m1)
print(f"Customer 1 (R={r1}, F={f1}, M={m1}): Predicted CLV = ${clv1:.2f}")

# Example 2: An old, infrequent, low-spending customer (likely low CLV)
r2, f2, m2 = 300, 2, 50.0
clv2 = predict_clv(r2, f2, m2)
print(f"Customer 2 (R={r2}, F={f2}, M={m2}): Predicted CLV = ${clv2:.2f}")

# Example 3: A moderately active customer
r3, f3, m3 = 60, 15, 750.0
clv3 = predict_clv(r3, f3, m3)
print(f"Customer 3 (R={r3}, F={f3}, M={m3}): Predicted CLV = ${clv3:.2f}")

# You can also use actual customer data from your `clv_dataset` to see predictions
# for existing customers. Let's pick a random customer from your test set.
# This requires having X_test available from the previous run.
# For simplicity, I'll use a placeholder but in a continuous script you'd have X_test.

# If you still have X_test from the previous run:
# from sklearn.model_selection import train_test_split
# X = clv_dataset[['Recency', 'Frequency', 'Monetary']]
# y = clv_dataset['CLV']
# X_scaled = scaler.transform(X) # Scale all X, then split
# X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
#
# # Pick a random customer from the unscaled X data corresponding to X_test
# # (This requires a bit more careful indexing if you want to pick from original RFM values)
# # For now, stick to hypothetical, or manually pick from clv_dataset.head() and unscale it if needed
#
# # Let's just grab the actual RFM values from the first customer in the clv_dataset
# # Make sure you're using the original, unscaled values for input to the function
# first_customer_rfm = clv_dataset[['Recency', 'Frequency', 'Monetary']].iloc[0]
# first_customer_clv_actual = clv_dataset['CLV'].iloc[0]
#
# r_actual, f_actual, m_actual = first_customer_rfm['Recency'], first_customer_rfm['Frequency'], first_customer_rfm['Monetary']
# clv_predicted_actual_customer = predict_clv(r_actual, f_actual, m_actual)
# print(f"\nActual Customer (R={r_actual}, F={f_actual}, M={m_actual}): Predicted CLV = ${clv_predicted_actual_customer:.2f}, Actual CLV = ${first_customer_clv_actual:.2f}")