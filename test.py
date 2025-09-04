import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import json

                                         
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
                                                            

    # Apply the same log1p transformation used during training
    recency_log = np.log1p(recency)
    frequency_log = np.log1p(frequency)
    monetary_log = np.log1p(monetary)

    customer_data = pd.DataFrame([[recency_log, frequency_log, monetary_log]],
                                 columns=['Recency', 'Frequency', 'Monetary'])

                                                   
                                                                            
    customer_data_scaled = scaler.transform(customer_data)

                         
                                                                                           
    predicted_clv = model.predict(customer_data_scaled)[0][0]

                                                                                                 
                                                                
    return max(0, predicted_clv)

                                                                  

print("\n--- Model Performance Metrics ---")
try:
    with open('model_metrics.json', 'r') as f:
        metrics = json.load(f)
    print(f"Mean Squared Error (MSE): {metrics['mse']:.2f}")
    print(f"Mean Absolute Error (MAE): {metrics['mae']:.2f}")
    print(f"R-squared (R²): {metrics['r2']:.2f}")
except FileNotFoundError:
    print("Could not find 'model_metrics.json'. Please run train.py to generate metrics.")
except Exception as e:
    print(f"An error occurred while reading metrics: {e}")

print("\n--- Testing with Hypothetical Customers ---")

                                                                         
r1, f1, m1 = 10, 50, 2500.0
clv1 = predict_clv(r1, f1, m1)
print(f"Customer 1 (R={r1}, F={f1}, M={m1}): Predicted CLV = ${clv1:.2f}")

                                                                       
r2, f2, m2 = 300, 2, 50.0
clv2 = predict_clv(r2, f2, m2)
print(f"Customer 2 (R={r2}, F={f2}, M={m2}): Predicted CLV = ${clv2:.2f}")

                                         
r3, f3, m3 = 60, 15, 750.0
clv3 = predict_clv(r3, f3, m3)
print(f"Customer 3 (R={r3}, F={f3}, M={m3}): Predicted CLV = ${clv3:.2f}")

                                                                                  
                                                                          
                                                              
                                                                                      

                                                 
                                                      
                                                       
                        
                                                          
                                                                                                  
 
                                                                           
                                                                                            
                                                                                                     
 
                                                                                    
                                                                                  
                                                                                
                                                        
 
                                                                                                                               
                                                                           
                                                                                                                                                                             