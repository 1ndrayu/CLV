import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Set a style for matplotlib plots for better aesthetics
plt.style.use('ggplot')

# Load the saved model, scaler, and datasets
@st.cache_resource
def load_resources():
    try:
        model = tf.keras.models.load_model('clv_prediction_model.h5')
        scaler = joblib.load('clv_scaler.pkl')
        clv_data = pd.read_csv('clv_dataset_for_app.csv')

        # Drop CustomerID from clv_data as it's not a feature for the model
        clv_data_features = clv_data[['Recency', 'Frequency', 'Monetary']]
        clv_data_clv = clv_data['CLV']

        # X_test_scaled is already scaled features from the test set
        X_test_loaded = joblib.load('X_test_for_app.pkl')
        y_test_loaded = joblib.load('y_test_for_app.pkl')
        y_pred_loaded = joblib.load('y_pred_for_app.pkl')

        return model, scaler, clv_data_features, clv_data_clv, X_test_loaded, y_test_loaded, y_pred_loaded
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        st.error("Please ensure all required files (model, scaler, datasets) are in the same directory.")
        return None, None, None, None, None, None, None

model, scaler, clv_data_features, clv_data_clv, X_test_scaled, y_test_actual, y_test_predicted = load_resources()

st.title("Customer Lifetime Value (CLV) Predictor MVP")
st.write("Leveraging neural networks to estimate how much value a customer will bring in the future.")

if model is None or scaler is None or clv_data_features is None:
    st.stop()

# --- Prediction Interface ---
st.header("Predict CLV for a New Customer")
st.write("Input the customer's recent activity (Recency), how often they buy (Frequency), and how much they've spent (Monetary).")

recency_input = st.number_input("Recency (Days since last purchase - lower is better):", min_value=0, max_value=1000, value=30, help="Number of days since the customer's last purchase. E.g., 30 means they bought 30 days ago.")
frequency_input = st.number_input("Frequency (Number of unique purchases - higher is better):", min_value=0, max_value=500, value=10, help="Total number of distinct times the customer has made a purchase. E.g., 10 means they've bought 10 times.")
monetary_input = st.number_input("Monetary (Total spend - higher is better):", min_value=0.0, max_value=100000.0, value=500.0, help="Total amount of money the customer has spent with us. E.g., 500.0 means they've spent $500.")

predicted_clv = None
if st.button("Predict CLV"):
    customer_input_data = pd.DataFrame([[recency_input, frequency_input, monetary_input]],
                                 columns=['Recency', 'Frequency', 'Monetary'])
    customer_data_scaled = scaler.transform(customer_input_data)
    predicted_clv_raw = model.predict(customer_data_scaled)[0][0]
    predicted_clv = max(0, predicted_clv_raw)

    st.success(f"**Predicted Customer Lifetime Value (CLV):** **${predicted_clv:,.2f}**")
    st.info("This is an estimate of the total monetary value this customer will bring in the future period (approximately next 1.5 months based on training data).")


# --- Explanatory Graphics ---
st.header("Understanding the Model and Customer Value")
st.markdown("These visualizations help us understand the patterns in our customer data, **where your input customer fits in**, and how well our model performs.")

# Plot 1: Distribution of Actual CLV and highlight predicted CLV
st.subheader("1. Distribution of Customer Lifetime Value (CLV)")
st.write("This chart shows how customer lifetime values are distributed across our customer base (the training data).")
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(clv_data_clv, bins=50, kde=True, ax=ax, color='skyblue', label='All Customer CLVs (Training Data)')
ax.set_title('Distribution of Customer Lifetime Value')
ax.set_xlabel('CLV (Total Future Spend)')
ax.set_ylabel('Number of Customers')

clv_limit_hist = clv_data_clv.quantile(0.99)
ax.set_xlim(0, clv_limit_hist * 1.1)

if predicted_clv is not None:
    if predicted_clv <= ax.get_xlim()[1]:
        ax.axvline(predicted_clv, color='purple', linestyle='--', linewidth=2, label=f'Your Predicted CLV: ${predicted_clv:,.2f}')
    else:
        st.warning(f"Your predicted CLV (${predicted_clv:,.2f}) is outside the displayed range of the distribution plot (most customers are below ${ax.get_xlim()[1]:,.2f}).")
    ax.legend() # Add legend here
    st.write(f"Your entered customer's predicted CLV of **${predicted_clv:,.2f}** is marked on the distribution above. This shows you how their predicted value compares to the rest of the customer base.")

st.pyplot(fig)
st.write(f"*(Observation: Most customers have a CLV below ${clv_limit_hist:,.2f}. A long tail indicates that a small number of customers contribute significantly more value, but are beyond this specific chart's focus for clarity.)*")


# Plot 2: RFM vs. CLV Relationships with Input Highlight
st.subheader("2. How RFM Factors Influence CLV & Your Customer's Position")
st.write("These plots illustrate the relationship between Recency, Frequency, Monetary values and the historical CLV from our training data. Your specific input customer's position is marked with a **large red dot**.")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Recency vs CLV
sns.scatterplot(x='Recency', y='CLV', data=clv_data_features.assign(CLV=clv_data_clv), ax=axes[0], alpha=0.6, color='grey', label='Training Data Customers')
axes[0].set_title('Recency vs. CLV')
axes[0].set_xlabel('Recency (Days)')
axes[0].set_ylabel('CLV')
axes[0].set_ylim(bottom=0)
if predicted_clv is not None:
    axes[0].scatter(recency_input, predicted_clv, color='red', s=200, marker='o', edgecolor='black', zorder=5, label='Your Input Customer')
axes[0].legend()


# Frequency vs CLV
sns.scatterplot(x='Frequency', y='CLV', data=clv_data_features.assign(CLV=clv_data_clv), ax=axes[1], alpha=0.6, color='grey', label='Training Data Customers')
axes[1].set_title('Frequency vs. CLV')
axes[1].set_xlabel('Frequency (Purchases)')
axes[1].set_ylabel('CLV')
axes[1].set_ylim(bottom=0)
if predicted_clv is not None:
    axes[1].scatter(frequency_input, predicted_clv, color='red', s=200, marker='o', edgecolor='black', zorder=5, label='Your Input Customer')
axes[1].legend()

# Monetary vs CLV
sns.scatterplot(x='Monetary', y='CLV', data=clv_data_features.assign(CLV=clv_data_clv), ax=axes[2], alpha=0.6, color='grey', label='Training Data Customers')
axes[2].set_title('Monetary vs. CLV')
axes[2].set_xlabel('Monetary (Total Spend)')
axes[2].set_ylabel('CLV')
axes[2].set_ylim(bottom=0)
if predicted_clv is not None:
    axes[2].scatter(monetary_input, predicted_clv, color='red', s=200, marker='o', edgecolor='black', zorder=5, label='Your Input Customer')
axes[2].legend()

plt.tight_layout()
st.pyplot(fig)
st.write("*(Observation: You should see that lower Recency (more recent purchases), higher Frequency, and higher Monetary values generally correspond to higher CLV.)*")
st.write("The red dot highlights where your specified customer's RFM values (Recency, Frequency, Monetary) place them within the context of the historical data the model learned from. This helps you understand if your input customer is typical or an outlier compared to past customers.")


# Plot 3: Actual vs. Predicted CLV (Test Set) - Adjusted range and Legend
st.subheader("3. Model Performance: Actual vs. Predicted CLV (on unseen data)")
st.write("This plot compares the model's predicted CLV against the actual CLV for customers it hasn't seen during training. Points closer to the diagonal line mean more accurate predictions.")

if X_test_scaled is not None and y_test_actual is not None and y_test_predicted is not None:
    fig, ax = plt.subplots(figsize=(7, 7))
    # Scatter plot for actual vs predicted points
    sns.scatterplot(x=y_test_actual, y=y_test_predicted.flatten(), ax=ax, alpha=0.6, color='skyblue', label='Test Data Points')
    # Diagonal line
    ax.plot([y_test_actual.min(), y_test_actual.max()], [y_test_actual.min(), y_test_actual.max()], 'r--', lw=2, label='Perfect Prediction Line (Actual = Predicted)') # Added label here
    ax.set_title('Actual vs. Predicted CLV (Test Set)')
    ax.set_xlabel('Actual CLV')
    ax.set_ylabel('Predicted CLV')

    max_clv_val = max(y_test_actual.max(), y_test_predicted.max())
    clv_limit_scatter = y_test_actual.quantile(0.99)
    plot_max = clv_limit_scatter * 1.1

    ax.set_xlim(0, plot_max)
    ax.set_ylim(0, plot_max)
    ax.set_aspect('equal', adjustable='box')
    ax.legend() # Add legend here

    st.pyplot(fig)
    st.write(f"*(Observation: The closer the points are to the red dashed line, the better the model's accuracy. A wider spread indicates areas where the model could be improved. We've focused the view on CLV values up to approximately ${plot_max:,.2f} for better clarity.)*")
else:
    st.warning("Test set data for actual vs. predicted plot not available. Please ensure the training script saved 'X_test_for_app.pkl', 'y_test_for_app.pkl', and 'y_pred_for_app.pkl'.")

st.markdown("---")
st.write("This MVP demonstrates the power of neural networks in predicting customer value. This information can be used for targeted marketing and customer retention efforts.")

