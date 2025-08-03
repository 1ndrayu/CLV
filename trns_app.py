import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization
from tensorflow.keras.layers import MultiHeadAttention, Embedding, GlobalAveragePooling1D
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Define custom layers and model architecture in the app file
class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, sequence_length, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.embed_dim = embed_dim
        self.position_embedding = Embedding(input_dim=sequence_length, output_dim=embed_dim)
        self.projection_layer = Dense(self.embed_dim)

    def call(self, inputs):
        embeddings = self.projection_layer(inputs)
        positions = tf.range(start=0, limit=self.sequence_length, delta=1)
        positions = self.position_embedding(positions)
        return embeddings + positions

    def get_config(self):
        config = super().get_config()
        config.update({
            "sequence_length": self.sequence_length,
            "embed_dim": self.embed_dim,
        })
        return config

def transformer_block(x, embed_dim, num_heads, ff_dim, dropout_rate):
    attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(x, x)
    attention_output = Dropout(dropout_rate)(attention_output)
    attention_output = LayerNormalization(epsilon=1e-6)(x + attention_output)
    
    ff_output = Dense(ff_dim, activation='relu')(attention_output)
    ff_output = Dense(embed_dim)(ff_output)
    ff_output = Dropout(dropout_rate)(ff_output)
    transformer_output = LayerNormalization(epsilon=1e-6)(attention_output + ff_output)

    return transformer_output

def build_transformer_model(sequence_length, num_features, embed_dim, num_heads, ff_dim, num_transformer_blocks, dropout_rate):
    inputs = Input(shape=(sequence_length, num_features))
    x = PositionalEmbedding(sequence_length, embed_dim)(inputs)
    
    for _ in range(num_transformer_blocks):
        x = transformer_block(x, embed_dim, num_heads, ff_dim, dropout_rate)
    
    # Corrected the typo here
    x = GlobalAveragePooling1D()(x)
    outputs = Dense(1)(x)
    
    return Model(inputs=inputs, outputs=outputs)

# Define the sequence length and features to match the training data
MAX_SEQUENCE_LENGTH = 20
SEQUENCE_FEATURES = ['TotalPrice', 'Quantity', 'DayOfWeek', 'Month', 'time_since_last_purchase']

# Model hyperparameters must match the training script
embed_dim = 64
num_heads = 4
ff_dim = 64
num_transformer_blocks = 2
dropout_rate = 0.1

@st.cache_resource
def load_resources():
    try:
        num_features_app = len(SEQUENCE_FEATURES)
        model = build_transformer_model(MAX_SEQUENCE_LENGTH, num_features_app, embed_dim, num_heads, ff_dim, num_transformer_blocks, dropout_rate)
        
        model.load_weights('clv_transformer.weights.h5')
        
        scaler = joblib.load('clv_transformer_scaler.pkl')
        clv_data_full = pd.read_csv('clv_dataset_for_app.csv')

        clv_data_clv = clv_data_full['CLV']

        X_test_loaded = np.load('X_test_transformer.npy')
        y_test_loaded = np.load('y_test_transformer.npy')

        y_pred_loaded = model.predict(X_test_loaded)

        return model, scaler, clv_data_full, clv_data_clv, X_test_loaded, y_test_loaded, y_pred_loaded
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        st.error("Please ensure all required files are in the same directory.")
        return None, None, None, None, None, None, None

model, scaler, clv_data_full, clv_data_clv, X_test_scaled, y_test_actual, y_test_predicted = load_resources()

# --- (The rest of the app code follows below...) ---

st.title("Customer Lifetime Value (CLV) Predictor MVP - Transformer Model")
st.write("Using a Transformer model to estimate future customer value based on a sequence of recent transactions.")

if model is None or scaler is None or clv_data_full is None:
    st.stop()

# --- Prediction Interface ---
st.header("Predict CLV for a New Customer")
st.write(f"Input a sequence of recent transactions for a customer. The model uses the last {MAX_SEQUENCE_LENGTH} transactions to make its prediction.")

num_transactions = st.slider("Number of recent transactions to input:", 1, MAX_SEQUENCE_LENGTH, 5)

transaction_data = []
for i in range(num_transactions):
    st.subheader(f"Transaction {i + 1}")
    monetary_value = st.number_input(f"Monetary Value for transaction {i + 1}:", min_value=0.0, value=50.0, key=f"monetary_{i}")
    quantity = st.number_input(f"Quantity for transaction {i + 1}:", min_value=1, value=1, key=f"quantity_{i}")
    day_of_week = st.number_input(f"Day of Week (0=Mon, 6=Sun) for transaction {i + 1}:", min_value=0, max_value=6, value=0, key=f"dow_{i}")
    month = st.number_input(f"Month (1=Jan, 12=Dec) for transaction {i + 1}:", min_value=1, max_value=12, value=1, key=f"month_{i}")
    time_since = st.number_input(f"Time since previous purchase (in days) for transaction {i + 1}:", min_value=0.0, value=7.0, key=f"time_since_{i}")
    
    transaction_data.append([monetary_value, quantity, day_of_week, month, time_since])
    
    if i == 0:
        if time_since != 0:
            st.warning("The time since the first purchase should be 0.")

predicted_clv = None
if st.button("Predict CLV"):
    if not transaction_data or all(t[0] == 0 for t in transaction_data):
        st.warning("Please input at least one transaction with a monetary value greater than zero.")
    else:
        customer_sequence = np.array(transaction_data)
        padded_sequence = pad_sequences([customer_sequence], maxlen=MAX_SEQUENCE_LENGTH, dtype='float32', padding='pre', truncating='pre')[0]
        
        padded_sequence_scaled = scaler.transform(padded_sequence)
        
        model_input = padded_sequence_scaled.reshape(1, MAX_SEQUENCE_LENGTH, len(SEQUENCE_FEATURES))
        
        predicted_clv_raw = model.predict(model_input)[0][0]
        predicted_clv = max(0, predicted_clv_raw)

        st.success(f"**Predicted Customer Lifetime Value (CLV):** **${predicted_clv:,.2f}**")
        st.info("This is an estimate of the total monetary value this customer will bring in the future period (approximately next 1.5 months based on training data).")


# --- Explanatory Graphics ---
st.header("Understanding the Model and Customer Value")
st.markdown("These visualizations help us understand the patterns in our customer data and how our model performs.")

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
    ax.legend()
    st.write(f"Your entered customer's predicted CLV of **${predicted_clv:,.2f}** is marked on the distribution above. This shows you how their predicted value compares to the rest of the customer base.")

st.pyplot(fig)
st.write(f"*(Observation: Most customers have a CLV below ${clv_limit_hist:,.2f}. A long tail indicates that a small number of customers contribute significantly more value, but are beyond this specific chart's focus for clarity.)*")


# Plot 2: New graphs for new features
st.subheader("2. How New Features Correlate with Historical CLV")
st.write("These plots show the relationship between the new features our Transformer model is using and the historical CLV from our dataset. This helps us understand what trends the model is learning.")

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
axes = axes.flatten()

# TotalPrice vs CLV (continuous)
sns.scatterplot(x=clv_data_full['Monetary'], y=clv_data_full['CLV'], ax=axes[0], alpha=0.6, label='All Customers')
axes[0].set_title('Total Historical Spend (Monetary) vs. CLV')
axes[0].set_xlabel('Total Historical Spend')
axes[0].set_ylabel('Future CLV')
axes[0].set_ylim(bottom=0)
axes[0].legend()

# Quantity vs CLV (continuous)
# Note: 'Monetary' in this context is total spend from the RFM calculation, not transaction price. The new feature is 'TotalPrice'. I'll rename this graph accordingly.
sns.scatterplot(x=clv_data_full['Frequency'], y=clv_data_full['CLV'], ax=axes[1], alpha=0.6, label='All Customers')
axes[1].set_title('Purchase Frequency vs. CLV')
axes[1].set_xlabel('Purchase Frequency')
axes[1].set_ylabel('Future CLV')
axes[1].set_ylim(bottom=0)
axes[1].legend()

# Day of Week vs CLV (categorical)
sns.boxplot(x=clv_data_full['DayOfWeek'], y=clv_data_full['CLV'], ax=axes[2])
axes[2].set_title('Day of Week vs. CLV')
axes[2].set_xlabel('Day of Week (0=Mon, 6=Sun)')
axes[2].set_ylabel('Future CLV')
axes[2].set_ylim(bottom=0)
axes[2].set_xticks(ticks=range(7), labels=['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])

# Month vs CLV (categorical)
sns.boxplot(x=clv_data_full['Month'], y=clv_data_full['CLV'], ax=axes[3])
axes[3].set_title('Month vs. CLV')
axes[3].set_xlabel('Month')
axes[3].set_ylabel('Future CLV')
axes[3].set_ylim(bottom=0)


plt.tight_layout()
st.pyplot(fig)
st.write("*(Observation: These graphs help reveal patterns the model uses. For example, a box plot for Day of Week might show that customers who buy on certain days have a higher median CLV.)*")


# Plot 3: Actual vs. Predicted CLV (Test Set)
st.subheader("3. Model Performance: Actual vs. Predicted CLV (on unseen data)")
st.write("This plot compares the model's predicted CLV against the actual CLV for customers it hasn't seen during training. Points closer to the diagonal line mean more accurate predictions.")

if X_test_scaled is not None and y_test_actual is not None and y_test_predicted is not None:
    fig, ax = plt.subplots(figsize=(7, 7))
    sns.scatterplot(x=y_test_actual.flatten(), y=y_test_predicted.flatten(), ax=ax, alpha=0.6, color='skyblue', label='Test Data Points')
    
    y_min, y_max = np.min(y_test_actual), np.max(y_test_actual)
    ax.plot([y_min, y_max], [y_min, y_max], 'r--', lw=2, label='Perfect Prediction Line (Actual = Predicted)')

    ax.set_title('Actual vs. Predicted CLV (Test Set)')
    ax.set_xlabel('Actual CLV')
    ax.set_ylabel('Predicted CLV')
    
    clv_limit_scatter = np.quantile(y_test_actual, 0.99)
    plot_max = clv_limit_scatter * 1.1

    ax.set_xlim(0, plot_max)
    ax.set_ylim(0, plot_max)
    ax.set_aspect('equal', adjustable='box')
    ax.legend()

    st.pyplot(fig)
    st.write(f"*(Observation: The closer the points are to the red dashed line, the better the model's accuracy. A wider spread indicates areas where the model could be improved. We've focused the view on CLV values up to approximately ${plot_max:,.2f} for better clarity.)*")
else:
    st.warning("Test set data for actual vs. predicted plot not available. Please ensure the training script saved 'X_test_transformer.npy' and 'y_test_transformer.npy'.")

st.markdown("---")
st.write("This MVP demonstrates the power of neural networks in predicting customer value. This information can be used for targeted marketing and customer retention efforts.")