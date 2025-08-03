import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization
from tensorflow.keras.layers import MultiHeadAttention, Embedding, GlobalAveragePooling1D
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
import joblib

# --- Step 1: Load the Prepared Data ---
try:
    X_scaled = np.load('X_scaled_transformer.npy')
    y = np.load('y_transformer.npy')
    scaler = joblib.load('transformer_scaler.pkl')
    print("Sequential data loaded successfully!")
except Exception as e:
    print(f"Error loading data files: {e}")
    exit()

# --- Step 2: Define Model Hyperparameters ---
num_features = X_scaled.shape[2]
sequence_length = X_scaled.shape[1]
embed_dim = 64
num_heads = 4
ff_dim = 64
num_transformer_blocks = 2
dropout_rate = 0.1

# --- Step 3: Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# --- Step 4: Building the Transformer Model ---

# A helper function for the Transformer block
def transformer_block(x):
    attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(x, x)
    attention_output = Dropout(dropout_rate)(attention_output)
    attention_output = LayerNormalization(epsilon=1e-6)(x + attention_output)

    ff_output = Dense(ff_dim, activation='relu')(attention_output)
    ff_output = Dense(embed_dim)(ff_output)
    ff_output = Dropout(dropout_rate)(ff_output)
    transformer_output = LayerNormalization(epsilon=1e-6)(attention_output + ff_output)

    return transformer_output

# Positional Embedding layer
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

# Model Architecture
inputs = Input(shape=(sequence_length, num_features))
x = PositionalEmbedding(sequence_length, embed_dim)(inputs)

for _ in range(num_transformer_blocks):
    x = transformer_block(x)

x = GlobalAveragePooling1D()(x)
outputs = Dense(1)(x)

model = Model(inputs=inputs, outputs=outputs)

# --- Step 5: Compile and Train the Model ---
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1, verbose=1)

# --- Step 6: Evaluate the Model ---
loss, mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\nModel Evaluation on Test Set:")
print(f"Mean Squared Error (MSE): {loss:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")

# --- Step 7: Save the Trained Weights and Scaler ---
# We are saving weights instead of the full model
model.save_weights('clv_transformer.weights.h5')
joblib.dump(scaler, 'clv_transformer_scaler.pkl')

print("\nTransformer model weights saved as 'clv_transformer_weights.h5'")
print("Scaler saved as 'clv_transformer_scaler.pkl'")

# --- Save the test data for the app's visualization ---
np.save('X_test_transformer.npy', X_test)
np.save('y_test_transformer.npy', y_test)