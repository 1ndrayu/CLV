# CLV

**CLV** is a Python project providing tools and machine learning models for predicting Customer Lifetime Value (CLV) based on customer transaction data. It helps businesses and analysts estimate the future monetary value of individual customers, using either traditional RFM (Recency, Frequency, Monetary) features or more advanced sequence modeling (via a Transformer neural network).

## Project Description and Recommended Usage

This project is designed for two typical use cases:

1. **Quick CLV Estimation via RFM Features**  
   The `app.py` module provides a simple interface to predict a customer's future value based on three inputs:
   - **Recency**: Days since last purchase
   - **Frequency**: Number of unique purchases
   - **Monetary**: Total spend to date  
   You can use the Streamlit app or the `predict_clv` function to estimate how much a customer is likely to spend in the next period (about 1.5 months, as per the training data).  
   This is ideal for fast, interpretable CLV estimation suitable for segmentation, marketing, and retention analysis.

2. **Advanced CLV Prediction Using Transaction Sequences**  
   The `trns_app.py` module implements a Transformer-based model, which leverages the detailed sequence of a customer’s recent transactions (amount, quantity, timing, etc.) for more accurate CLV prediction.  
   - Input a sequence of recent transactions for a customer.
   - The model uses up to the last N transactions (configurable) to predict future CLV.  
   This is recommended for scenarios where you have rich transaction history and want to capture repeat purchase patterns beyond standard RFM analysis.

Both apps provide visualizations:
- Distribution of actual and predicted CLV across your customer base.
- How your input customer compares to others.
- Relationships between behavioral features and CLV.

**Recommended Usage Steps:**
- Use the RFM-based predictor for quick, business-friendly scoring.
- Use the Transformer-based app for deep-dive analysis, especially if you have detailed transactional data.
- Visualize and compare customer value distributions to identify high-potential segments.
- Integrate the prediction functions into your existing analytics pipeline for batch or real-time CLV estimation.

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/1ndrayu/CLV.git
   cd CLV
   ```

2. **Set up your environment:**
   - Ensure you have Python 3.7+ installed.
   - (Optional but recommended) Create a virtual environment:
     ```bash
     python -m venv venv
     source venv/bin/activate  # On Windows use `venv\Scripts\activate`
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   > If there is no `requirements.txt`, check the code for required libraries (e.g., pandas, numpy, scikit-learn, TensorFlow, joblib, Streamlit).

4. **Run the Streamlit apps:**
   - For RFM-based CLV prediction:
     ```bash
     streamlit run app.py
     ```
   - For Transformer-based sequence CLV prediction:
     ```bash
     streamlit run trns_app.py
     ```

5. **Custom Usage (Python API):**
   - See `test.py` for examples of calling `predict_clv(recency, frequency, monetary)` directly.
   - You can import the prediction functions into your own Python scripts for batch processing.

## Documentation

- Check the docstrings in each Python file for parameter and return value details.
- See the explanatory comments in `test.py`, `app.py`, and `trns_app.py` for usage examples.
- Visualizations in the Streamlit apps help interpret the predictions and model behavior.

## Contributing

Contributions are welcome! Please fork the repository and submit a pull request. For questions, open an issue.

## License

No license has been specified. Please contact the repository owner for license information.

## Contact

- GitHub: [1ndrayu](https://github.com/1ndrayu)

---

*This README was generated based on the repository’s code and usage patterns. For detailed information, please explore the codebase and Streamlit apps.*
