import pandas as pd

# Define the path to your downloaded dataset
# Make sure to place the 'Online Retail.xlsx' file in the same directory as your script,
# or provide the full path to it.
file_path = 'OnlineRetail.xlsx'

try:
    # Load the dataset
    # The UCI dataset is typically an .xlsx file, not .csv
    df = pd.read_excel(file_path)
    print("Dataset loaded successfully!")
    print(f"Initial shape: {df.shape}")
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    print("\nColumn information:")
    df.info()

    # --- Initial Data Cleaning ---

    # 1. Remove rows with missing CustomerID
    # CustomerID is crucial for identifying unique customers and calculating CLV.
    df.dropna(subset=['CustomerID'], inplace=True)
    print(f"\nShape after dropping rows with missing CustomerID: {df.shape}")

    # 2. Convert CustomerID to integer type (as it's often read as float due to NaNs)
    df['CustomerID'] = df['CustomerID'].astype(int)

    # 3. Handle negative Quantity values (returns/cancellations)
    # For CLV, we typically focus on positive transactions.
    df = df[df['Quantity'] > 0]
    print(f"Shape after removing rows with non-positive Quantity: {df.shape}")

    # 4. Convert InvoiceDate to datetime objects
    # Essential for calculating Recency.
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    print("\n'InvoiceDate' column converted to datetime.")

    # 5. Calculate 'TotalPrice' for each transaction line item
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    print("\n'TotalPrice' column added.")

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
    print("Please make sure the 'Online Retail.xlsx' file is in the correct directory.")
except Exception as e:
    print(f"An error occurred: {e}")