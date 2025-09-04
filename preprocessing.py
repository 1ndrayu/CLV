import pandas as pd

                                            
                                                                                        
                                 
file_path = 'OnlineRetail.xlsx'

try:
                      
                                                          
    df = pd.read_excel(file_path)
    print("Dataset loaded successfully!")
    print(f"Initial shape: {df.shape}")
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    print("\nColumn information:")
    df.info()

                                   

                                            
                                                                                 
    df.dropna(subset=['CustomerID'], inplace=True)
    print(f"\nShape after dropping rows with missing CustomerID: {df.shape}")

                                                                                     
    df['CustomerID'] = df['CustomerID'].astype(int)

                                                                
                                                           
    df = df[df['Quantity'] > 0]
    print(f"Shape after removing rows with non-positive Quantity: {df.shape}")

                                                
                                        
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    print("\n'InvoiceDate' column converted to datetime.")

                                                              
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    print("\n'TotalPrice' column added.")

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
    print("Please make sure the 'Online Retail.xlsx' file is in the correct directory.")
except Exception as e:
    print(f"An error occurred: {e}")