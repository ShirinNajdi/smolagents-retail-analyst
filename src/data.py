import pandas as pd


def load_data(features_path: str, sales_path: str, stores_path: str) -> pd.DataFrame:
    """
    Load the features, sales, and stores data from CSV files.

    Args:
        features_path (str): Path to the features CSV file.
        sales_path (str): Path to the sales CSV file.
        stores_path (str): Path to the stores CSV file.

    Returns:
        pd.DataFrame: A DataFrame containing the merged data from features, sales, and stores.
    """
    features = pd.read_csv(features_path)
    sales = pd.read_csv(sales_path)
    stores = pd.read_csv(stores_path)

    features['Date'] = pd.to_datetime(features['Date'], format='%d/%m/%Y')
    sales['Date'] = pd.to_datetime(sales['Date'], format='%d/%m/%Y')

    data = sales.merge(features, how='left', on=['Store', 'Date', 'IsHoliday']).merge(
        stores, how='left', on='Store'
    )

    return data
