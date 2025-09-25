import pandas as pd

def clean_data(df):
    """
    Cleans the input DataFrame by handling missing values.

    Args:
        df (pd.DataFrame): Raw DataFrame.

    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    # Fill missing 'referer' and 'useragent' with 'unknown'
    df['referer'].fillna('unknown', inplace=True)
    df['useragent'].fillna('unknown', inplace=True)
    df['logname'].fillna('-', inplace=True)

    
    return df

def parse_time(df):
    """
    Parses UNIX timestamp into readable datetime and extracts useful features.

    Args:
        df (pd.DataFrame): DataFrame with 'time' column.

    Returns:
        pd.DataFrame: DataFrame with new time-based features.
    """
    # Convert UNIX time to datetime
    df['datetime'] = pd.to_datetime(df['time'], unit='s')

    # Create time-based features
    df['hour'] = df['datetime'].dt.hour
    df['dayofweek'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    
    return df

def feature_engineering(df):
    """
    Creates additional features useful for anomaly detection.

    Args:
        df (pd.DataFrame): Cleaned DataFrame.

    Returns:
        pd.DataFrame: DataFrame with new engineered features.
    """
    # Length of the URL
    df['url_length'] = df['url'].apply(lambda x: len(str(x)))

    # Response class (2xx, 3xx, 4xx, 5xx)
    df['response_class'] = df['response'].apply(lambda x: int(x / 100))

    # File type flag: if URL points to a file (like .html, .gif, .jpg)
    df['is_file'] = df['url'].apply(lambda x: 1 if '.' in str(x).split('/')[-1] else 0)

    return df

def preprocess_pipeline(df):
    """
    Full preprocessing pipeline: clean -> parse time -> feature engineering.

    Args:
        df (pd.DataFrame): Raw DataFrame.

    Returns:
        pd.DataFrame: Preprocessed DataFrame ready for modeling.
    """
    df = clean_data(df)
    df = parse_time(df)
    df = feature_engineering(df)
    return df

if __name__ == "__main__":
    from data_loader import load_all_logs
    
    data_folder = "data/"
    df = load_all_logs(data_folder)
    
    preprocessed_df = preprocess_pipeline(df)
    print(preprocessed_df.head())
