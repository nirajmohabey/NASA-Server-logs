import pandas as pd
import os

def load_log_file(filepath):
    """
    Loads a single log file into a pandas DataFrame.

    Args:
        filepath (str): Path to the log file (TSV format).

    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    # Add encoding fallback here
    df = pd.read_csv(filepath, sep='\t', engine='python', encoding='latin1')

    print(f"Loaded {filepath} with shape {df.shape}")
    return df

def load_all_logs(data_folder):
    """
    Loads all log files from a given folder into a single concatenated DataFrame.

    Args:
        data_folder (str): Path to the data folder.

    Returns:
        pd.DataFrame: Combined DataFrame from all log files.
    """
    if not os.path.exists(data_folder):
        raise FileNotFoundError(f"Data folder not found: {data_folder}")

    all_logs = []
    for filename in os.listdir(data_folder):
        if filename.endswith('.tsv'):
            file_path = os.path.join(data_folder, filename)
            df = load_log_file(file_path)
            all_logs.append(df)

    if not all_logs:
        raise ValueError(f"No TSV files found in {data_folder}")

    combined_df = pd.concat(all_logs, ignore_index=True)
    print(f"Combined dataset shape: {combined_df.shape}")
    return combined_df

if __name__ == "__main__":
    data_folder = "data/"
    df = load_all_logs(data_folder)
    print(df.head())