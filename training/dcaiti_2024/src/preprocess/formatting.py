import os
import random
from tkinter import messagebox
from typing import List, Tuple

import numpy as np
import pandas as pd
from keras.utils import to_categorical


def apply_sliding_window(df, window_size, balance, random_seed=0):
    """
    Apply sliding window technique to the input dataframe.

    Args:
    df (pd.DataFrame): Input dataframe.
    window_size (int): Size of the sliding window.
    balance (bool): Whether to balance the data after windowing.
    random_seed (integer): fixes the randomness at a certain seed.

    Returns:
    pd.DataFrame: Processed dataframe with sliding windows applied.
    """
    # Group the data by TrialNumber
    grouped = df.groupby('TrialNumber')

    # Initialize an empty list to store the processed data
    processed_data = []

    # Initialize a global window counter
    global_window_counter = 1

    # Iterate over each group (TrialNumber)
    for trial_number, group in grouped:
        # Iterate over the group data using a sliding window
        for i in range(len(group) - window_size + 1):
            window = group.iloc[i:i+window_size].copy()

            
            # Add the window number to the window
            window.loc[:, 'NumWindow'] = global_window_counter

            # Ensure TrialNumber is included (not necessary because it's already included)
            window.loc[:, 'TrialNumber'] = trial_number
            
            # Append the window to the processed data list
            processed_data.append(window)

            # Increment the global window counter
            global_window_counter += 1

    # Shuffle the order of the windows
    random.seed(random_seed)
    random.shuffle(processed_data)

    # Concatenate the processed data into a new DataFrame
    result = pd.concat(processed_data, ignore_index=True)
    
    if balance:
        result = balance_data_by_window(result,random_seed)
    
    return result[['x_acc', 'y_acc', 'z_acc', 'abs_acc', 'x_gyr', 'y_gyr', 'z_gyr', 'abs_gyr', 'x_mag', 'y_mag', 'z_mag', 'abs_mag', "TrialNumber", "Label", "NumWindow"]]  #group SoSe24: result[["AbsMagnetometer", "TrialNumber", "Label", "NumWindow"]]


def balance_data_by_window(df,random_seed=0):
    """
    Balance the data by equalizing the number of windows for each label.

    Args:
    df (pd.DataFrame): Input dataframe.

    Returns:
    pd.DataFrame: Balanced dataframe.
    """
    # Apply the random seed
    np.random.seed(random_seed)

    # Count the number of windows for each label
    label_counts = df.groupby('Label')['NumWindow'].nunique()

    # Find the label with the least number of windows
    min_label = label_counts.idxmin()
    min_count = label_counts[min_label]

    # Initialize the list of windows to delete
    windows_to_delete = []

    # Determine windows to delete for each label
    for label in label_counts.index:
        if label != min_label:
            # Get the windows for this label
            label_windows = df[df['Label'] == label]['NumWindow'].unique()

            # Calculate how many windows to delete
            windows_to_remove = len(label_windows) - min_count

            # Randomly select windows to delete
            windows_selected = np.random.choice(
                label_windows, size=windows_to_remove, replace=False)

            # Add these windows to the list of windows to delete
            windows_to_delete.extend(windows_selected)

    # Delete the excess windows from the dataframe
    df_balanced = df[~df['NumWindow'].isin(windows_to_delete)]

    return df_balanced


def get_absolute_magnetometer(data): # --> not used anymore by group WiSe24/25 (to delete if wished)
    """
    Calculate the absolute magnetometer value from X, Y, Z components.

    Args:
    data (pd.DataFrame): Input dataframe with X, Y, Z magnetometer components.

    Returns:
    pd.DataFrame: Dataframe with absolute magnetometer values.
    """
    data["AbsMagnetometer"] = np.sqrt(
        data["X"]**2 + data["Y"]**2 + data["Z"]**2)
    return data[['Time', "AbsMagnetometer", "TrialNumber", "Label"]]


def get_train_val_ids(data, train_split_size, random_seed=0):
    """
    Split the data into training and validation sets based on trial numbers.

    Args:
    data (pd.DataFrame): Input dataframe.
    train_split_size (float): Proportion of data to use for training.
    random_seed (integer): fixes the randomness at a certain seed.

    Returns:
    Tuple[np.ndarray, np.ndarray]: Arrays of trial IDs for training and validation.
    """
    np.random.seed(random_seed)
    unique_trials = data["TrialNumber"].unique()
    np.random.shuffle(unique_trials)
    cut = int(train_split_size * len(unique_trials))
    train_ids = unique_trials[:cut]
    val_ids = unique_trials[cut:]
    return train_ids, val_ids


def get_train_val_test_split(train_val_path, test_path, split_size, random_seed=0):
    """
    Split the data into training, validation, and test sets.

    Args:
    train_val_path (str): Path to the training/validation CSV file.
    test_path (str): Path to the test CSV file.
    split_size (float): Proportion of train_val data to use for training.
    random_seed (integer): fixes the randomness at a certain seed.

    Returns:
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Training, validation, and test dataframes.
    """
    train_val_data = pd.read_csv(train_val_path)
    #group SoSe24: train_val_data_abs = get_absolute_magnetometer(train_val_data)

    train_ids, val_ids = get_train_val_ids(train_val_data, split_size, random_seed) #group SoSe24: get_train_val_ids(train_val_data_abs, split_size)
    
    mask1 = train_val_data['TrialNumber'].isin(train_ids) #bool  #group SoSe24: train_val_data --> train_val_data_abs
    mask2 = train_val_data['TrialNumber'].isin(val_ids) #bool   #group SoSe24: train_val_data --> train_val_data_abs
    
    # Use the trials from the split
    train_data = train_val_data[mask1] #train_val_data_abs[mask1]
    
    val_data = train_val_data[mask2] #train_val_data_abs[mask2]
    
    test_data = pd.read_csv(test_path)

    #group SoSe24: test_data_abs = get_absolute_magnetometer(test_data)

    return train_data, val_data, test_data #group SoSe24: return train_data, val_data, test_data_abs


def combine_csv_files(file_paths: List[str], output_filename: str) -> pd.DataFrame:
    """
    Combine multiple CSV files into a single CSV file.

    Args:
    file_paths (List[str]): List of paths to CSV files to combine.
    output_filename (str): Path to save the combined CSV file.

    Returns:
    pd.DataFrame: Combined dataframe.
    """
    dataframes = []
    last_trial_number = 0

    for filepath in file_paths:
        df = pd.read_csv(filepath)

        # Ensure column names are correct --> commented for WiSe24/25: no need for this block
        #df = df.rename(columns={
        #    'time': 'Time',
        #    'x': 'X',
        #    'y': 'Y',
        #    'z': 'Z'
        #})

        # Select only the required columns
        df = df[['time', 'x_acc', 'y_acc', 'z_acc', 'abs_acc', 'x_gyr', 'y_gyr', 'z_gyr', 'abs_gyr', 'x_mag', 'y_mag', 'z_mag', 'abs_mag', 'TrialNumber', 'Label']] # group SoSe24: df = df[['Time', 'X', 'Y', 'Z', 'TrialNumber', 'Label']]

        # Get the maximum TrialNumber in the current dataframe
        max_trial_number = df['TrialNumber'].max()

        # Update the TrialNumber by adding the last_trial_number (each consecutive file added to train_val or test dataset has a +1 TrialNumber)
        df['TrialNumber'] += last_trial_number

        # Update the last_trial_number for the next file
        last_trial_number += max_trial_number

        # Append the dataframe to the list
        dataframes.append(df)

    # Concatenate all dataframes in the list
    concatenated_df = pd.concat(dataframes, ignore_index=True)

    # Save the concatenated dataframe to a new CSV file
    concatenated_df.to_csv(output_filename, index=False)

    print(f"Combined CSV file saved as {output_filename}")
    return concatenated_df


def preprocess_windows(data: pd.DataFrame, one_hot_encoding: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Preprocess the data by grouping it into windows and extracting features and labels.

    Args:
        data (pd.DataFrame): The input data with sliding windows applied.
        one_hot_encoding (bool): Whether to apply one-hot encoding to labels. Defaults to False.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Arrays of features, labels, and trial numbers.
    """
    # Use vectorized operations instead of apply
    window_indices = data.groupby('NumWindow').indices
    
    # Extract features (AbsMagnetometer)
    #X = data['x_acc'].to_numpy() #data['AbsMagnetometer'].to_numpy()   previous group
    
    X_acc = data['abs_acc'].to_numpy()
    X_gyr = data['abs_gyr'].to_numpy()
    X_mag = data['abs_mag'].to_numpy()

    #X = np.array([X[indices] for indices in window_indices.values()]) this is to be used if our final X_train would only be 2D and not 3D
    X = np.array([np.stack((X_acc[indices], X_gyr[indices], X_mag[indices]), axis=-1) 
                  for indices in window_indices.values()])
    
    # As of group WiSe24/25 this should not be needed:
    X = X.reshape((X.shape[0], X.shape[1], 3)) #group SoSe24: X = X.reshape((X.shape[0], X.shape[1], 1))

    # Extract labels
    y = data.groupby('NumWindow')['Label'].first().to_numpy()
    
    if one_hot_encoding:
        y = to_categorical(y) # Label "0" as integer becomes "1." as float
    else:
        y = y.reshape(-1, 1)
    
    # Extract trial numbers
    trial_numbers = data.groupby('NumWindow')['TrialNumber'].first().to_numpy()

    return X, y, trial_numbers


def calculate_measurement_time(df, sample_frequency):
    """
    Calculate the measurement time from a dataframe using sample count and sample frequency.

    Args:
        df (pd.DataFrame): Input dataframe with rows corresponding to samples.
        sample_frequency (float): Sampling frequency in Hz (samples per second).

    Returns:
        float: Total measurement time in minutes.
    """
    
    num_samples = len(df) # Number of samples in the dataframe
    total_time_seconds = num_samples / sample_frequency # Calculate total time in seconds 
    total_time_minutes = total_time_seconds / 60 # Convert to minutes
    return total_time_minutes


def format_data(train_val_file: str, test_file: str, window_size: int, split: float) -> None:
    """
    Format the data for training, validation, and testing.

    Args:
    train_val_file (str): Path to the training/validation CSV file.
    test_file (str): Path to the test CSV file.
    window_size (int): Size of the sliding window.
    split (float): Proportion of train_val data to use for training.
    """
    # Fix a random seed number to fix the randomness
    random_seed=0
    
    # Split data into train, val and test
    train_set, val_set, test_set = get_train_val_test_split(
        train_val_file, test_file, split, random_seed)
    
    # Apply sliding window
    train_windows = apply_sliding_window(train_set, window_size, balance=True, random_seed=random_seed)
    val_windows = apply_sliding_window(val_set, window_size, balance=True, random_seed=random_seed)
    test_windows = apply_sliding_window(test_set, window_size, balance=False, random_seed=random_seed)

    # Preprocess windows
    one_hot_encoding = False # idea started by group SoSe24 but omitted with group WiSe24/25
    X_train, y_train, train_trial_numbers = preprocess_windows(train_windows, one_hot_encoding)
    X_val, y_val, val_trial_numbers = preprocess_windows(val_windows, one_hot_encoding)
    X_test, y_test, test_trial_numbers = preprocess_windows(test_windows, one_hot_encoding)
    
    if one_hot_encoding:
        # Turn y-arrays binary (new shape: (num_samples, 1))
        y_train = np.argmax(y_train, axis=1).reshape(-1, 1)
        y_val = np.argmax(y_val, axis=1).reshape(-1, 1)
        y_test = np.argmax(y_test, axis=1).reshape(-1, 1)
    
    formatted_data_dir = 'dcaiti_2024/data/formatted'
    os.makedirs(formatted_data_dir, exist_ok=True)

    # Save the preprocessed data as numpy binary files
    np.save(os.path.join(formatted_data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(formatted_data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(formatted_data_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(formatted_data_dir, 'y_val.npy'), y_val)
    np.save(os.path.join(formatted_data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(formatted_data_dir, 'y_test.npy'), y_test)

    print("Success!")
    print("Shape of Training-Set: ", X_train.shape)
    print("Shape of Validation-Set: ", X_val.shape)
    print("Shape of Test-Set: ", X_test.shape)
    
    # Calculate original measurement times
    sample_frequency = 100
    
    train_time_original = calculate_measurement_time(train_set, sample_frequency)
    val_time_original = calculate_measurement_time(val_set, sample_frequency)
    test_time_original = calculate_measurement_time(test_set, sample_frequency)
    
    # To Do with a better balancing method, that does the balancing before making the windows so that the lost time can be measured:
    # Calculate balanced measurement times
    # Calculate time lost due to balancing

    # Define results directory
    results_dir = f"results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save data shapes and measurement times to a file
    summary_file = os.path.join(results_dir, 'data_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("Data Formatting Summary\n")
        f.write("=======================\n\n")
        f.write(f"Training Data (X_train) Shape: {X_train.shape}\n")
        f.write(f"Validation Data (X_val) Shape: {X_val.shape}\n")
        f.write(f"Testing Data (X_test) Shape: {X_test.shape}\n\n")
        f.write(f"Original Measurement Time (minutes):\n")
        f.write(f"  Training: {train_time_original:.2f}\n")
        f.write(f"  Validation: {val_time_original:.2f}\n")
        f.write(f"  Testing: {test_time_original:.2f}\n\n")

    print("\nData formatting completed successfully!")
    print(f"Formatted data saved in: {formatted_data_dir}")
