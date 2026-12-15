import csv
import math
import os
from collections import deque
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pdb


def process_sensor_files(directory: str, output_file: str, label: int) -> Tuple[List[float], List[float]]:
    """
    Process magnetometer, accelerometer and gyroscope files and label the data.

    This function reads the sensor CSV files, processes the data, and writes a new CSV file
    with labeled data. It also calculates absolute values for all three sensors.

    Args:
    directory (str): Path to the directory containing the sensor files.
    output_file (str): Path to save the processed and labeled file.
    label (int): Label to assign to the data.

    Returns:
    Tuple[List[float], List[float]]: Lists of times and absolute sensor values.
    """
    magneto_file = os.path.join(directory, "Magnetometer.csv")
    accel_file = os.path.join(directory, "Accelerometer.csv")
    gyro_file = os.path.join(directory, "Gyroscope.csv")

    # Check if all the necessary sensor files exist
    for file in [magneto_file, accel_file, gyro_file]:
        if not os.path.exists(file):
            print(f"Missing sensor file: {file} in {directory}")
            return [], []

    # Read CSV files into DataFrames
    magneto_df = pd.read_csv(magneto_file)
    accel_df = pd.read_csv(accel_file)
    gyro_df = pd.read_csv(gyro_file)

    # Convert time columns to datetime
    magneto_df['time'] = pd.to_datetime(magneto_df['time'])
    accel_df['time'] = pd.to_datetime(accel_df['time'])
    gyro_df['time'] = pd.to_datetime(gyro_df['time'])

    # Set time as the index for each DataFrame
    magneto_df.set_index('time', inplace=True)
    accel_df.set_index('time', inplace=True)
    gyro_df.set_index('time', inplace=True)

    # Merge the dataframes, aligning by the nearest time
    merged_df = pd.merge_asof(accel_df.sort_index(), gyro_df.sort_index(), left_index=True, right_index=True, direction='nearest', suffixes=('_acc', '_gyr'))
    merged_df = pd.merge_asof(merged_df.sort_index(), magneto_df.sort_index(), left_index=True, right_index=True, direction='nearest', suffixes=('', '_mag')) # doesn't work because for some reason it expects that merged_df should have the exact same column names as magneto_df before adding the suffixes.
    
    # Rename the columns that should have had '_mag' as a suffix
    columns_to_rename = ['seconds_elapsed', 'z', 'y', 'x']  # Add the actual column names here
    merged_df.rename(columns={col: col + '_mag' for col in columns_to_rename}, inplace=True)
    #pdb.set_trace()    

    # Compute the absolute value for each sensor
    merged_df['abs_acc'] = (merged_df['x_acc']**2 + merged_df['y_acc']**2 + merged_df['z_acc']**2)**0.5
    merged_df['abs_gyr'] = (merged_df['x_gyr']**2 + merged_df['y_gyr']**2 + merged_df['z_gyr']**2)**0.5
    merged_df['abs_mag'] = (merged_df['x_mag']**2 + merged_df['y_mag']**2 + merged_df['z_mag']**2)**0.5

    # Calculate elapsed time relative to the first timestamp
    merged_df['Elapsed_Time'] = (merged_df.index - merged_df.index[0]).total_seconds()

    # Add labels and trial number
    merged_df['TrialNumber'] = 1 # Each measurement gets a unique TrialNumber
    merged_df['Label'] = label

    # Reorder columns for final output
    merged_df = merged_df[['x_acc', 'y_acc', 'z_acc', 'abs_acc', 'seconds_elapsed_acc', # Accelerometer
                           'x_gyr', 'y_gyr', 'z_gyr', 'abs_gyr', 'seconds_elapsed_gyr', # Gyroscope
                           'x_mag', 'y_mag', 'z_mag', 'abs_mag', 'seconds_elapsed_mag', # Magnetometer
                           'Elapsed_Time', 'TrialNumber', 'Label']]

    # Save the combined and labeled data to the output file
    merged_df.to_csv(output_file)

    print(f"Processed and labeled {os.path.basename(directory)} with label {label}")


def label_with_accelerometer(magneto_file: str, accel_file: str, accel_thresh: float = 1.2, window_size: int = 350) -> pd.DataFrame:
    """
    Label magnetometer data using accelerometer data.

    This function reads magnetometer and accelerometer data, uses the accelerometer data to label
    the magnetometer data, and assigns trial numbers to the labeled data.

    Args:
    magneto_file (str): Path to the magnetometer CSV file.
    accel_file (str): Path to the accelerometer CSV file.
    accel_thresh (float): Threshold for accelerometer data to determine movement.
    window_size (int): Size of the sliding window for labeling.

    Returns:
    pd.DataFrame: Labeled and trialed magnetometer data.
    """
    with open(magneto_file, 'r') as mag_file, open(accel_file, 'r') as acc_file:
        mag_reader = csv.DictReader(mag_file)
        acc_reader = csv.DictReader(acc_file)

        acc_data = []
        acc_window = deque(maxlen=window_size)
        labeled_data = []

        for row in acc_reader:
            acc_data.append(row)

        for mag_row in mag_reader:
            seconds_elapsed = float(mag_row['seconds_elapsed'])

            acc_row = next((row for row in acc_data if abs(
                float(row['seconds_elapsed']) - seconds_elapsed) < 0.1), None)

            if acc_row:
                accel_mag = (float(
                    acc_row['x']) ** 2 + float(acc_row['y']) ** 2 + float(acc_row['z']) ** 2) ** 0.5
                acc_window.append(accel_mag > accel_thresh)

            label = int(sum(acc_window) >= len(acc_window) / 2)

            mag_row['seconds_elapsed'] = seconds_elapsed
            mag_row['label'] = label
            del mag_row['time']
            labeled_data.append(mag_row)

        labeled_df = pd.DataFrame(labeled_data)

        trial_number = 0
        start_time = 0.0
        trialed_data = []

        for i, row in labeled_df.iterrows():
            if i == 0 or row['label'] != labeled_df.iloc[i - 1]['label']:
                start_time = float(row['seconds_elapsed'])
                trial_number += 1

            trialed_data.append({
                'Time': f'{float(row["seconds_elapsed"]) - start_time:.9f}',
                'X': row['x'],
                'Y': row['y'],
                'Z': row['z'],
                'TrialNumber': trial_number,
                'Label': row['label']
            })

        trialed_df = pd.DataFrame(trialed_data)
        trialed_df = trialed_df[['Time', 'X',
                                 'Y', 'Z', 'TrialNumber', 'Label']]

        return trialed_df


def process_directories(directories: List[str], label: int, output_directory: str) -> None:
    """
    Process multiple directories containing magnetometer files.

    This function iterates through a list of directories, processes the magnetometer file
    in each directory, and saves the labeled output to the specified output directory.

    Args:
    directories (List[str]): List of directories to process.
    label (int): Label to assign to the data.
    output_directory (str): Directory to save the processed files.
    """
    for directory in directories:
        output_file = os.path.join(
            output_directory, f"{os.path.basename(directory)}_labeled.csv")
        process_sensor_files(directory, output_file, label)
    
    print("Processing directories finished, please close the GUI or add more data to be processed. If previous selected folders aren't removed, they will be extracted again")

def process_accelerometer_files(file_paths: List[str], output_directory: str, accel_thresh: float, window_size: int) -> None:
    """
    Process files using accelerometer data for labeling.

    This function processes magnetometer and accelerometer files from multiple directories,
    labels the data using accelerometer information, and saves the labeled data. It also
    generates plots for visualization.

    Args:
    file_paths (List[str]): List of directories containing magnetometer and accelerometer files.
    output_directory (str): Directory to save the processed files.
    accel_thresh (float): Threshold for accelerometer data to determine movement.
    window_size (int): Size of the sliding window for labeling.
    """
    for directory_path in file_paths:
        magneto_file = os.path.join(directory_path, "Magnetometer.csv")
        accel_file = os.path.join(directory_path, "Accelerometer.csv")

        if os.path.exists(magneto_file) and os.path.exists(accel_file):
            output_file = os.path.join(
                output_directory, f"{os.path.basename(directory_path)}.csv")
            labeled_df = label_with_accelerometer(
                magneto_file, accel_file, accel_thresh, window_size)
            labeled_df.to_csv(output_file, index=False)
            print(
                f"Processed, labeled, and added trial numbers to {os.path.basename(directory_path)} using accelerometer data")
            print(f"Saved to {output_file}")

            # Plot the labeled data
            plot_labeled_data(magneto_file, accel_file,
                              output_file, os.path.basename(directory_path))
            plt.show()  # Display the plot
        else:
            print(
                f"Missing Magnetometer.csv or Accelerometer.csv file in {directory_path}")


def plot_labeled_data(magneto_file: str, accel_file: str, trialed_file: str, subdirectory_name: str) -> None:
    """
    Plot labeled data for visualization.

    This function reads magnetometer, accelerometer, and labeled data files, and creates
    a plot with three subplots: magnetometer data, accelerometer data, and labeled absolute
    magnetometer values. The plot is displayed and can be used for visual inspection of the data.

    Args:
    magneto_file (str): Path to the magnetometer CSV file.
    accel_file (str): Path to the accelerometer CSV file.
    trialed_file (str): Path to the labeled CSV file.
    subdirectory_name (str): Name of the subdirectory for the plot title.
    """
    # Read the magnetometer data
    mag_data = pd.read_csv(magneto_file)

    # Read the accelerometer data
    acc_data = pd.read_csv(accel_file)

    # Read the trialed data
    df = pd.read_csv(trialed_file)

    # Convert appropriate columns to numeric
    df['Time'] = pd.to_numeric(df['Time'])
    df['X'] = pd.to_numeric(df['X'])
    df['Y'] = pd.to_numeric(df['Y'])
    df['Z'] = pd.to_numeric(df['Z'])
    df['TrialNumber'] = pd.to_numeric(df['TrialNumber'])
    df['Label'] = pd.to_numeric(df['Label'])

    # Calculate absolute magnetometer values
    df['AbsoluteMag'] = np.sqrt(df['X']**2 + df['Y']**2 + df['Z']**2)

    # Concatenate trials on one large time axis
    unique_trials = df['TrialNumber'].unique()
    cumulative_time = 0
    for trial in unique_trials:
        trial_mask = df['TrialNumber'] == trial
        df.loc[trial_mask, 'Time'] += cumulative_time
        cumulative_time = df.loc[trial_mask, 'Time'].max()

    # Plot the data
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    fig.suptitle(f'{subdirectory_name}')

    # Magnetometer data
    ax1.set_title('Magnetometer Data')
    ax1.plot(mag_data['seconds_elapsed'], mag_data['x'], label='X')
    ax1.plot(mag_data['seconds_elapsed'], mag_data['y'], label='Y')
    ax1.plot(mag_data['seconds_elapsed'], mag_data['z'], label='Z')
    ax1.legend()

    # Accelerometer data
    ax2.set_title('Accelerometer Data')
    ax2.plot(acc_data['seconds_elapsed'], acc_data['x'], label='X')
    ax2.plot(acc_data['seconds_elapsed'], acc_data['y'], label='Y')
    ax2.plot(acc_data['seconds_elapsed'], acc_data['z'], label='Z')
    ax2.legend()

    # Trials
    num_trials = len(unique_trials)
    ax3.set_title(
        f'Labeled absolute Magnetometer Values (Total number of Trials: {num_trials})')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Absolute Magnetometer Value')

    for trial in unique_trials:
        trial_mask = df['TrialNumber'] == trial
        label = df.loc[trial_mask, 'Label'].iloc[0]
        color = 'blue' if label == 0 else 'red'
        ax3.plot(df.loc[trial_mask, 'Time'], df.loc[trial_mask,
                 'AbsoluteMag'], label=f'Trial {trial}', color=color)

    # Create the legend
    legend_lines = [plt.Line2D([0], [0], color='blue', lw=2),
                    plt.Line2D([0], [0], color='red', lw=2)]
    legend_labels = ['Label 0: standing', 'Label 1: walking']
    ax3.legend(legend_lines, legend_labels)

    plt.tight_layout()
    plt.show()
