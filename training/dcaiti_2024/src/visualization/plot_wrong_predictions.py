"""
This script visualizes the test data and highlights misclassified windows.
It loads the test data, plots the magnetometer readings, and uses a trained model
to predict the class of each window. Misclassified windows are highlighted in opaque black.

The script creates a series of subplots, each showing a portion of the test data.
Each window is color-coded based on its true label, and misclassifications are
overlaid with a black highlight.
"""

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import yaml


def load_config(config_path):
    """
    Load the configuration from a YAML file.

    Args:
    config_path (str): Path to the configuration file.

    Returns:
    dict: Loaded configuration.
    """
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)


def load_test_data(config):
    """
    Load test data from files specified in the configuration.

    Args:
    config (dict): Configuration dictionary.

    Returns:
    tuple: X_test and y_test numpy arrays.
    """
    X_test = np.load(config['paths']['test_data'])
    y_test = np.load(config['paths']['test_labels'])
    return X_test, y_test


def calculate_plot_parameters(total_datapoints):
    """
    Calculate the number of subplots and datapoints per plot.

    Args:
    total_datapoints (int): Total number of datapoints in the test set.

    Returns:
    tuple: Number of subplots and number of datapoints per plot.
    """
    num_subplots = min(10, total_datapoints // 1000)
    num_data_per_plot = total_datapoints // num_subplots
    return num_subplots, num_data_per_plot


def create_subplots(num_subplots):
    """
    Create subplots for visualization.

    Args:
    num_subplots (int): Number of subplots to create.

    Returns:
    tuple: Figure and axes objects.
    """
    fig, axs = plt.subplots(nrows=num_subplots, ncols=1,
                            figsize=(10, num_subplots * 4))
    plt.subplots_adjust(hspace=0.5)
    axs = [axs] if num_subplots == 1 else axs.flat
    return fig, axs


def plot_magnetometer_data(ax, window_data, time):
    """
    Plot magnetometer data on a given axis.

    Args:
    ax (matplotlib.axes.Axes): The axis to plot on.
    window_data (numpy.ndarray): The magnetometer data to plot.
    time (numpy.ndarray): The time array for x-axis.
    """
    data = window_data[:, 0]
    ax.plot(time, data, label='Absolute Magnetometer')


def add_window_boundaries(ax, num_windows, window_size):
    """
    Add vertical lines for window boundaries.

    Args:
    ax (matplotlib.axes.Axes): The axis to add lines to.
    num_windows (int): Number of windows.
    window_size (int): Size of each window.
    """
    for j in range(1, num_windows):
        ax.axvline(j * window_size / 100, color='gray',
                   linestyle='--', alpha=0.5)


def color_windows(ax, y_test, start, num_windows, window_size, class_colors):
    """
    Color the background of each window based on true labels.

    Args:
    ax (matplotlib.axes.Axes): The axis to color.
    y_test (numpy.ndarray): True labels.
    start (int): Starting index.
    num_windows (int): Number of windows.
    window_size (int): Size of each window.
    class_colors (list): List of colors for each class.
    """
    for j in range(num_windows):
        start_idx = j * window_size
        end_idx = start_idx + window_size
        window_label = y_test[start + j * window_size, 0]
        color = class_colors[int(window_label)]
        ax.axvspan(start_idx / 100, end_idx / 100, alpha=0.3, color=color)


def highlight_misclassifications(ax, y_test, y_pred_class, start, num_windows, window_size):
    """
    Highlight misclassified windows.

    Args:
    ax (matplotlib.axes.Axes): The axis to highlight on.
    y_test (numpy.ndarray): True labels.
    y_pred_class (numpy.ndarray): Predicted labels.
    start (int): Starting index.
    num_windows (int): Number of windows.
    window_size (int): Size of each window.
    """
    for j in range(num_windows):
        start_idx = j * window_size
        end_idx = start_idx + window_size
        window_label = y_test[start + j * window_size, 0]
        window_pred = y_pred_class[j * window_size]
        if window_label != window_pred:
            ax.axvspan(start_idx / 100, end_idx / 100,
                       alpha=0.2, color='black', zorder=3)


def set_axis_labels(ax, i, start, end):
    """
    Set labels and title for each subplot.

    Args:
    ax (matplotlib.axes.Axes): The axis to set labels for.
    i (int): Subplot index.
    start (int): Starting datapoint index.
    end (int): Ending datapoint index.
    """
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Magnetometer Data (absolute values)')
    ax.set_title(
        f'Subplot {i+1}: Magnetometer Data with Classifications (Datapoints {start}-{end-1})')


def add_legend(fig):
    """
    Add a legend to the figure.

    Args:
    fig (matplotlib.figure.Figure): The figure to add the legend to.
    """
    fig.legend(['Magnetometer X-axis', 'Standing', 'Walking', 'Shaking', 'Misclassified'],
               loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.05))


def main():
    config = load_config('dcaiti_2024/config/training_config.yaml')
    X_test, y_test = load_test_data(config)

    total_datapoints = X_test.shape[0]
    num_subplots, num_data_per_plot = calculate_plot_parameters(
        total_datapoints)

    fig, axs = create_subplots(num_subplots)

    class_colors = ['blue', 'red', 'orange']
    window_size = 100  # As defined in training_config.yaml

    model = tf.keras.models.load_model(config['paths']['keras_model_path'].format(model_name=config['model_name']))

    for i, ax in enumerate(axs):
        start = i * num_data_per_plot
        end = min(start + num_data_per_plot, total_datapoints)
        end = start + ((end - start) // window_size) * window_size

        window_data = X_test[start:end, :, 0]
        time = np.arange(end - start) / 100  # Assuming 100 Hz sampling rate

        plot_magnetometer_data(ax, window_data, time)

        num_windows = window_data.shape[0] // window_size
        add_window_boundaries(ax, num_windows, window_size)
        color_windows(ax, y_test, start, num_windows,
                      window_size, class_colors)

        y_pred = model.predict(X_test[start:end])
        y_pred_class = np.argmax(y_pred, axis=1)
        highlight_misclassifications(
            ax, y_test, y_pred_class, start, num_windows, window_size)

        set_axis_labels(ax, i, start, end)

    plt.tight_layout()
    add_legend(fig)
    plt.show()
    plt.close()

    print("Visualization completed.")


if __name__ == "__main__":
    main()
