import matplotlib.pyplot as plt
import numpy as np
import random
import tensorflow as tf
import keras
import yaml
import os
import shutil
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

from dcaiti_2024.src.training.convert import convert_keras_to_tflite


def load_config():
    """
    Load the configuration from the YAML file.

    Returns:
    dict: Configuration dictionary.
    """
    with open('dcaiti_2024/config/training_config.yaml', 'r') as file:
        return yaml.safe_load(file)


def load_test_data():
    """
    Load the test data from numpy files.

    Returns:
    tuple: X_test and y_test numpy arrays.
    """
    config = load_config()
    X_test = np.load(config['paths']['test_data'])
    y_test = np.load(config['paths']['test_labels'])
    return X_test, y_test, config


def count_labels_test(y_test, config):
    """
    Count the number of instances for each label.

    Args:
    y_test (np.array): Test-Labels array.
    config (dict): Configuration dictionary.

    Returns:
    dict: Dictionary with label counts.
    """
    label_counts = {i: 0 for i in range(config['model']['num_classes'])}
    unique, counts = np.unique(y_test, return_counts=True)
    for label, count in zip(unique, counts):
        label_counts[int(label)] = count
    return label_counts

def print_label_counts_test(y_test, config, results_dir):
    """
    Print the label counts for testing set.

    Args:
    y_test (np.array): Testing labels.
    config (dict): Configuration dictionary.
    results_dir (str): Directory where results will be saved.
    """
    for dataset_name, dataset in [("Test", y_test)]:
        label_counts = count_labels_test(dataset, config)
        label_counts_file = os.path.join(results_dir, f"{dataset_name.lower()}_label_counts.txt")
        with open(label_counts_file, "w") as f:
            f.write(f"{dataset_name} Set Label Counts:\n")
            print(f"\n{dataset_name} set label counts:")
            for label, count in label_counts.items():
                line = f"Label {label}: {count} windows"
                print(line)
                f.write(line + "\n")
     
def predict_and_evaluate(model, X_test, y_test):
    """
    Make predictions and evaluate the model.

    Args:
    model: The trained model.
    X_test: Test features.
    y_test: True labels.

    Returns:
    tuple: Confusion matrix, accuracy, true labels, and predicted labels.
    """
    # Generate predictions
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)

    # Ensure y_test is also in the same format (class indices)
    if y_test.ndim > 1 and y_test.shape[1] > 1:
        y_test_classes = np.argmax(y_test, axis=1)
    else:
        y_test_classes = y_test

    # Calculate the confusion matrix
    cm = confusion_matrix(y_test_classes, y_pred_classes)
    print("Confusion Matrix:")
    print(cm)

    # Calculate and print accuracy
    accuracy = accuracy_score(y_test_classes, y_pred_classes)
    print(f'Accuracy: {accuracy * 100:.2f}%')

    # Print classification report
    report = classification_report(y_test_classes, y_pred_classes)
    print("\nClassification Report:")
    print(report)
    
    return cm, accuracy, report, y_test_classes, y_pred_classes


def plot_confusion_matrix(cm,results_dir):
    """
    Plot the confusion matrix.

    Args:
    cm: Confusion matrix.
    results_dir: Directory where results will be saved.
    """
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)  # Assuming 2 classes #group SoSe24: 3
    plt.xticks(tick_marks, ['Class 0', 'Class 1'])#, 'Class 2'])
    plt.yticks(tick_marks, ['Class 0', 'Class 1'])#, 'Class 2'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # Add text annotations to the confusion matrix
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plot_file = os.path.join(results_dir, "confusion_matrix.png")
    plt.savefig(plot_file) # Save the plot to the results directory
    plt.close()

    

def evaluate_model(model, config, random_seed=0):
    """
    Evaluate the model on the test set.

    Args:
    model: The trained model to evaluate.
    config (dict): Configuration dictionary.
    """
    # Fix the random seeds
    random.seed(random_seed)              # For Python's random module
    np.random.seed(random_seed)           # For NumPy's random operations
    tf.random.set_seed(random_seed)       # For TensorFlow/Keras operations
    tf.config.experimental.enable_op_determinism() # Enable deterministic operations in TensorFlow (optional but recommended for GPU consistency)
    keras.utils.set_random_seed(random_seed) # For Keras backend, Python and Numpy seeds

    # Define results directory
    results_dir = f"results"
    os.makedirs(results_dir, exist_ok=True)

    # Load test data
    X_test, y_test, config = load_test_data()

    # Print the label counts for the testing set.
    print_label_counts_test(y_test, config, results_dir)

    # Evaluate the model
    cm, accuracy, report, y_test_classes, y_pred_classes = predict_and_evaluate(
        model, X_test, y_test)

    # Plot the confusion matrix
    plot_confusion_matrix(cm,results_dir)

    # Save results & model in the results folder (Keras and Tflite, the folder containing both is only finished at this stage)
    report_file = os.path.join(results_dir, "classification_report.txt")
    with open(report_file, "w") as f:
        f.write(f"Confusion Matrix:\n{cm}\n")
        f.write(f"\nAccuracy: {accuracy * 100:.2f}%\n")
        f.write(report)
    print("\nClassification results have been saved successfully.")
    original_model_dir = "dcaiti_2024/models" # to delete this comment:  -------- config['paths']['keras_model_path'].format(model_name=config['model_name'])
    destination_model_dir = os.path.join(results_dir, 'best_model')
    shutil.copytree(original_model_dir, destination_model_dir, dirs_exist_ok=True) # Copy the model directory
    print("\nKeras and TFlite models have been saved successfully.")
    
    # copy the yaml file to the results folder
    source_yaml_file = r'dcaiti_2024\config\training_config.yaml'
    shutil.copy(source_yaml_file, results_dir) # Copy the file to the destination folder
  
if __name__ == "__main__":
    config = load_config()
    
    # Load the Keras model
    keras_model_path = config['paths']['keras_model_path'].format(model_name=config['model_name'])
    model = tf.keras.models.load_model(keras_model_path) #tf.keras.models.load_model(keras_model_path) didn't work with the saved model from the SoSe24 group --> keras.models.load_model(keras_model_path)

    # Convert the Keras model to TFLite
    tflite_model_path = config['paths']['tflite_model_path'].format(model_name=config['model_name'])
    convert_keras_to_tflite(keras_model_path, tflite_model_path)

    # Evaluate the model
    evaluate_model(model, config)
