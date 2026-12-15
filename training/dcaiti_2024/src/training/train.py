import keras_tuner as kt
import numpy as np
import random
import yaml
import os
import shutil
import tensorflow as tf
import keras
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras import optimizers

from dcaiti_2024.src.model_arch.cnn_model import build_model


def load_config():
    """
    Load the configuration from the YAML file.

    Returns:
    dict: Configuration dictionary.
    """
    with open('dcaiti_2024/config/training_config.yaml', 'r') as file:
        return yaml.safe_load(file)


def load_data(config):
    """
    Load training and validation data from numpy files.

    Args:
    config (dict): Configuration dictionary.

    Returns:
    tuple: X_train, y_train, X_val, y_val numpy arrays.
    """
    X_train = np.load(config['paths']['train_data'])
    y_train = np.load(config['paths']['train_labels'])
    X_val = np.load(config['paths']['val_data'])
    y_val = np.load(config['paths']['val_labels'])
    return X_train, y_train, X_val, y_val


def count_labels(y, config):
    """
    Count the number of instances for each label.

    Args:
    y (np.array): Labels array.
    config (dict): Configuration dictionary.

    Returns:
    dict: Dictionary with label counts.
    """
    label_counts = {i: 0 for i in range(config['model']['num_classes'])}
    unique, counts = np.unique(y, return_counts=True)
    for label, count in zip(unique, counts):
        label_counts[int(label)] = count
    return label_counts


def print_label_counts(y_train, y_val, config, results_dir):
    """
    Print the label counts for training and validation sets.

    Args:
    y_train (np.array): Training labels.
    y_val (np.array): Validation labels.
    config (dict): Configuration dictionary.
    results_dir (str): Directory where results will be saved.
    """
    label_counts_file = os.path.join(results_dir, "train_val_label_counts.txt")
    with open(label_counts_file, "w") as f:
        for dataset_name, dataset in [("Train", y_train), ("Validation", y_val)]:
            label_counts = count_labels(dataset, config)
            f.write(f"{dataset_name} Set Label Counts:\n") # header for each dataset
            print(f"\n{dataset_name} set label counts:")
            for label, count in label_counts.items():
                line = f"Label {label}: {count} windows"
                print(line)
                f.write(line + "\n") 
            f.write("\n") # Add a newline for separation between datasets


def train_model(random_seed = 0):
    """
    Train the model using Bayesian optimization for hyperparameter tuning.

    Returns:
    tf.keras.Model: Trained model.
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

    config = load_config()
    X_train, y_train, X_val, y_val = load_data(config)
    print_label_counts(y_train, y_val, config, results_dir)

    n_features = X_train.shape[-1]
    window_size = config['model']['window_size']
    
    tuner = kt.BayesianOptimization(
        lambda hp: build_model(hp, n_features, window_size),
        objective='val_accuracy',
        max_trials=config['hyperparameter_search']['max_trials'],
        executions_per_trial=config['hyperparameter_search']['executions_per_trial'],
        directory='bayesian_opt',
        project_name=f"{config['model_name']}_training",
        overwrite=True
    ) #overwrite=True: Force overwriting previous state, change to false if you stopped the training early and then wish to continue from the last training trial.
    
    stop_early = EarlyStopping(
        monitor='val_loss', patience=config['early_stopping']['patience'])
    checkpoint_cb = ModelCheckpoint(config['paths']['keras_model_path'].format(model_name=config['model_name']),
                                    save_best_only=config['model_checkpoint']['save_best_only'],
                                    monitor=config['model_checkpoint']['monitor'])
    reduce_lr = ReduceLROnPlateau(monitor=config['reduce_lr']['monitor'],
                                  factor=config['reduce_lr']['factor'],
                                  patience=config['reduce_lr']['patience'],
                                  min_lr=config['reduce_lr']['min_lr'])
    

    tuner.search(X_train, y_train,
                 epochs=config['hyperparameter_search']['search_epochs'],
                 validation_data=(X_val, y_val),
                 callbacks=[stop_early, checkpoint_cb, reduce_lr],
                 batch_size=config['training']['batch_size'])
    
    # Retrieve the best hyperparameters and build the model. At this stage, all trials are finished.
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    model = tuner.hypermodel.build(best_hps)

    history = model.fit(X_train, y_train,
                        epochs=config['best_model_epochs'],
                        validation_data=(X_val, y_val),
                        callbacks=[stop_early, checkpoint_cb, reduce_lr],
                        batch_size=config['training']['batch_size'])

    val_loss, val_accuracy = model.evaluate(X_val, y_val)
    
    # save results
    original_hyperparameters_dir = os.path.join('bayesian_opt', f"{config['model_name']}_training")
    destination_hyperparameters_dir = os.path.join(results_dir, 'hyperparameters')
    shutil.copytree(original_hyperparameters_dir, destination_hyperparameters_dir, dirs_exist_ok=True) # Copy the hyperparameters directory

    history_file = os.path.join(results_dir, 'training_history.npy')
    np.save(history_file, history.history) # Save training history

    results_file = os.path.join(results_dir, 'results.txt')
    with open(results_file, 'w') as f:
        # Write hyperparameters to the file
        f.write("Best Hyperparameters:\n")
        print("Best Hyperparameters:")
        for param, value in best_hps.values.items():
            f.write(f"{param}: {value}\n")
            print(f"{param}: {value}")

        # Write evaluation results to the file
        f.write("\nEvaluation Results:\n")
        f.write(f"Validation Loss: {val_loss}\n")
        f.write(f"Validation Accuracy: {val_accuracy}\n")
        print("Evaluation Results:")
        print(f"Validation Loss: {val_loss}")
        print(f"Validation Accuracy: {val_accuracy}")
    
    print("Training results have been saved successfully.")
    
    return model


if __name__ == "__main__":
    train_model()
