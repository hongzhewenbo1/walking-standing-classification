import os
import sys

from dcaiti_2024.src.training.evaluate import evaluate_model, convert_keras_to_tflite
from dcaiti_2024.src.training.train import train_model, load_config

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)


def main():
    """
    Main function to run the training, conversion, and evaluation process.
    Trains the model using the train_model function, converts it to TFLite,
    and then evaluates it using the evaluate_model function.
    """
    # Load configuration
    config = load_config()

    # Train the model
    trained_model = train_model()

    # Convert the model to TFLite
    keras_model_path = config['paths']['keras_model_path'].format(model_name=config['model_name'])
    tflite_model_path = config['paths']['tflite_model_path'].format(model_name=config['model_name'])
    convert_keras_to_tflite(keras_model_path, tflite_model_path)

    # Evaluate the model
    evaluate_model(trained_model,config)


if __name__ == "__main__":
    main()
