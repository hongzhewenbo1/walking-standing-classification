Model Training
==============

This section describes the model training process for the Walking-Standing project.

Starting the Training
---------------------

To start the training process, run the `dcaiti_2024/scripts/run_training.py` script. This script handles the entire training pipeline, including hyperparameter search, model training, and evaluation.

Configuration
-------------

The training parameters can be adjusted in the `dcaiti_2024/config/training_config.yaml` file. Key parameters include:

- `model`: Defines the window size and number of output classes.
- `training`: Sets batch size, number of epochs, and validation split.
- `optimizer`: Specifies the optimizer and learning rate.
- `hyperparameter_search`: Configures the hyperparameter search process.
- `conv_layers` and `dense_layers`: Define the structure of the CNN.
- `dropout_rates`: Set dropout rates for regularization.
- `early_stopping` and `reduce_lr`: Configure callbacks for training optimization.
- `paths`: Specify locations for data, model saving, and TFLite conversion.

Model Architecture
------------------

The model architecture is defined in `dcaiti_2024/src/model_arch/cnn_model.py`. We use a Convolutional Neural Network (CNN) for time series classification. CNNs are well-suited for this task because:

1. They can capture local patterns and temporal dependencies in the data.
2. They are efficient in processing sequential data like time series.
3. They can automatically learn relevant features from raw input data.

Our CNN architecture includes:

- Multiple convolutional layers with batch normalization and dropout for regularization.
- Flexible depth and width, controlled by hyperparameters.
- Dense layers for final classification.

This architecture allows for effective feature extraction and classification of magnetometer data for walking and standing detection.

Training Process
----------------

The `run_training.py` script performs the following steps:

1. Hyperparameter search to find the best model configuration.
2. Training of the best performing model from the hyperparameter search.
3. Evaluation of the trained model.
4. Saving the model in Keras format (.keras) in the `dcaiti_2024/models` directory.
5. Converting the Keras model to TensorFlow Lite format (.tflite) for mobile deployment.

The TFLite conversion allows the model to be used efficiently in our mobile application.

Models Directory
----------------

The trained models are saved in the `dcaiti_2024/models` directory. This directory is included in the `.gitignore` file because model files can become quite large. As a result, these files are not automatically pushed to the Git repository.

When working with the project locally, you'll need to run the training process to generate these model files. This approach helps manage repository size and allows each user to work with their own locally trained models.

However, the `models` directory already includes some pre-trained models that represent our project results for walking-standing classification:

1. `cnn_3_outputs`: This model classifies the magnetometer data into three categories: standing, walking, and shaking.
2. `cnn_binary`: This model performs binary classification, distinguishing only between walking and standing.

These pre-trained models are included in the repository to provide baseline results and allow for immediate testing and evaluation without the need for retraining.
