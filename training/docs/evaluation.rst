Evaluation
==========

This section describes the evaluation methods and results for the Walking-Standing project.

Automatic Evaluation
--------------------

The evaluation process is automatically triggered after the training phase in the `dcaiti_2024/scripts/run_training.py` script. This ensures that every trained model is immediately assessed for performance.

Evaluation Process
------------------

The evaluation includes the following steps:

1. Loading the best model obtained from the hyperparameter search and subsequent training.
2. Using a separate test dataset to evaluate the model's performance.
3. Calculating various metrics such as accuracy, precision, recall, and F1-score.
4. Generating a confusion matrix to visualize the model's classification performance.

Results
-------

The evaluation results provide insights into:

- The model's overall accuracy in classifying walking and standing activities.
- The model's performance for each individual class.
- Any patterns of misclassification, which can be identified from the confusion matrix.

Model Saving and Conversion
---------------------------

After evaluation, the model is saved in two formats:

1. Keras format (.keras): Saved in the `dcaiti_2024/models` directory. This format is useful for further analysis or retraining.

2. TensorFlow Lite format (.tflite): Also saved in the `dcaiti_2024/models` directory. This compressed format is optimized for mobile devices, allowing the model to be efficiently deployed in our mobile application.

The automatic conversion to TFLite ensures that the model is ready for deployment immediately after training and evaluation.

Visualization of Model Predictions
----------------------------------

The `dcaiti_2024/src/visualization/plot_wrong_predictions.py` script provides a visual representation of the model's performance on the test data. This script:

1. Loads the test data and the trained model.
2. Plots the magnetometer readings for the test data.
3. Uses the trained model to predict the class of each window in the test data.
4. Highlights misclassified windows in the plot.

The visualization process includes:

- Creating a series of subplots, each showing a portion of the test data.
- Color-coding each window based on its true label.
- Overlaying misclassifications with a black highlight.
- Adding vertical lines to represent window boundaries.

This visualization helps in:

- Understanding the distribution of different activities (standing, walking, shaking) in the test data.
- Identifying patterns in misclassifications.
- Assessing the model's performance across different segments of the test data.

The script provides a comprehensive view of where the model performs well and where it struggles, offering insights for potential improvements in data collection, preprocessing, or model architecture.
