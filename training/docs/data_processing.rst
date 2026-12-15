Data Processing
===============

This section describes the data processing steps for the Walking-Standing project. The processing and formatting of the data are crucial to prepare the raw collected magnetometer data for training with our architecture.

Data Formatting
---------------

The data formatting process is handled by two main scripts:

1. `dcaiti_2024/scripts/run_formatting.py`: This script initializes and runs the formatting GUI.
2. `dcaiti_2024/gui/formatting_gui.py`: This script contains the formatting GUI.
3. `dcaiti_2024/src/preprocess/formatting.py`: This script contains the core functionality for data formatting.

Using run_formatting.py
^^^^^^^^^^^^^^^^^^^^^^^

To start the formatting process, run the `run_formatting.py` script. This will open a GUI where you can select the input files and set the formatting parameters.

Formatting Steps
^^^^^^^^^^^^^^^^

The formatting process in `formatting.py` consists of two main steps:

1. **Combining CSV files**: 
      - The labeled collected magnetometer files from the recorded runs are combined to form the train/validation set and the test set separately.
      - This step creates two large CSV files in `dcaiti_2024/data/combined`: one for train/validation and one for test data. The default names `train_val_combined.csv` and `test_combined.csv` can be adjusted in the GUI.

2. **Applying Sliding Window**:
      - A sliding window is applied to the combined data sets.
      - The sliding window technique is crucial for time series classification. It divides the continuous time series data into fixed-size segments (windows), allowing the neural network to learn patterns within these segments.
      - The window size and the split ratio between train and validation sets can be adjusted in the GUI.
      - For the training and validation sets, the windows are balanced by deletion (using `balance=True` in the `apply_sliding_window()` function). This process determines the number of windows for each label and deletes the minimum amount of windows from the majority labels so that all labels have the same amount of windows in the dataset. This ensures a balanced representation of all classes in the training and validation data.

Window Size and Data Rate
^^^^^^^^^^^^^^^^^^^^^^^^^

- The magnetometer data from the SensorLogger app is typically sampled at 100 Hz.
- This means that a window size of 100 provides the neural network with 100 absolute magnetometer values, which translates to one second of magnetometer recording.

Adjustable Parameters
^^^^^^^^^^^^^^^^^^^^^

In the formatting GUI you can also adjust:

1. Window size
2. Train/validation split ratio (a number between 0 and 1 describing the percentage of training data in the train/val split; e.g. `0.8` stands for `80%` of the data set will be used for training and `20%` for validation).

Processing Time
^^^^^^^^^^^^^^^

The formatting process can take several minutes, especially for large train/validation/test sets. Please be patient during this step.
A messagebox and logoutput will be displayed after the formatting is done.

Output
^^^^^^

After processing, the formatted data will be saved as numpy binary files in `dcaiti_2024/data/formatted`, ready for model training and evaluation.

Formatted Data Directory
------------------------

The processed numpy (.npy) files can grow quite large. So the `dcaiti_2024/data/formatted` directory, which contains those files, is included in the `.gitignore` file.

Before training the model, you'll need to run the data formatting process locally to generate these .npy files. This approach ensures that each user works with their own processed data and helps manage the size of the Git repository.
