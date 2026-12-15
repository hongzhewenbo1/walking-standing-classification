Extra Directory
===============

The ``extra`` directory in our project contains additional resources and scripts for hyperparameter search and model architecture exploration. This directory is not an immediate part of our main model training workflow but serves as a valuable tool for experimenting with different architectures and optimizing hyperparameters.

For the hyperparameter searches, we utilized the tsai library, a powerful tool for time series analysis and modeling. You can find more information about tsai at `timeseriesai.github.io/tsai/ <https://timeseriesai.github.io/tsai/>`_.

Contents
--------

1. `Multi-Model Hyperparameter Search`_
2. `Specific Hyperparameter Search`_
3. `PyTorch to TensorFlow Lite Conversion`_
4. `iOS Application`_

Multi-Model Hyperparameter Search
---------------------------------

File: ``dcaiti_2024/extra/multi_model_hyperparameter_search.py``

This script performs a hyperparameter search over multiple model architectures from tsai. It's useful for checking how various model architectures perform on your datasets.

- Utilizes tsai library for time series model architectures
- Runs hyperparameter search for multiple architectures
- Stores results in ``reg_tsai.txt``

Specific Hyperparameter Search
------------------------------

File: ``dcaiti_2024/extra/specific_hyperparameter_search.py``

After identifying the best-performing architectures from the multi-model search, this script allows for a more focused hyperparameter search on specific architectures.

- Performs detailed hyperparameter search on selected architectures
- Saves results in ``hyperparameter_search_results.txt``
- Saves the best performing model in the ``extra/models`` directory (gitignored due to large file sizes)

PyTorch to TensorFlow Lite Conversion
-------------------------------------

File: ``dcaiti_2024/extra/pth_convert.py``

This script converts PyTorch models (``.pth`` files) to TensorFlow Lite format (``.tflite``).

Important Note on TensorFlow Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- For our main project training workflow, we encountered issues with TensorFlow versions > 2.15.0 when converting Keras models to TFLite.
- For the PyTorch to TFLite conversion in the extra directory, we faced problems with TensorFlow versions < 2.16.0.
- It may be necessary to set up a separate virtual environment for using the training scripts in the extra directory to manage these version conflicts.

Usage
-----

1. Run the multi-model hyperparameter search to identify promising architectures.
2. Based on the results, select the best-performing architectures for more specific hyperparameter tuning.
3. Run the specific hyperparameter search on these selected architectures.
4. Use the PyTorch to TensorFlow Lite conversion script to convert the best models if needed for deployment.

Remember to manage your TensorFlow versions carefully when working with these scripts to avoid conversion issues.

iOS Application
---------------

File: ``dcaiti_2024/extra/ios_application/ContentView.swift``

This directory contains a SwiftUI-based iOS application that demonstrates real-time magnetometer-based activity recognition using the trained TensorFlow Lite model.

Key Features:
    - Real-time magnetometer data collection
    - On-device inference using TensorFlow Lite
    - Visual feedback through background color changes
    - Logging of predictions and magnetometer readings

Note: This application is provided for demonstration purposes and is intended for advanced users familiar with iOS development. Setting up and running this application requires:

1. Xcode (latest version recommended)
2. An Apple Developer account
3. Knowledge of iOS app deployment process
4. Familiarity with SwiftUI and Core Motion frameworks

The process of setting up, building, and deploying iOS applications can be complex and is beyond the scope of this documentation. It's recommended only for those interested in exploring the full potential of the project on mobile devices and willing to navigate the iOS development ecosystem.
