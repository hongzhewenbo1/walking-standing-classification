DCAITI 2024 Documentation
=========================

Welcome to the DCAITI 2024 project documentation. This project focuses on collecting, processing, and analyzing magnetometer and accelerometer data to distinguish between walking and standing activities.

Project Setup
-------------

To set up the project, you need to have Poetry installed. Once you have Poetry, follow these steps:

1. Install all dependencies:

   .. code-block:: bash

      poetry install

2. Activate the Poetry shell:

   .. code-block:: bash

      poetry shell

3. You can now run the project code within this shell.

Contents
--------

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   data_extraction
   data_processing
   model_training
   evaluation
   extra
   source/modules
   
Getting Started
---------------

To get started with the DCAITI 2024 project, follow these steps:

1. Set up your environment
2. Collect data using the SensorLogger app
3. Process the collected data
4. Train the model
5. Evaluate the results

For detailed instructions on each step, refer to the respective sections in the documentation.

Project Structure
-----------------

The project is organized into several main components:

- **GUI**: User interfaces for data extraction and formatting
- **Scripts**: Runnable scripts for extraction, formatting, and training
- **Source**: Core functionality including model architecture, preprocessing, and training
- **Extra**: Additional resources for hyperparameter search and model exploration

Indices and Tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
