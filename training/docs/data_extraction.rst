Data Extraction
===============

This section describes the process of extracting and labeling data for the project using the SensorLogger app and the extraction GUI.

Collecting Data with SensorLogger
---------------------------------

To gather new data for the project, follow these steps:

1. Install the SensorLogger app on your smartphone:

   .. figure:: source/_static/images/sensorlogger_applogo.png                           
      :alt: SensorLogger App Logo                                                
      :width: 100px                                                              
                                                                                       
      SensorLogger App Logo

   - For iOS devices: `SensorLogger on the App Store <https://apps.apple.com/us/app/sensor-logger/id1531582925>`_
   - For Android devices: `SensorLogger on Google Play <https://play.google.com/store/apps/details?id=com.kelvin.sensorapp&hl=en&gl=US>`_  

2. In the app, activate both the Magnetometer and Accelerometer sensors.

   .. figure:: source/_static/images/IMG_D5837FF7B4DE-1.jpeg
      :alt: SensorLogger app with Magnetometer and Accelerometer activated
      :width: 300px

      SensorLogger app on ios with Magnetometer and Accelerometer activated
3. Before starting the recording, decide which type of data you want to collect. There are four possibilities:

   a. Standing Data (Label 0):
         - Keep the phone steady and minimize movement.
         - These recordings will be labeled with 0 in the extraction workflow.

   b. Walking Data (Label 1):
         - Walk around naturally with the phone in hand or pocket.
         - These recordings will be labeled with 1 in the extraction workflow.

   c. Shenanigan Data (Label 2):
         - Start recording and then tilt, shake, or throw (and catch!) the phone.
         - These recordings will be labeled with 2 in the extraction workflow.

   d. Mixed Walking and Standing Data:
         - Record data while alternating between walking and standing.
         - These recordings can be processed using the "Label with Accelerometer" option.

   The four possibilities for data collection are:

   1. Standing Only: Collect data while standing still for the entire duration.
   2. Walking Only: Collect data while walking continuously for the entire duration.
   3. Shenanigan Only: Collect data while performing various movements (tilting, shaking, throwing) for the entire duration.
   4. Mixed Walking and Standing: Collect data while alternating between walking and standing periods.

Note: When using the "Label with Accelerometer" option, ensure that the phone is not shaken extensively during recording, as this may affect the accuracy of the labeling process.

4. Start the recording in the SensorLogger app and perform the chosen activity.
5. Stop the recording when finished and save the data.
6. After saving, rename the recording with a descriptive name (e.g., "walking_standing_indoor_my_home" for a mixed walking and standing recording at home). This naming convention helps keep track of the activities and environments in each recording.
7. Export the data as a CSV file in a ZIP archive:


   .. |export_button| image:: source/_static/images/IMG_1F5B36891AD1-1.jpeg
      :width: 300px
      :align: middle

   .. |export_options| image:: source/_static/images/IMG_E4D6E9A56E72-1.jpeg
      :width: 300px
      :align: middle

   |export_button| → |export_options|

   Click the export symbol (left) to open the export options, then select "Export as ZIP" (right)

8. After exporting, unpack the ZIP file to access the CSV data files.

Using the Extraction GUI
------------------------

After collecting the data, use the extraction GUI to process and label the recordings:

1. Run the extraction script:

   .. code-block:: bash

      python dcaiti_2024/scripts/run_extraction.py

2. In the GUI, select the appropriate directories for each label:

   #. Use the "Select standing directory" button for applying label 0 to standing data.
   #. Use the "Select walking directory" button for applying label 1 to walking data.
   #. Use the "Select shenanigan directory" button for applying label 2 to shaking/shenanigan data.

3. For mixed walking and standing data, use the "Label with Accelerometer" button:

   #. Select the directories containing the mixed data.
   #. Set the accelerometer threshold (default: 1.5).
   #. Set the window size (default: 100).
   #. The window size determines the number of data points labeled as 0 or 1 based on a majority vote of corresponding accelerometer values.

4. Click "Process All Selected Directories" to extract and label the data.

5. Adjust the accelerometer threshold and window size to fit the labeling of the absolute magnetometer data to the corresponding accelerometer values (displayed in graph).

The extracted and labeled data will be saved in the `dcaiti_2024/data/extracted` directory.

For more details on the implementation, refer to the following files:
   - `dcaiti_2024/gui/extraction_gui.py`
   - `dcaiti_2024/src/preprocess/extraction.py`
   - `dcaiti_2024/scripts/run_extraction.py`
