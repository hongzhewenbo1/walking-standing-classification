import tensorflow as tf


def convert_keras_to_tflite(keras_model_path, tflite_model_path):
    """
    Convert a Keras model to TensorFlow Lite format.

    Args:
    keras_model_path (str): Path to the Keras model file.
    tflite_model_path (str): Path to save the converted TFLite model.

    This function loads a Keras model, converts it to TFLite format,
    and saves the converted model to the specified path.
    """
    # Load the Keras model
    model = tf.keras.models.load_model(keras_model_path)

    # Convert the model to TFLite format
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    # Save the TFLite model
    with open(tflite_model_path, 'wb') as f:
        f.write(tflite_model)

    print(f"TFLite model saved to: {tflite_model_path}")
