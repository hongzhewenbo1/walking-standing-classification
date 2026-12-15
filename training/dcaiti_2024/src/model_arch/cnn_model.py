import tensorflow as tf
from tensorflow.keras import layers, regularizers

def build_model(hp, n_features, window_size):
    """
    Build a CNN model with hyperparameter tuning using TensorFlow.

    Args:
    hp (HyperParameters): Hyperparameters for tuning.
    n_features (int): Number of features in the input data.
    window_size (int): Size of the input window.

    Returns:
    tf.keras.Model: Compiled TensorFlow model.
    """
    # Define the input layer
    input_layer = tf.keras.Input(shape=(window_size, n_features))

    # First convolutional layer with hyperparameters
    x = layers.Conv1D(
        filters=hp.Int('conv_1_filter', min_value=32, max_value=128, step=32),
        kernel_size=hp.Int('conv_1_kernel', min_value=3, max_value=9, step=2),
        activation='relu',
        kernel_regularizer=regularizers.l2(0.001),
        padding='same'
    )(input_layer)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(
        hp.Float('dropout_1', min_value=0.0, max_value=0.5, step=0.1)
    )(x)

    # Add additional convolutional layers based on hyperparameter
    for i in range(hp.Int('num_layers', min_value=1, max_value=5)):
        x = layers.Conv1D(
            filters=hp.Int(f'conv_{i+2}_filter', min_value=32, max_value=128, step=32),
            kernel_size=hp.Int(f'conv_{i+2}_kernel', min_value=3, max_value=9, step=2),
            activation='relu',
            kernel_regularizer=regularizers.l2(0.001),
            padding='same'
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(
            hp.Float(f'dropout_{i+2}', min_value=0.0, max_value=0.5, step=0.1)
        )(x)

    # Flatten and add dense layers
    x = layers.Flatten()(x)
    x = layers.Dense(
        units=hp.Int('dense_units', min_value=32, max_value=256, step=32),
        activation='relu',
        kernel_regularizer=regularizers.l2(0.001) # (config['optimizer']['learning_rate'])
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(
        hp.Float('dropout_dense', min_value=0.0, max_value=0.5, step=0.1)
    )(x)

    # Output layer
    output_layer = layers.Dense(2, activation='softmax')(x)  # Adjusted to 2 outputs, it was originally 3

    # Build the model
    model = tf.keras.Model(inputs=input_layer, outputs=output_layer)

    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=hp.Float('learning_rate', min_value=1e-4, max_value=1e-2, sampling='LOG')
        ),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
