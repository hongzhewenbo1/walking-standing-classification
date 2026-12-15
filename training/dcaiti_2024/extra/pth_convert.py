"""
PyTorch to TensorFlow Lite Converter

This script converts a PyTorch model to TensorFlow Lite format.

Input:
- A PyTorch model file (.pth) located at 'dcaiti_2024/extra/models/best_MLP.pth'

Output:
- A TensorFlow Lite model file (.tflite) saved at 'dcaiti_2024/extra/models/best_MLP.tflite'

Process:
1. Loads the PyTorch model
2. Converts it to ONNX format
3. Converts ONNX to TensorFlow format
4. Finally converts TensorFlow to TensorFlow Lite format

Note: Ensure that the input shape (currently set to (1, 100)) matches your model's expected input.
"""

import onnx
import onnx_tf
import tensorflow as tf
import torch

# Load the PyTorch model
pytorch_model = torch.load('dcaiti_2024/extra/models/best_MLP.pth')
pytorch_model.eval()

# Export the PyTorch model to ONNX format
input_shape = (1, 100)  # Adjust this to match your model's input shape
dummy_input = torch.randn(input_shape)
onnx_model_path = 'dcaiti_2024/extra/models/mlp.onnx'
torch.onnx.export(pytorch_model, dummy_input, onnx_model_path, verbose=False)

# Load the ONNX model
onnx_model = onnx.load(onnx_model_path)

# Convert the ONNX model to TensorFlow format
tf_model_path = 'dcaiti_2024/extra/models/mlp.pb'
tf_rep = onnx_tf.backend.prepare(onnx_model)
tf_rep.export_graph(tf_model_path)

# Convert the TensorFlow model to TensorFlow Lite format
converter = tf.compat.v1.lite.TFLiteConverter.from_saved_model(tf_model_path)
tflite_model = converter.convert()

# Save the TensorFlow Lite model to a file
tflite_model_path = 'dcaiti_2024/extra/models/best_MLP.tflite'
with open(tflite_model_path, 'wb') as f:
    f.write(tflite_model)

print(f"TensorFlow Lite model saved to {tflite_model_path}")
