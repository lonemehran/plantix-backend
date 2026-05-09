"""
CONVERTER SCRIPT — Give this to your AI teammate
They run it on THEIR machine (where TensorFlow is installed)
It converts best_model.h5 → best_model.onnx
"""
import tensorflow as tf
import tf2onnx
import numpy as np

# Load the Keras model
model = tf.keras.models.load_model("best_model.h5")

# Print model info
print(f"Input shape: {model.input_shape}")
print(f"Output shape: {model.output_shape}")

# Convert to ONNX
import tf2onnx
spec = (tf.TensorSpec(model.input_shape, tf.float32),)
model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec)

# Save
with open("best_model.onnx", "wb") as f:
    f.write(model_proto.SerializeToString())

print("✅ Saved best_model.onnx — give this file to backend person!")
