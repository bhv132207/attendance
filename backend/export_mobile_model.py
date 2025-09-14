import tensorflow as tf
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_dummy_mobilefacenet_model():
    """
    This function creates a simplified, dummy MobileFaceNet-like model for demonstration.
    In a real-world scenario, you would load a pre-trained MobileFaceNet model here.
    """
    logger.info("Creating a dummy MobileFaceNet-like model structure.")
    
    # Input shape for a typical face recognition model (e.g., 112x112 with 3 color channels)
    input_shape = (112, 112, 3)
    
    # Define a simple Keras Sequential model that mimics the input/output of MobileFaceNet
    model = tf.keras.models.Sequential([
        tf.keras.layers.InputLayer(input_shape=input_shape),
        
        # A few convolutional layers to simulate a real model
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        # Flatten the output and produce a 128-dimensional embedding
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation=None),
        
        # L2-normalize the embedding, which is a standard practice for face recognition
        tf.keras.layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1))
    ])
    
    model.summary()
    return model

def export_to_tflite(model, export_path="mobile_face_model.tflite"):
    """
    Converts the Keras model to a TensorFlow Lite (.tflite) file.
    """
    logger.info(f"Starting conversion to TensorFlow Lite format...")
    
    try:
        # Create a TFLite converter from the Keras model
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        # Enable optimizations (e.g., quantization) for smaller size and faster speed
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Convert the model
        tflite_model = converter.convert()
        
        # Save the .tflite file
        with open(export_path, 'wb') as f:
            f.write(tflite_model)
            
        logger.info(f"✅ Successfully converted and saved model to: {os.path.abspath(export_path)}")
        logger.info(f"File size: {os.path.getsize(export_path) / 1024:.2f} KB")
        logger.info("This file can now be integrated into your mobile application.")
        
    except Exception as e:
        logger.error(f"✗ Failed to convert model to TFLite: {e}")
        logger.error("Please ensure you have 'tensorflow' installed (`pip install tensorflow`).")

def main():
    """
    Main function to run the model creation and export process.
    """
    # 1. Create or load the model
    face_model = create_dummy_mobilefacenet_model()
    
    # 2. Export the model to a .tflite file
    export_to_tflite(face_model)

if __name__ == '__main__':
    main()