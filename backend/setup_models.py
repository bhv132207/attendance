#!/usr/bin/env python3
"""
Setup script to download and optimize models for the attendance system
"""

import os
import torch
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
from model_optimizer import ModelOptimizer

def download_yolo_models():
    """Download YOLOv8 models"""
    print("Downloading YOLOv8 models...")
    
    try:
        # Download YOLOv8 nano model
        yolo_general = YOLO('yolov8n.pt')
        print("✓ YOLOv8n general model downloaded")
        
        # Try to download face-specific model
        try:
            yolo_face = YOLO('yolov8n-face.pt')
            print("✓ YOLOv8n face model downloaded")
        except:
            print("⚠ YOLOv8 face model not available, using general model")
            
    except Exception as e:
        print(f"✗ Error downloading YOLO models: {e}")

def download_facenet_model():
    """Download and setup FaceNet model"""
    print("Setting up FaceNet model...")
    
    try:
        # Download pretrained FaceNet
        facenet = InceptionResnetV1(pretrained='vggface2')
        print("✓ FaceNet model downloaded")
        
        # Convert to ONNX for optimization
        optimizer = ModelOptimizer()
        if optimizer.convert_facenet_to_onnx():
            print("✓ FaceNet model converted to ONNX")
        else:
            print("⚠ ONNX conversion failed, using PyTorch model")
            
    except Exception as e:
        print(f"✗ Error setting up FaceNet: {e}")

def setup_gpu_acceleration():
    """Check and setup GPU acceleration"""
    print("Checking GPU acceleration...")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"✓ CUDA GPU available: {gpu_name}")
        print(f"✓ CUDA version: {torch.version.cuda}")
        
        # Test GPU memory
        try:
            torch.cuda.empty_cache()
            test_tensor = torch.randn(1000, 1000).cuda()
            del test_tensor
            torch.cuda.empty_cache()
            print("✓ GPU memory test passed")
        except Exception as e:
            print(f"⚠ GPU memory test failed: {e}")
    else:
        print("⚠ No CUDA GPU available, using CPU")
        print("  For better performance, consider using a GPU-enabled system")

def verify_installation():
    """Verify all components are working"""
    print("\nVerifying installation...")
    
    try:
        from advanced_face_recognition import AdvancedFaceRecognition
        face_system = AdvancedFaceRecognition()
        print("✓ Advanced face recognition system initialized")
        
        # Test with dummy image
        import numpy as np
        dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        faces = face_system.detect_faces_yolo(dummy_image)
        print(f"✓ Face detection test completed ({len(faces)} faces)")
        
        if len(faces) == 0:
            # Create a dummy face for embedding test
            dummy_face = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
            embedding = face_system.get_face_embedding(dummy_face)
            if embedding is not None:
                print("✓ Face embedding extraction test passed")
            else:
                print("⚠ Face embedding test failed")
        
    except Exception as e:
        print(f"✗ Verification failed: {e}")

def main():
    """Main setup function"""
    print("🚀 Setting up PSNA Attendance System with Advanced AI")
    print("=" * 60)
    
    # Check system requirements
    setup_gpu_acceleration()
    print()
    
    # Download models
    download_yolo_models()
    print()
    
    download_facenet_model()
    print()
    
    # Verify installation
    verify_installation()
    print()
    
    print("=" * 60)
    print("✅ Setup completed!")
    print("\nYour attendance system now includes:")
    print("  • YOLOv8 for fast face detection")
    print("  • FaceNet for high-accuracy face recognition")
    print("  • DeepFace for additional verification")
    print("  • ONNX optimization for edge computing")
    print("  • GPU acceleration (if available)")
    print("\nRun 'python run.py' to start the server!")

if __name__ == "__main__":
    main()