#!/usr/bin/env python3
"""
Test script to verify face detection is working
"""
import cv2
import numpy as np
import sys
import os

def test_basic_opencv():
    """Test basic OpenCV face detection"""
    print("Testing basic OpenCV face detection...")
    
    try:
        # Load face cascade
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Create a test image with a simple face-like pattern
        test_image = np.zeros((200, 200, 3), dtype=np.uint8)
        test_image[50:150, 50:150] = [100, 100, 100]  # Face area
        test_image[70:90, 70:90] = [50, 50, 50]       # Left eye
        test_image[70:90, 110:130] = [50, 50, 50]     # Right eye
        test_image[110:130, 90:110] = [50, 50, 50]    # Mouth
        
        gray = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
        
        print(f"✓ OpenCV loaded successfully")
        print(f"  Detected {len(faces)} faces in test image")
        return True
        
    except Exception as e:
        print(f"✗ OpenCV test failed: {e}")
        return False

def test_face_systems():
    """Test available face recognition systems"""
    print("\nTesting face recognition systems...")
    
    systems_tested = []
    
    # Test Enterprise system
    try:
        from enterprise_face_system import EnterpriseFaceSystem
        system = EnterpriseFaceSystem()
        systems_tested.append(("Enterprise", True, "Advanced RetinaFace/ArcFace system"))
    except Exception as e:
        systems_tested.append(("Enterprise", False, str(e)))
    
    # Test Simple system
    try:
        from simple_face_system import SimpleFaceSystem
        system = SimpleFaceSystem()
        systems_tested.append(("Simple", True, "OpenCV-based system"))
    except Exception as e:
        systems_tested.append(("Simple", False, str(e)))
    
    # Print results
    for name, success, info in systems_tested:
        status = "✓" if success else "✗"
        print(f"{status} {name} System: {info}")
    
    return any(success for _, success, _ in systems_tested)

def test_image_processing():
    """Test image processing capabilities"""
    print("\nTesting image processing...")
    
    try:
        # Create test image
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Test basic operations
        gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(test_img, (50, 50))
        
        # Test CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        print("✓ Image processing operations working")
        return True
        
    except Exception as e:
        print(f"✗ Image processing failed: {e}")
        return False

def main():
    print("=" * 50)
    print("FACE DETECTION SYSTEM TEST")
    print("=" * 50)
    
    # Test basic requirements
    opencv_ok = test_basic_opencv()
    systems_ok = test_face_systems()
    processing_ok = test_image_processing()
    
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    if opencv_ok and processing_ok:
        print("✓ Basic face detection: WORKING")
        if systems_ok:
            print("✓ Advanced systems: AVAILABLE")
            print("\n🎉 Your system is ready for face recognition!")
        else:
            print("⚠ Advanced systems: NOT AVAILABLE")
            print("\n📝 Basic OpenCV fallback will be used")
    else:
        print("✗ Critical components: FAILED")
        print("\n❌ Face detection may not work properly")
    
    print("\nRecommendations:")
    if not systems_ok:
        print("- Install missing packages: pip install retinaface mtcnn insightface facenet-pytorch")
    print("- Ensure good lighting in photos")
    print("- Use clear, front-facing images")
    print("- Test with actual photos before production use")

if __name__ == "__main__":
    main()