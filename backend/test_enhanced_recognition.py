import cv2
import numpy as np
import base64
from enhanced_face_system import EnhancedFaceSystem

def test_face_recognition():
    """Test the enhanced face recognition system"""
    print("Testing Enhanced Face Recognition System...")
    
    # Initialize system
    face_system = EnhancedFaceSystem()
    
    # Test with webcam or sample image
    print("\nTesting with webcam (press 'q' to quit, 's' to save test image)...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return
    
    test_encodings = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect faces
        faces = face_system.detect_faces_multi(frame)
        
        # Draw rectangles around faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f'Face {len(faces)}', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Show info
        cv2.putText(frame, f'Faces: {len(faces)}', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f'Backends: {face_system.backends}', (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Enhanced Face Recognition Test', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and len(faces) > 0:
            # Save test encoding
            encoding = face_system.get_face_encoding_multi(frame)
            if encoding is not None:
                test_encodings.append(encoding)
                print(f"Saved encoding {len(test_encodings)} (shape: {encoding.shape})")
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Test encoding comparison if we have multiple encodings
    if len(test_encodings) >= 2:
        print(f"\nTesting encoding comparison...")
        for i in range(len(test_encodings)):
            for j in range(i+1, len(test_encodings)):
                score = face_system.compare_faces_enhanced(test_encodings[i], test_encodings[j])
                print(f"Encoding {i+1} vs {j+1}: {score:.3f}")
    
    print("\nTest completed!")

def test_class_photo_processing():
    """Test class photo processing"""
    print("\nTesting class photo processing...")
    
    face_system = EnhancedFaceSystem()
    
    # Create a test image with multiple faces (you can replace with actual class photo)
    print("Please provide a class photo for testing...")
    
    # For now, test with webcam group photo
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        print("Press SPACE to capture class photo, ESC to skip...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            cv2.imshow('Capture Class Photo', frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == 32:  # Space key
                # Process the captured frame as class photo
                encodings = face_system.process_class_photo(frame)
                print(f"Extracted {len(encodings)} face encodings from class photo")
                
                # Show results
                faces = face_system.detect_faces_multi(frame)
                for i, (x, y, w, h) in enumerate(faces):
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, f'Student {i+1}', (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                cv2.imshow('Processed Class Photo', frame)
                cv2.waitKey(3000)  # Show for 3 seconds
                break
            elif key == 27:  # ESC key
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        test_face_recognition()
        test_class_photo_processing()
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except Exception as e:
        print(f"Test error: {e}")