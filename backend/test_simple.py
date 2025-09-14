from simple_working_system import SimpleWorkingSystem
import cv2
import numpy as np

def test_simple_system():
    print("Testing Simple Working System...")
    
    # Initialize
    system = SimpleWorkingSystem()
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"Image captured: {frame.shape}")
            
            # Test detection
            faces = system.detect_faces(frame)
            print(f"Faces detected: {len(faces)}")
            
            # Test encoding
            if faces:
                encoding = system.get_face_encoding(frame)
                print(f"Encoding generated: {encoding is not None}")
                if encoding is not None:
                    print(f"Encoding shape: {encoding.shape}")
            
            # Test class photo processing
            encodings = system.process_class_photo(frame)
            print(f"Class photo encodings: {len(encodings)}")
            
        cap.release()
    else:
        print("No webcam available")
    
    print("Test complete!")

if __name__ == "__main__":
    test_simple_system()