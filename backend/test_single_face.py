import cv2
import numpy as np
from reliable_face_system import ReliableFaceSystem

def test_single_face_recognition():
    """Test single face recognition step by step"""
    print("Testing Single Face Recognition...")
    
    face_system = ReliableFaceSystem()
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return
    
    print("Instructions:")
    print("1. Press 'r' to register your face")
    print("2. Press 't' to test recognition")
    print("3. Press 'q' to quit")
    
    registered_encoding = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect faces in current frame
        faces = face_system.detect_faces_reliable(frame)
        
        # Draw rectangles around faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f'{w}x{h}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Show status
        status = f"Faces: {len(faces)}"
        if registered_encoding is not None:
            status += " | Registered: YES"
        else:
            status += " | Registered: NO"
        
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "R=Register, T=Test, Q=Quit", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Single Face Test', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('r') and len(faces) > 0:
            # Register face
            print("Registering face...")
            encoding = face_system.get_face_encoding_reliable(frame)
            if encoding is not None:
                registered_encoding = encoding
                print(f"Face registered! Encoding shape: {encoding.shape}")
            else:
                print("Failed to register face")
        
        elif key == ord('t') and registered_encoding is not None and len(faces) > 0:
            # Test recognition
            print("Testing recognition...")
            test_encoding = face_system.get_face_encoding_reliable(frame)
            if test_encoding is not None:
                score = face_system.compare_faces_reliable(registered_encoding, test_encoding)
                print(f"Recognition score: {score:.3f}")
                
                if score > 0.6:
                    print("✅ MATCH FOUND!")
                    cv2.putText(frame, f"MATCH: {score:.3f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    print("❌ NO MATCH")
                    cv2.putText(frame, f"NO MATCH: {score:.3f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                print("Failed to extract test encoding")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_single_face_recognition()