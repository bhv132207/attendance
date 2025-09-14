from enterprise_face_system import EnterpriseFaceSystem
import cv2
import numpy as np

def test_enterprise_system():
    print("Testing Enterprise Face Recognition System...")
    
    # Initialize system
    face_system = EnterpriseFaceSystem()
    
    # Create test image
    test_image = np.zeros((300, 300, 3), dtype=np.uint8)
    test_image[100:200, 100:200] = [255, 255, 255]  # White square
    
    print("Testing face detection...")
    faces = face_system.detect_faces(test_image)
    print(f"Detected {len(faces)} faces")
    
    print("Testing with webcam...")
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            faces = face_system.detect_faces(frame)
            print(f"Webcam faces detected: {len(faces)}")
            
            if faces:
                encoding = face_system.get_face_encoding(frame)
                print(f"Encoding generated: {encoding is not None}")
        cap.release()
    
    print("System test complete!")

if __name__ == "__main__":
    test_enterprise_system()