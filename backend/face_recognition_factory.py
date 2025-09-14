import cv2
import numpy as np

def get_face_service():
    """
    Dynamically loads the best available face recognition service.
    """
    print("Loading face recognition system...")
    
    # --- Attempt to load systems in order of preference ---
    # 1. SOTA System (State-of-the-Art)
    try:
        from sota_face_system import SOTAFaceSystem
        print("✓ SOTA Face System loaded (RetinaFace/ArcFace)")
        return SOTAFaceSystem(), "SOTA"
    except Exception as e:
        print(f"SOTA system failed to load: {e}")

    # 5. Ultra-Simple Fallback (inline, guaranteed to work with just OpenCV)
    print("⚠️ All external face systems failed. Loading ultra-simple fallback.")
    class UltraSimpleFaceSystem:
        def __init__(self):
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.recognition_threshold = 0.05
            print("Ultra-simple face system initialized")
        
        def detect_faces(self, image):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.05, 1, minSize=(8, 8))
            return [(x, y, w, h) for (x, y, w, h) in faces]
        
        def get_face_encoding(self, image):
            faces = self.detect_faces(image)
            if not faces: return None
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_img = image[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (16, 16))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            return cv2.equalizeHist(face_gray).flatten().astype(np.float32) / 255.0
        
        def process_class_photo(self, image):
            faces = self.detect_faces(image)
            return [self.get_face_encoding(image[y:y+h, x:x+w]) for (x, y, w, h) in faces if w > 5 and h > 5]
        
        def compare_faces(self, enc1, enc2):
            if enc1 is None or enc2 is None: return 0.0
            min_len = min(len(enc1), len(enc2))
            e1, e2 = enc1[:min_len], enc2[:min_len]
            similarity = 1.0 - (np.linalg.norm(e1 - e2) / (2 * np.sqrt(min_len)))
            return max(0.0, min(1.0, similarity))

    return UltraSimpleFaceSystem(), "UltraSimple"