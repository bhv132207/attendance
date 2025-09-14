import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleWorkingSystem:
    def __init__(self):
        self.recognition_threshold = 0.3
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        logger.info("Simple working system initialized")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using OpenCV"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
            logger.info(f"Detected {len(faces)} faces")
            return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []
    
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Get simple face encoding"""
        faces = self.detect_faces(image)
        if not faces:
            return None
        
        # Use largest face
        largest = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest
        
        try:
            face_img = image[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (50, 50))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            encoding = face_gray.flatten().astype(np.float32) / 255.0
            logger.info(f"Generated encoding: {encoding.shape}")
            return encoding
        except Exception as e:
            logger.error(f"Encoding failed: {e}")
            return None
    
    def compare_faces(self, enc1: np.ndarray, enc2: np.ndarray) -> float:
        """Compare encodings"""
        if enc1 is None or enc2 is None:
            return 0.0
        
        try:
            # Simple correlation
            correlation = np.corrcoef(enc1, enc2)[0, 1]
            if np.isnan(correlation):
                correlation = 0.0
            
            # Convert to positive similarity
            similarity = (correlation + 1) / 2
            logger.info(f"Similarity: {similarity:.3f}")
            return float(similarity)
        except Exception as e:
            logger.error(f"Comparison failed: {e}")
            return 0.0
    
    def is_same_person(self, enc1: np.ndarray, enc2: np.ndarray) -> bool:
        """Check if same person"""
        similarity = self.compare_faces(enc1, enc2)
        return similarity >= self.recognition_threshold
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process class photo"""
        faces = self.detect_faces(image)
        encodings = []
        
        for i, (x, y, w, h) in enumerate(faces):
            try:
                face_img = image[y:y+h, x:x+w]
                face_resized = cv2.resize(face_img, (50, 50))
                face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
                encoding = face_gray.flatten().astype(np.float32) / 255.0
                encodings.append(encoding)
                logger.info(f"Face {i+1} encoded")
            except Exception as e:
                logger.error(f"Face {i+1} encoding failed: {e}")
        
        logger.info(f"Generated {len(encodings)} encodings")
        return encodings
    
    def check_liveness(self, image: np.ndarray) -> bool:
        """Always return True"""
        return True