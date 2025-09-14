import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict
import base64

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedFaceSystem:
    def __init__(self):
        self.recognition_threshold = 0.85
        self.face_cascade = None
        self.initialize_opencv()
        
        # Initialize multiple recognition backends
        self.backends = []
        self._init_backends()
        
    def initialize_opencv(self):
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            logger.info("OpenCV initialized")
        except Exception as e:
            logger.error(f"OpenCV init failed: {e}")
    
    def _init_backends(self):
        # Try MTCNN
        try:
            from mtcnn import MTCNN
            self.mtcnn = MTCNN()
            self.backends.append('mtcnn')
            logger.info("MTCNN loaded")
        except:
            pass
        
        # Try DeepFace
        try:
            from deepface import DeepFace
            self.DeepFace = DeepFace
            self.backends.append('deepface')
            logger.info("DeepFace loaded")
        except:
            pass
        
        # Try face_recognition
        try:
            import face_recognition
            self.face_recognition = face_recognition
            self.backends.append('face_recognition')
            logger.info("face_recognition loaded")
        except:
            pass
        
        # Always have OpenCV as fallback
        self.backends.append('opencv')
        logger.info(f"Available backends: {self.backends}")
    
    def detect_faces_multi(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Multi-backend face detection"""
        faces = []
        
        # Try MTCNN first (most accurate)
        if 'mtcnn' in self.backends:
            try:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = self.mtcnn.detect_faces(rgb_image)
                for face in result:
                    if face['confidence'] > 0.9:
                        x, y, w, h = face['box']
                        faces.append((x, y, w, h))
                if faces:
                    logger.info(f"MTCNN detected {len(faces)} faces")
                    return faces
            except Exception as e:
                logger.warning(f"MTCNN failed: {e}")
        
        # Try face_recognition
        if 'face_recognition' in self.backends and not faces:
            try:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                face_locations = self.face_recognition.face_locations(rgb_image, model="hog")
                for (top, right, bottom, left) in face_locations:
                    faces.append((left, top, right-left, bottom-top))
                if faces:
                    logger.info(f"face_recognition detected {len(faces)} faces")
                    return faces
            except Exception as e:
                logger.warning(f"face_recognition failed: {e}")
        
        # Fallback to OpenCV
        if not faces:
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                detected = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.05, minNeighbors=6, minSize=(50, 50)
                )
                faces = [(int(x), int(y), int(w), int(h)) for x, y, w, h in detected]
                logger.info(f"OpenCV detected {len(faces)} faces")
            except Exception as e:
                logger.error(f"All detection methods failed: {e}")
        
        return faces
    
    def get_face_encoding_multi(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Multi-backend face encoding"""
        faces = self.detect_faces_multi(image)
        if not faces:
            return None
        
        # Use largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # Extract face with padding
        padding = int(min(w, h) * 0.2)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_img = image[y1:y2, x1:x2]
        if face_img.size == 0:
            return None
        
        # Try multiple encoding methods
        encodings = []
        
        # Method 1: face_recognition (128-d)
        if 'face_recognition' in self.backends:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                face_locations = self.face_recognition.face_locations(rgb_face)
                if face_locations:
                    encoding = self.face_recognition.face_encodings(rgb_face, face_locations)[0]
                    encodings.append(('face_recognition', encoding))
            except:
                pass
        
        # Method 2: DeepFace
        if 'deepface' in self.backends:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                embedding = self.DeepFace.represent(
                    img_path=rgb_face,
                    model_name='Facenet512',
                    detector_backend='skip',
                    enforce_detection=False
                )
                if embedding:
                    encoding = np.array(embedding[0]['embedding'])
                    encodings.append(('deepface', encoding))
            except:
                pass
        
        # Method 3: Enhanced OpenCV (fallback)
        try:
            encoding = self._get_enhanced_opencv_encoding(face_img)
            if encoding is not None:
                encodings.append(('opencv', encoding))
        except:
            pass
        
        if encodings:
            # Use the most reliable encoding (prefer face_recognition > deepface > opencv)
            priority = {'face_recognition': 3, 'deepface': 2, 'opencv': 1}
            best_encoding = max(encodings, key=lambda x: priority.get(x[0], 0))
            logger.info(f"Using {best_encoding[0]} encoding")
            return best_encoding[1]
        
        return None
    
    def _get_enhanced_opencv_encoding(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Enhanced OpenCV-based encoding"""
        try:
            # Resize and normalize
            face_resized = cv2.resize(face_img, (160, 160))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            face_normalized = cv2.equalizeHist(face_gray)
            
            # Multiple feature extractors
            features = []
            
            # LBP features
            lbp = cv2.createLBPHFaceRecognizer()
            hist = cv2.calcHist([face_normalized], [0], None, [256], [0, 256])
            features.extend(hist.flatten())
            
            # HOG features
            hog = cv2.HOGDescriptor((160, 160), (20, 20), (10, 10), (10, 10), 9)
            hog_features = hog.compute(face_normalized)
            if hog_features is not None:
                features.extend(hog_features.flatten())
            
            # Gabor filters
            for theta in [0, 45, 90, 135]:
                kernel = cv2.getGaborKernel((21, 21), 5, np.radians(theta), 2*np.pi/4, 0.5, 0)
                filtered = cv2.filter2D(face_normalized, cv2.CV_8UC3, kernel)
                features.extend(cv2.calcHist([filtered], [0], None, [32], [0, 256]).flatten())
            
            if features:
                encoding = np.array(features, dtype=np.float32)
                # Normalize
                norm = np.linalg.norm(encoding)
                if norm > 0:
                    encoding = encoding / norm
                return encoding
                
        except Exception as e:
            logger.error(f"Enhanced OpenCV encoding failed: {e}")
        
        return None
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process class photo with enhanced detection"""
        faces = self.detect_faces_multi(image)
        encodings = []
        
        logger.info(f"Processing {len(faces)} detected faces")
        
        for i, (x, y, w, h) in enumerate(faces):
            # Skip very small faces
            if w < 60 or h < 60:
                continue
                
            # Extract face region
            padding = int(min(w, h) * 0.3)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            face_img = image[y1:y2, x1:x2]
            
            if face_img.size > 0:
                encoding = self.get_face_encoding_multi(face_img)
                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"Extracted encoding for face {i+1}")
        
        logger.info(f"Successfully extracted {len(encodings)} encodings")
        return encodings
    
    def compare_faces_enhanced(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Enhanced face comparison with multiple metrics"""
        try:
            if len(encoding1) != len(encoding2):
                return 0.0
            
            # Normalize encodings
            norm1 = np.linalg.norm(encoding1)
            norm2 = np.linalg.norm(encoding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            enc1_norm = encoding1 / norm1
            enc2_norm = encoding2 / norm2
            
            # Multiple similarity metrics
            cosine_sim = np.dot(enc1_norm, enc2_norm)
            euclidean_dist = np.linalg.norm(enc1_norm - enc2_norm)
            
            # Convert to similarity scores
            cosine_score = (cosine_sim + 1) / 2
            euclidean_score = 1 / (1 + euclidean_dist)
            
            # Weighted combination
            final_score = 0.7 * cosine_score + 0.3 * euclidean_score
            
            return float(np.clip(final_score, 0, 1))
            
        except Exception as e:
            logger.error(f"Face comparison failed: {e}")
            return 0.0
    
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Wrapper for compatibility"""
        return self.get_face_encoding_multi(image)
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Wrapper for compatibility"""
        return self.compare_faces_enhanced(encoding1, encoding2)