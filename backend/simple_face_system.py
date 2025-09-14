import cv2
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleFaceSystem:
    def __init__(self):
        self.recognition_threshold = 0.35  # Lower threshold for better matching
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        logger.info("Simple Face System initialized")
    
    def detect_faces(self, image: np.ndarray):
        """Simple but effective face detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Relaxed parameters for better detection
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.05, 
            minNeighbors=3, 
            minSize=(20, 20),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        logger.info(f"Detected {len(faces)} faces")
        return [(x, y, w, h) for (x, y, w, h) in faces]
    
    def get_face_encoding(self, image: np.ndarray):
        """Extract simple but effective facial features"""
        faces = self.detect_faces(image)
        if not faces:
            return None
        
        # Use largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # Extract face region
        face_img = image[y:y+h, x:x+w]
        if face_img.size == 0:
            return None
        
        return self._extract_simple_features(face_img)
    
    def _extract_simple_features(self, face_img: np.ndarray):
        """Extract core facial features"""
        try:
            # Resize to standard size
            face_resized = cv2.resize(face_img, (64, 64))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            
            # Simple histogram equalization
            face_eq = cv2.equalizeHist(face_gray)
            
            features = []
            
            # 1. Direct pixel values (downsampled)
            face_small = cv2.resize(face_eq, (16, 16))
            features.extend(face_small.flatten())
            
            # 2. Regional averages (3x3 grid)
            h, w = face_eq.shape
            for i in range(3):
                for j in range(3):
                    y1, y2 = i * h // 3, (i + 1) * h // 3
                    x1, x2 = j * w // 3, (j + 1) * w // 3
                    region = face_eq[y1:y2, x1:x2]
                    features.append(np.mean(region))
            
            # 3. Simple gradients
            grad_x = cv2.Sobel(face_eq, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(face_eq, cv2.CV_64F, 0, 1, ksize=3)
            
            # Downsample gradients
            grad_x_small = cv2.resize(grad_x, (8, 8))
            grad_y_small = cv2.resize(grad_y, (8, 8))
            
            features.extend(grad_x_small.flatten())
            features.extend(grad_y_small.flatten())
            
            # Convert to numpy array
            encoding = np.array(features, dtype=np.float32)
            
            # Simple normalization
            encoding = encoding / (np.linalg.norm(encoding) + 1e-7)
            
            logger.info(f"Extracted simple encoding with {len(encoding)} features")
            return encoding
            
        except Exception as e:
            logger.error(f"Simple feature extraction failed: {e}")
            return None
    
    def process_class_photo(self, image: np.ndarray):
        """Process class photo"""
        faces = self.detect_faces(image)
        encodings = []
        
        logger.info(f"Processing {len(faces)} detected faces")
        
        for i, (x, y, w, h) in enumerate(faces):
            if w < 20 or h < 20:
                continue
            
            face_img = image[y:y+h, x:x+w]
            
            if face_img.size > 0:
                encoding = self._extract_simple_features(face_img)
                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"Successfully encoded face {i+1}")
        
        logger.info(f"Extracted {len(encodings)} simple encodings")
        return encodings
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Simple face comparison"""
        try:
            if encoding1 is None or encoding2 is None:
                return 0.0
            
            # Ensure same length
            min_len = min(len(encoding1), len(encoding2))
            enc1 = encoding1[:min_len]
            enc2 = encoding2[:min_len]
            
            # Simple cosine similarity
            dot_product = np.dot(enc1, enc2)
            norm1 = np.linalg.norm(enc1)
            norm2 = np.linalg.norm(enc2)
            
            if norm1 > 0 and norm2 > 0:
                similarity = dot_product / (norm1 * norm2)
                # Convert to 0-1 range
                score = (similarity + 1) / 2
            else:
                score = 0.0
            
            score = float(max(0.0, min(1.0, score)))
            logger.info(f"Simple comparison score: {score:.3f}")
            return score
            
        except Exception as e:
            logger.error(f"Simple face comparison failed: {e}")
            return 0.0