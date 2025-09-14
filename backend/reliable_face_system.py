import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ReliableFaceSystem:
    def __init__(self):
        self.recognition_threshold = 0.4  # Lower threshold for better detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Try to load DeepFace
        self.deepface_available = False
        try:
            from deepface import DeepFace
            self.DeepFace = DeepFace
            self.deepface_available = True
            logger.info("DeepFace loaded successfully")
        except:
            logger.warning("DeepFace not available, using OpenCV only")
    
    def detect_faces_reliable(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Reliable face detection with multiple parameters"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Try multiple detection parameters
        params = [
            {'scaleFactor': 1.1, 'minNeighbors': 3, 'minSize': (30, 30)},
            {'scaleFactor': 1.05, 'minNeighbors': 4, 'minSize': (40, 40)},
            {'scaleFactor': 1.2, 'minNeighbors': 5, 'minSize': (50, 50)}
        ]
        
        all_faces = []
        for param in params:
            faces = self.face_cascade.detectMultiScale(gray, **param)
            all_faces.extend(faces)
        
        # Remove duplicates
        unique_faces = []
        for face in all_faces:
            x, y, w, h = face
            is_duplicate = False
            
            for existing in unique_faces:
                ex, ey, ew, eh = existing
                # Check overlap
                if (abs(x - ex) < 20 and abs(y - ey) < 20 and 
                    abs(w - ew) < 20 and abs(h - eh) < 20):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_faces.append((int(x), int(y), int(w), int(h)))
        
        logger.info(f"Detected {len(unique_faces)} unique faces")
        return unique_faces
    
    def get_face_encoding_reliable(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Get reliable face encoding"""
        faces = self.detect_faces_reliable(image)
        
        if len(faces) == 0:
            logger.warning("No faces detected for encoding")
            return None
        
        # Use largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # Extract face with padding
        padding = 10
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_img = image[y1:y2, x1:x2]
        
        if face_img.size == 0:
            return None
        
        # Try DeepFace first
        if self.deepface_available:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                
                # Use VGG-Face (more reliable than ArcFace for varied conditions)
                embedding = self.DeepFace.represent(
                    img_path=rgb_face,
                    model_name='VGG-Face',
                    detector_backend='skip',
                    enforce_detection=False
                )
                
                if embedding and len(embedding) > 0:
                    encoding = np.array(embedding[0]['embedding'])
                    logger.info(f"DeepFace VGG encoding: {encoding.shape}")
                    return encoding
                    
            except Exception as e:
                logger.warning(f"DeepFace failed: {e}")
        
        # Fallback to enhanced OpenCV
        return self._get_opencv_encoding(face_img)
    
    def _get_opencv_encoding(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Enhanced OpenCV encoding"""
        try:
            # Resize to standard size
            face_resized = cv2.resize(face_img, (100, 100))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            
            # Normalize lighting
            face_normalized = cv2.equalizeHist(face_gray)
            
            # Multiple feature types
            features = []
            
            # 1. Raw pixel values (normalized)
            pixels = face_normalized.flatten().astype(np.float32) / 255.0
            features.extend(pixels)
            
            # 2. LBP histogram
            lbp = self._calculate_lbp(face_normalized)
            hist_lbp = cv2.calcHist([lbp], [0], None, [256], [0, 256])
            features.extend(hist_lbp.flatten())
            
            # 3. Edge histogram
            edges = cv2.Canny(face_normalized, 50, 150)
            hist_edges = cv2.calcHist([edges], [0], None, [32], [0, 256])
            features.extend(hist_edges.flatten())
            
            if features:
                encoding = np.array(features, dtype=np.float32)
                # L2 normalize
                norm = np.linalg.norm(encoding)
                if norm > 0:
                    encoding = encoding / norm
                
                logger.info(f"OpenCV encoding: {encoding.shape}")
                return encoding
                
        except Exception as e:
            logger.error(f"OpenCV encoding failed: {e}")
        
        return None
    
    def _calculate_lbp(self, image):
        """Simple LBP calculation"""
        h, w = image.shape
        lbp = np.zeros((h-2, w-2), dtype=np.uint8)
        
        for i in range(1, h-1):
            for j in range(1, w-1):
                center = image[i, j]
                code = 0
                
                # 8 neighbors
                neighbors = [
                    image[i-1, j-1], image[i-1, j], image[i-1, j+1],
                    image[i, j+1], image[i+1, j+1], image[i+1, j],
                    image[i+1, j-1], image[i, j-1]
                ]
                
                for k, neighbor in enumerate(neighbors):
                    if neighbor >= center:
                        code |= (1 << k)
                
                lbp[i-1, j-1] = code
        
        return lbp
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process class photo reliably"""
        faces = self.detect_faces_reliable(image)
        encodings = []
        
        logger.info(f"Processing {len(faces)} detected faces")
        
        for i, (x, y, w, h) in enumerate(faces):
            # Skip very small faces
            if w < 40 or h < 40:
                logger.info(f"Skipping small face {i+1}: {w}x{h}")
                continue
            
            # Extract face region
            padding = 15
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            face_img = image[y1:y2, x1:x2]
            
            if face_img.size > 0:
                encoding = self.get_face_encoding_reliable(face_img)
                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"Successfully encoded face {i+1}")
                else:
                    logger.warning(f"Failed to encode face {i+1}")
        
        logger.info(f"Successfully extracted {len(encodings)} encodings from {len(faces)} faces")
        return encodings
    
    def compare_faces_reliable(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Reliable face comparison with multiple metrics"""
        try:
            if len(encoding1) != len(encoding2):
                return 0.0
            
            # Ensure both are normalized
            norm1 = np.linalg.norm(encoding1)
            norm2 = np.linalg.norm(encoding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            enc1_norm = encoding1 / norm1
            enc2_norm = encoding2 / norm2
            
            # Multiple similarity metrics
            cosine_sim = np.dot(enc1_norm, enc2_norm)
            euclidean_dist = np.linalg.norm(enc1_norm - enc2_norm)
            
            # Convert cosine to 0-1 range
            cosine_score = (cosine_sim + 1) / 2
            
            # Convert euclidean to similarity (0-1 range)
            euclidean_score = 1 / (1 + euclidean_dist)
            
            # Weighted combination (favor cosine for face recognition)
            final_score = 0.8 * cosine_score + 0.2 * euclidean_score
            
            # No score boosting to prevent false positives
            final_score = final_score
            
            return float(max(0.0, final_score))
            
        except Exception as e:
            logger.error(f"Face comparison failed: {e}")
            return 0.0
    
    # Compatibility methods
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        return self.get_face_encoding_reliable(image)
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        return self.compare_faces_reliable(encoding1, encoding2)