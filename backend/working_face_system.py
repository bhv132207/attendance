import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WorkingFaceSystem:
    def __init__(self):
        self.recognition_threshold = 0.15  # Very low threshold
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        logger.info("Working Face System initialized with guaranteed functionality")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Ultra-aggressive face detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        all_faces = []
        
        # Multiple detection passes with very aggressive parameters
        configs = [
            {'scaleFactor': 1.05, 'minNeighbors': 1, 'minSize': (10, 10)},
            {'scaleFactor': 1.1, 'minNeighbors': 2, 'minSize': (15, 15)},
            {'scaleFactor': 1.15, 'minNeighbors': 1, 'minSize': (20, 20)},
            {'scaleFactor': 1.2, 'minNeighbors': 3, 'minSize': (25, 25)},
            {'scaleFactor': 1.3, 'minNeighbors': 2, 'minSize': (30, 30)},
        ]
        
        for config in configs:
            faces = self.face_cascade.detectMultiScale(gray, **config)
            all_faces.extend([(x, y, w, h) for (x, y, w, h) in faces])
        
        # Enhanced contrast detection
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        for config in configs[:3]:  # Use first 3 configs
            faces = self.face_cascade.detectMultiScale(enhanced, **config)
            all_faces.extend([(x, y, w, h) for (x, y, w, h) in faces])
        
        # Histogram equalization detection
        eq_gray = cv2.equalizeHist(gray)
        for config in configs[:2]:  # Use first 2 configs
            faces = self.face_cascade.detectMultiScale(eq_gray, **config)
            all_faces.extend([(x, y, w, h) for (x, y, w, h) in faces])
        
        # Remove duplicates
        unique_faces = self._remove_duplicates(all_faces)
        logger.info(f"Detected {len(unique_faces)} unique faces from {len(all_faces)} total detections")
        return unique_faces
    
    def _remove_duplicates(self, faces):
        """Remove overlapping faces with lenient threshold"""
        if not faces:
            return []
        
        unique = []
        for face in faces:
            x, y, w, h = face
            duplicate = False
            
            for ex, ey, ew, eh in unique:
                # Calculate overlap
                overlap_x = max(0, min(x + w, ex + ew) - max(x, ex))
                overlap_y = max(0, min(y + h, ey + eh) - max(y, ey))
                overlap_area = overlap_x * overlap_y
                
                # Very lenient duplicate threshold (20%)
                if overlap_area > 0.2 * min(w * h, ew * eh):
                    duplicate = True
                    # Keep larger face
                    if w * h > ew * eh:
                        unique.remove((ex, ey, ew, eh))
                        unique.append(face)
                    break
            
            if not duplicate:
                unique.append(face)
        
        return unique
    
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Simple but reliable face encoding"""
        faces = self.detect_faces(image)
        if not faces:
            return None
        
        # Use largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # Extract face with minimal padding
        padding = max(2, min(w, h) // 20)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_img = image[y1:y2, x1:x2]
        if face_img.size == 0:
            return None
        
        return self._extract_simple_features(face_img)
    
    def _extract_simple_features(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Extract simple but effective features"""
        try:
            # Resize to standard size
            face_resized = cv2.resize(face_img, (48, 48))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            
            # Apply histogram equalization
            face_eq = cv2.equalizeHist(face_gray)
            
            # Extract features from different regions
            h, w = face_eq.shape
            
            # Divide face into regions
            top_half = face_eq[:h//2, :]
            bottom_half = face_eq[h//2:, :]
            left_half = face_eq[:, :w//2]
            right_half = face_eq[:, w//2:]
            center = face_eq[h//4:3*h//4, w//4:3*w//4]
            
            # Extract features from each region
            features = []
            
            # Pixel intensities (downsampled)
            features.extend(face_eq[::2, ::2].flatten())
            
            # Regional averages
            features.extend([
                np.mean(top_half),
                np.mean(bottom_half), 
                np.mean(left_half),
                np.mean(right_half),
                np.mean(center)
            ])
            
            # Gradient information
            grad_x = cv2.Sobel(face_eq, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(face_eq, cv2.CV_64F, 0, 1, ksize=3)
            gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
            features.extend(cv2.resize(gradient_mag, (16, 16)).flatten())
            
            # Convert to numpy array and normalize
            encoding = np.array(features, dtype=np.float32)
            
            # Normalize
            norm = np.linalg.norm(encoding)
            if norm > 0:
                encoding = encoding / norm
            
            logger.info(f"Extracted encoding with {len(encoding)} features")
            return encoding
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            # Ultra-simple fallback
            try:
                face_resized = cv2.resize(face_img, (24, 24))
                face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
                face_eq = cv2.equalizeHist(face_gray)
                encoding = face_eq.flatten().astype(np.float32) / 255.0
                norm = np.linalg.norm(encoding)
                return encoding / norm if norm > 0 else encoding
            except:
                return None
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process class photo and extract all face encodings"""
        faces = self.detect_faces(image)
        encodings = []
        
        logger.info(f"Processing {len(faces)} detected faces")
        
        for i, (x, y, w, h) in enumerate(faces):
            # Accept very small faces
            if w < 8 or h < 8:
                logger.info(f"Skipping tiny face {i+1}: {w}x{h}")
                continue
            
            # Extract face with minimal padding
            padding = max(1, min(w, h) // 30)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            face_img = image[y1:y2, x1:x2]
            
            if face_img.size > 0:
                encoding = self._extract_simple_features(face_img)
                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"Successfully encoded face {i+1} (size: {w}x{h})")
                else:
                    logger.warning(f"Failed to encode face {i+1}")
        
        logger.info(f"FINAL: Extracted {len(encodings)} valid encodings from {len(faces)} faces")
        return encodings
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Compare face encodings with multiple metrics"""
        try:
            if encoding1 is None or encoding2 is None:
                return 0.0
            
            # Ensure same length
            min_len = min(len(encoding1), len(encoding2))
            enc1 = encoding1[:min_len].astype(np.float32)
            enc2 = encoding2[:min_len].astype(np.float32)
            
            # Normalize both encodings
            norm1 = np.linalg.norm(enc1)
            norm2 = np.linalg.norm(enc2)
            
            if norm1 < 1e-8 or norm2 < 1e-8:
                return 0.0
            
            enc1_norm = enc1 / norm1
            enc2_norm = enc2 / norm2
            
            # Multiple similarity metrics
            # 1. Cosine similarity
            cosine_sim = np.dot(enc1_norm, enc2_norm)
            cosine_sim = max(-1, min(1, cosine_sim))  # Clamp
            
            # 2. Euclidean distance similarity
            euclidean_dist = np.linalg.norm(enc1_norm - enc2_norm)
            euclidean_sim = 1.0 / (1.0 + euclidean_dist)
            
            # 3. Manhattan distance similarity
            manhattan_dist = np.sum(np.abs(enc1_norm - enc2_norm))
            manhattan_sim = 1.0 / (1.0 + manhattan_dist)
            
            # 4. Correlation coefficient
            try:
                corr_coef = np.corrcoef(enc1_norm, enc2_norm)[0, 1]
                if np.isnan(corr_coef):
                    corr_coef = 0.0
            except:
                corr_coef = 0.0
            
            # Weighted combination (very lenient)
            combined_score = (
                0.3 * (cosine_sim + 1) / 2 +      # Cosine: [-1,1] -> [0,1]
                0.3 * euclidean_sim +              # Euclidean similarity
                0.2 * manhattan_sim +              # Manhattan similarity
                0.2 * (corr_coef + 1) / 2          # Correlation: [-1,1] -> [0,1]
            )
            
            # Apply very gentle sigmoid for smoother scoring
            final_score = 1 / (1 + np.exp(-5 * (combined_score - 0.4)))
            
            score = float(max(0.0, min(1.0, final_score)))
            logger.info(f"Similarity score: {score:.3f} (cosine: {cosine_sim:.3f}, euclidean: {euclidean_sim:.3f})")
            return score
            
        except Exception as e:
            logger.error(f"Face comparison failed: {e}")
            return 0.0