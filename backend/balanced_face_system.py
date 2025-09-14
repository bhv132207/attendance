import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BalancedFaceSystem:
    def __init__(self):
        self.recognition_threshold = 0.45  # Balanced threshold
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        logger.info("Balanced Face System initialized")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Balanced face detection - not too strict, not too loose"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Use balanced parameters
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=4, 
            minSize=(25, 25),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        logger.info(f"Detected {len(faces)} faces")
        return [(x, y, w, h) for (x, y, w, h) in faces]
    
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract balanced facial features"""
        faces = self.detect_faces(image)
        if not faces:
            return None
        
        # Use largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # Extract face with reasonable padding
        padding = int(min(w, h) * 0.1)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_img = image[y1:y2, x1:x2]
        if face_img.size == 0:
            return None
        
        return self._extract_balanced_features(face_img)
    
    def _extract_balanced_features(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Extract comprehensive but efficient facial features"""
        try:
            # Resize to good resolution
            face_resized = cv2.resize(face_img, (80, 80))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            
            # Normalize lighting
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            face_normalized = clahe.apply(face_gray)
            
            features = []
            
            # 1. Regional pixel features
            h, w = face_normalized.shape
            
            # Divide into 4x4 grid and extract statistics
            grid_size = 4
            cell_h, cell_w = h // grid_size, w // grid_size
            
            for i in range(grid_size):
                for j in range(grid_size):
                    y1, y2 = i * cell_h, (i + 1) * cell_h
                    x1, x2 = j * cell_w, (j + 1) * cell_w
                    cell = face_normalized[y1:y2, x1:x2]
                    
                    if cell.size > 0:
                        features.extend([
                            np.mean(cell),
                            np.std(cell),
                            np.median(cell)
                        ])
            
            # 2. Gradient features
            grad_x = cv2.Sobel(face_normalized, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(face_normalized, cv2.CV_64F, 0, 1, ksize=3)
            gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
            
            # Downsample gradient for efficiency
            grad_small = cv2.resize(gradient_mag, (20, 20))
            features.extend(grad_small.flatten())
            
            # 3. Simple LBP features
            lbp = self._compute_simple_lbp(face_normalized)
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=16, range=(0, 256))
            features.extend(lbp_hist)
            
            # 4. Intensity histogram
            hist, _ = np.histogram(face_normalized.ravel(), bins=16, range=(0, 256))
            features.extend(hist)
            
            # 5. Key facial regions
            # Eyes region (top 1/3)
            eye_region = face_normalized[:h//3, :]
            features.extend([np.mean(eye_region), np.std(eye_region)])
            
            # Nose region (middle 1/3)
            nose_region = face_normalized[h//3:2*h//3, w//4:3*w//4]
            features.extend([np.mean(nose_region), np.std(nose_region)])
            
            # Mouth region (bottom 1/3)
            mouth_region = face_normalized[2*h//3:, :]
            features.extend([np.mean(mouth_region), np.std(mouth_region)])
            
            # Convert to numpy array
            encoding = np.array(features, dtype=np.float32)
            
            # Robust normalization
            encoding = self._robust_normalize(encoding)
            
            logger.info(f"Extracted balanced encoding with {len(encoding)} features")
            return encoding
            
        except Exception as e:
            logger.error(f"Balanced feature extraction failed: {e}")
            return None
    
    def _compute_simple_lbp(self, image):
        """Compute simple 8-neighbor LBP"""
        rows, cols = image.shape
        lbp = np.zeros_like(image, dtype=np.uint8)
        
        for i in range(1, rows-1):
            for j in range(1, cols-1):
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
                
                lbp[i, j] = code
        
        return lbp
    
    def _robust_normalize(self, features):
        """Robust feature normalization"""
        # Handle NaN and infinite values
        features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Clip extreme outliers
        features = np.clip(features, np.percentile(features, 1), np.percentile(features, 99))
        
        # Z-score normalization with robust statistics
        median = np.median(features)
        mad = np.median(np.abs(features - median))
        if mad > 0:
            features = (features - median) / (1.4826 * mad)  # MAD-based z-score
        
        # L2 normalization
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        
        return features
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process class photo with balanced approach"""
        faces = self.detect_faces(image)
        encodings = []
        
        logger.info(f"Processing {len(faces)} detected faces")
        
        for i, (x, y, w, h) in enumerate(faces):
            # Accept reasonably sized faces
            if w < 25 or h < 25:
                logger.info(f"Skipping small face {i+1}: {w}x{h}")
                continue
            
            # Extract face with padding
            padding = int(min(w, h) * 0.1)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            face_img = image[y1:y2, x1:x2]
            
            if face_img.size > 0:
                encoding = self._extract_balanced_features(face_img)
                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"Successfully encoded face {i+1} (size: {w}x{h})")
        
        logger.info(f"Extracted {len(encodings)} balanced encodings")
        return encodings
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Balanced face comparison"""
        try:
            if encoding1 is None or encoding2 is None:
                return 0.0
            
            # Ensure same length
            min_len = min(len(encoding1), len(encoding2))
            enc1 = encoding1[:min_len].astype(np.float32)
            enc2 = encoding2[:min_len].astype(np.float32)
            
            # Multiple similarity metrics
            similarities = []
            
            # 1. Cosine similarity (primary)
            try:
                dot_product = np.dot(enc1, enc2)
                norm1 = np.linalg.norm(enc1)
                norm2 = np.linalg.norm(enc2)
                if norm1 > 0 and norm2 > 0:
                    cosine_sim = dot_product / (norm1 * norm2)
                    similarities.append(cosine_sim)
                else:
                    similarities.append(0.0)
            except:
                similarities.append(0.0)
            
            # 2. Euclidean distance similarity
            try:
                euclidean_dist = np.linalg.norm(enc1 - enc2)
                euclidean_sim = 1.0 / (1.0 + euclidean_dist)
                similarities.append(euclidean_sim)
            except:
                similarities.append(0.0)
            
            # 3. Correlation coefficient
            try:
                if len(enc1) > 1:
                    corr_coef = np.corrcoef(enc1, enc2)[0, 1]
                    if not np.isnan(corr_coef):
                        similarities.append((corr_coef + 1) / 2)
                    else:
                        similarities.append(0.0)
                else:
                    similarities.append(0.0)
            except:
                similarities.append(0.0)
            
            # Weighted combination
            weights = [0.5, 0.3, 0.2]  # Emphasize cosine similarity
            final_score = sum(w * s for w, s in zip(weights, similarities))
            
            # Apply sigmoid for smoother distribution
            final_score = 1 / (1 + np.exp(-8 * (final_score - 0.5)))
            
            score = float(max(0.0, min(1.0, final_score)))
            logger.info(f"Balanced comparison: cosine={similarities[0]:.3f}, euclidean={similarities[1]:.3f}, final={score:.3f}")
            return score
            
        except Exception as e:
            logger.error(f"Balanced face comparison failed: {e}")
            return 0.0