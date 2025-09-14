import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RobustFaceSystem:
    def __init__(self):
        self.recognition_threshold = 0.4
        self.detection_models = []
        self._initialize_models()
        logger.info("Robust Face System initialized with hierarchical detection")
    
    def _initialize_models(self):
        """Initialize detection models in order of preference"""
        
        # 1. RetinaFace (recommended): State-of-the-art and robust.
        try:
            from retinaface import RetinaFace
            self.retinaface_detector = RetinaFace
            self.detection_models.append(('RetinaFace', self._detect_retinaface))
            logger.info("✓ RetinaFace loaded (primary detector)")
        except ImportError:
            logger.warning("RetinaFace not available. `pip install retina-face` for better performance.")

        # 2. MTCNN: Excellent for multi-face and facial landmark detection.
        try:
            from mtcnn import MTCNN
            self.mtcnn_detector = MTCNN()
            self.detection_models.append(('MTCNN', self._detect_mtcnn))
            logger.info("✓ MTCNN loaded (secondary detector)")
        except ImportError:
            logger.warning("MTCNN not available. `pip install mtcnn` for a good alternative.")
        
        # 3. dlib (optional alternative)
        try:
            import dlib
            self.dlib_detector = dlib.get_frontal_face_detector()
            self.detection_models.append(('dlib', self._detect_dlib))
            logger.info("✓ dlib loaded (alternative detector)")
        except ImportError:
            logger.warning("dlib not available")
        
        # 4. Haar Cascades: Classical, lightweight OpenCV approach for fallback.
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.detection_models.append(('Haar', self._detect_haar))
            logger.info("✓ Haar Cascades loaded (fallback detector)")
        except Exception as e:
            logger.error(f"Failed to load Haar Cascades: {e}")
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for consistent detection"""
        # Resize if too large (max 1024px on longest side)
        # This improves performance and consistency.
        h, w = image.shape[:2]
        max_size = 1024
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Normalize lighting using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # This helps in varied lighting conditions.
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        image = cv2.merge([l, a, b])
        image = cv2.cvtColor(image, cv2.COLOR_LAB2BGR)
        
        return image
    
    def _detect_dlib(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using dlib"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.dlib_detector(gray)
            
            face_boxes = []
            for face in faces:
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
                face_boxes.append((x, y, w, h))
            
            logger.info(f"dlib detected {len(face_boxes)} faces")
            return face_boxes
        except Exception as e:
            logger.error(f"dlib detection failed: {e}")
            return []
    
    def _detect_mtcnn(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using MTCNN"""
        try:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            faces = self.mtcnn_detector.detect_faces(rgb_image)
            
            face_boxes = []
            for face in faces:
                if face['confidence'] > 0.85:  # High confidence to reduce false positives
                    x, y, w, h = face['box']
                    face_boxes.append((x, y, w, h))
            
            logger.info(f"MTCNN detected {len(face_boxes)} faces")
            return face_boxes
        except Exception as e:
            logger.error(f"MTCNN detection failed: {e}")
            return []

    def _detect_retinaface(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using RetinaFace"""
        try:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            detections = self.retinaface_detector.detect_faces(rgb_image)
            
            face_boxes = []
            if isinstance(detections, dict):
                for face_key in detections:
                    detection = detections[face_key]
                    if detection['score'] > 0.8: # Confidence threshold
                        x1, y1, x2, y2 = detection['facial_area']
                        face_boxes.append((int(x1), int(y1), int(x2-x1), int(y2-y1)))
            logger.info(f"RetinaFace detected {len(face_boxes)} faces")
            return face_boxes
        except Exception as e:
            logger.error(f"RetinaFace detection failed: {e}")
            return []
    
    def _detect_haar(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using Haar Cascades"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            face_boxes = [(x, y, w, h) for (x, y, w, h) in faces]
            logger.info(f"Haar Cascades detected {len(face_boxes)} faces")
            return face_boxes
        except Exception as e:
            logger.error(f"Haar detection failed: {e}")
            return []
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Hierarchical face detection with fallback"""
        logger.info("Starting face detection workflow...")
        preprocessed = self._preprocess_image(image)
        logger.info(f"Image preprocessed. Shape: {preprocessed.shape}")
        
        # Try each detection model in order
        for model_name, detect_func in self.detection_models:
            try:
                faces = detect_func(preprocessed)
                if faces:
                    logger.info(f"✓ Success: Detected {len(faces)} faces using {model_name}.")
                    return faces
                else:
                    logger.info(f"-> {model_name} found no faces, trying next model in fallback chain...")
            except Exception as e:
                logger.error(f"{model_name} failed: {e}")
                continue
        
        logger.warning("All detection models failed or found no faces")
        return []
    
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract face encoding from largest detected face"""
        faces = self.detect_faces(image)
        if not faces:
            return None
        
        # Use largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # Extract face with padding
        padding = max(10, int(min(w, h) * 0.1))
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_img = image[y1:y2, x1:x2]
        if face_img.size == 0:
            return None
        
        return self._extract_features(face_img)
    
    def _extract_features(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Extract robust facial features"""
        try:
            # Resize to standard size
            face_resized = cv2.resize(face_img, (96, 96))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            
            # Histogram equalization
            face_eq = cv2.equalizeHist(face_gray)
            
            features = []
            
            # 1. Pixel intensities (downsampled)
            face_small = cv2.resize(face_eq, (24, 24))
            features.extend(face_small.flatten())
            
            # 2. Regional statistics (6x6 grid)
            h, w = face_eq.shape
            for i in range(6):
                for j in range(6):
                    y1, y2 = i * h // 6, (i + 1) * h // 6
                    x1, x2 = j * w // 6, (j + 1) * w // 6
                    region = face_eq[y1:y2, x1:x2]
                    features.extend([np.mean(region), np.std(region)])
            
            # 3. Gradient features
            grad_x = cv2.Sobel(face_eq, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(face_eq, cv2.CV_64F, 0, 1, ksize=3)
            grad_mag = np.sqrt(grad_x**2 + grad_y**2)
            
            grad_small = cv2.resize(grad_mag, (16, 16))
            features.extend(grad_small.flatten())
            
            # 4. LBP histogram
            lbp = self._compute_lbp(face_eq)
            hist, _ = np.histogram(lbp.ravel(), bins=32, range=(0, 256))
            features.extend(hist)
            
            # Convert and normalize
            encoding = np.array(features, dtype=np.float32)
            norm = np.linalg.norm(encoding)
            if norm > 0:
                encoding = encoding / norm
            
            logger.info(f"Extracted robust encoding with {len(encoding)} features")
            return encoding
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            return None
    
    def _compute_lbp(self, image):
        """Compute Local Binary Pattern"""
        rows, cols = image.shape
        lbp = np.zeros_like(image, dtype=np.uint8)
        
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                center = image[i, j]
                code = 0
                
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
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process class photo and extract all face encodings"""
        faces = self.detect_faces(image)
        encodings = []
        
        logger.info(f"Processing {len(faces)} detected faces")
        
        for i, (x, y, w, h) in enumerate(faces):
            if w < 30 or h < 30:
                logger.info(f"Skipping small face {i+1}: {w}x{h}")
                continue
            
            # Extract face with padding
            padding = max(10, int(min(w, h) * 0.1))
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            face_img = image[y1:y2, x1:x2]
            
            if face_img.size > 0:
                encoding = self._extract_features(face_img)
                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"Successfully encoded face {i+1} (size: {w}x{h})")
        
        logger.info(f"Extracted {len(encodings)} robust encodings")
        return encodings
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Compare two face encodings"""
        try:
            if encoding1 is None or encoding2 is None:
                return 0.0
            
            # Ensure same length
            min_len = min(len(encoding1), len(encoding2))
            enc1 = encoding1[:min_len]
            enc2 = encoding2[:min_len]
            
            # Cosine similarity
            dot_product = np.dot(enc1, enc2)
            norm1 = np.linalg.norm(enc1)
            norm2 = np.linalg.norm(enc2)
            
            if norm1 > 0 and norm2 > 0:
                similarity = dot_product / (norm1 * norm2)
                score = (similarity + 1) / 2  # Convert to 0-1 range
            else:
                score = 0.0
            
            score = float(max(0.0, min(1.0, score)))
            logger.info(f"Robust comparison score: {score:.3f}")
            return score
            
        except Exception as e:
            logger.error(f"Face comparison failed: {e}")
            return 0.0