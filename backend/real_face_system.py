import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import pickle
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealFaceSystem:
    def __init__(self):
        self.recognition_threshold = 0.5
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Initialize detection methods
        self.detection_methods = []
        self._init_detectors()
        
        # Initialize recognition methods
        self.recognition_methods = []
        self._init_recognizers()
        
        # ML classifiers
        self.svm_classifier = None
        self.knn_classifier = None
        
    def _init_detectors(self):
        # Haar Cascades (always available)
        self.detection_methods.append('haar')
        
        # MTCNN
        try:
            from mtcnn import MTCNN
            self.mtcnn = MTCNN()
            self.detection_methods.append('mtcnn')
            logger.info("MTCNN detector loaded")
        except:
            pass
        
        # RetinaFace
        try:
            from retinaface import RetinaFace
            self.retinaface = RetinaFace
            self.detection_methods.append('retinaface')
            logger.info("RetinaFace detector loaded")
        except:
            pass

        # YOLOv8
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO('yolov8n-face.pt')
            self.detection_methods.append('yolo')
            logger.info("YOLOv8-face detector loaded")
        except:
            pass
        
        logger.info(f"Available detection methods: {self.detection_methods}")
    
    def _init_recognizers(self):
        # FaceNet
        try:
            import tensorflow as tf
            from keras_facenet import FaceNet
            self.facenet = FaceNet()
            self.recognition_methods.append('facenet')
            logger.info("FaceNet loaded")
        except:
            try:
                from deepface import DeepFace
                self.DeepFace = DeepFace
                self.recognition_methods.append('deepface_facenet')
                logger.info("DeepFace FaceNet loaded")
            except:
                pass
        
        # ResNet (via DeepFace)
        try:
            from deepface import DeepFace
            if not hasattr(self, 'DeepFace'):
                self.DeepFace = DeepFace
            self.recognition_methods.append('resnet')
            logger.info("ResNet loaded")
        except:
            pass
        
        logger.info(f"Available recognition methods: {self.recognition_methods}")
    
    def detect_faces_multi(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Ultra-robust face detection for any angle, background, lighting"""
        faces = []
        
        # Multiple preprocessing versions for different conditions
        preprocessed_images = self._create_preprocessed_versions(image)
        all_detections = []
        # Try YOLOv8 first (very fast and robust)
        if 'yolo' in self.detection_methods:
            try:
                results = self.yolo_model(image, conf=0.25, verbose=False) # Lower confidence for more detections
                for result in results:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        w, h = x2 - x1, y2 - y1
                        if w > 15 and h > 15:
                            all_detections.append((x1, y1, w, h))
                if all_detections:
                    faces = self._remove_duplicate_faces(all_detections)
                    logger.info(f"YOLO detected {len(faces)} faces")
                    return faces # Return immediately if YOLO is successful
            except Exception as e:
                logger.warning(f"YOLO detection failed: {e}")

        # Try RetinaFace with multiple preprocessing versions
        if 'retinaface' in self.detection_methods:
            for img_name, img in preprocessed_images.items():
                try:
                    rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    detections = self.retinaface.detect_faces(rgb_image)
                    
                    if isinstance(detections, dict):
                        for face_key in detections:
                            detection = detections[face_key]
                            x, y, w, h = detection['facial_area'][0], detection['facial_area'][1], detection['facial_area'][2]-detection['facial_area'][0], detection['facial_area'][3]-detection['facial_area'][1]
                            if w > 20 and h > 20:  # Accept smaller faces
                                all_detections.append((x, y, w, h))
                    
                    logger.info(f"RetinaFace on {img_name}: {len(all_detections)} faces")
                    
                except Exception as e:
                    logger.warning(f"RetinaFace on {img_name} failed: {e}")
            
            if all_detections:
                faces = self._remove_duplicate_faces(all_detections)
                logger.info(f"RetinaFace total: {len(faces)} faces")
                return faces
        
        # Try MTCNN with multiple preprocessing versions
        if 'mtcnn' in self.detection_methods:
            all_detections = [] # Reset for this detector
            for img_name, img in preprocessed_images.items():
                try:
                    rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    result = self.mtcnn.detect_faces(rgb_image)
                    
                    temp_faces = []
                    for face in result:
                        if face['confidence'] > 0.5:  # Lower threshold for difficult angles
                            x, y, w, h = face['box']
                            if w > 20 and h > 20:
                                all_detections.append((x, y, w, h))
                    
                    logger.info(f"MTCNN on {img_name}: {len(all_detections)} faces")
                    
                except Exception as e:
                    logger.warning(f"MTCNN on {img_name} failed: {e}")
            
            if all_detections:
                faces = self._remove_duplicate_faces(all_detections)
                logger.info(f"MTCNN total: {len(faces)} faces")
                return faces
        
        # Ultra-comprehensive Haar Cascades with all preprocessing versions
        if 'haar' in self.detection_methods:
            all_detections = [] # Reset for this detector
            
            # Load additional cascade classifiers for better angle coverage
            cascades = self._load_all_cascades()
            
            for img_name, img in preprocessed_images.items():
                try:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    
                    # Try each cascade with multiple configurations
                    for cascade_name, cascade in cascades.items():
                        if cascade is None:
                            continue
                            
                        # Ultra-sensitive detection configs for any angle/lighting
                        detection_configs = [
                            {'scale': 1.03, 'neighbors': 1, 'minSize': (15, 15)},  # Very sensitive
                            {'scale': 1.05, 'neighbors': 2, 'minSize': (20, 20)},
                            {'scale': 1.1, 'neighbors': 3, 'minSize': (25, 25)},
                            {'scale': 1.15, 'neighbors': 2, 'minSize': (30, 30)},
                            {'scale': 1.2, 'neighbors': 4, 'minSize': (35, 35)},
                            {'scale': 1.3, 'neighbors': 3, 'minSize': (20, 20)},
                        ]
                        
                        for config in detection_configs:
                            try:
                                detected = cascade.detectMultiScale(
                                    gray,
                                    scaleFactor=config['scale'],
                                    minNeighbors=config['neighbors'],
                                    minSize=config['minSize'],
                                    maxSize=(500, 500),
                                    flags=cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_DO_CANNY_PRUNING
                                )
                                
                                for (x, y, w, h) in detected:
                                    if w >= 15 and h >= 15:  # Accept very small faces
                                        all_detections.append((int(x), int(y), int(w), int(h)))
                                        
                            except Exception as e:
                                continue
                    
                    logger.info(f"Haar on {img_name}: {len(all_detections)} total detections")
                    
                except Exception as e:
                    logger.warning(f"Haar processing failed on {img_name}: {e}")
            
            if all_detections:
                faces = self._remove_duplicate_faces(all_detections)
                logger.info(f"Haar Cascades final: {len(faces)} unique faces")
                return faces
            
            # Last resort: Try with extreme sensitivity
            if not faces:
                faces = self._extreme_detection(image)
                logger.info(f"Extreme detection: {len(faces)} faces")
        
        return faces
    
    def get_face_encoding_multi(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Multi-method face encoding from a single face image"""
        x, y, w, h = 0, 0, image.shape[1], image.shape[0]
        # Extract face with padding
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_img = image[y1:y2, x1:x2] # This is the input image now
        if face_img.size == 0:
            return None
        
        # --- Ensemble Encoding for Maximum Robustness ---
        all_encodings = []

        # 1. Try FaceNet (if available)
        if 'facenet' in self.recognition_methods:
            try:
                face_resized = cv2.resize(face_img, (160, 160))
                face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                face_array = np.expand_dims(face_rgb, axis=0)
                embedding = self.facenet.embeddings(face_array)[0]
                all_encodings.append(embedding / np.linalg.norm(embedding))
                logger.info("FaceNet encoding successful")
            except Exception as e:
                logger.warning(f"FaceNet failed: {e}")
        
        # 2. Try DeepFace with FaceNet model
        if 'deepface_facenet' in self.recognition_methods:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                result = self.DeepFace.represent(
                    img_path=rgb_face,
                    model_name='Facenet',
                    detector_backend='skip',
                    enforce_detection=False
                )
                if result:
                    embedding = np.array(result[0]['embedding'])
                    all_encodings.append(embedding / np.linalg.norm(embedding))
                    logger.info("DeepFace FaceNet encoding successful")
            except Exception as e:
                logger.warning(f"DeepFace FaceNet failed: {e}")
        
        # 3. Try DeepFace with ResNet model (VGG-Face)
        if 'resnet' in self.recognition_methods:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                result = self.DeepFace.represent(
                    img_path=rgb_face,
                    model_name='VGG-Face',
                    detector_backend='skip',
                    enforce_detection=False
                )
                if result:
                    embedding = np.array(result[0]['embedding'])
                    all_encodings.append(embedding / np.linalg.norm(embedding))
                    logger.info("DeepFace ResNet (VGG-Face) encoding successful")
            except Exception as e:
                logger.warning(f"ResNet failed: {e}")
        
        # 4. Fallback to our robust custom feature extractor
        if not all_encodings:
            logger.info("Falling back to enhanced CNN features")
            cnn_features = self._get_enhanced_cnn_features(face_img)
            if cnn_features is not None:
                all_encodings.append(cnn_features)

        if not all_encodings:
            logger.error("All encoding methods failed.")
            return None

        # Combine all successful encodings by averaging them
        # This creates a more robust "ensemble" feature vector
        final_encoding = np.mean(all_encodings, axis=0)
        final_encoding_norm = final_encoding / np.linalg.norm(final_encoding)
        logger.info(f"Created final ensemble encoding from {len(all_encodings)} models. Shape: {final_encoding_norm.shape}")
        return final_encoding_norm
    
    def _get_cnn_features(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Fallback to a simpler OpenCV feature extraction if enhanced fails."""
        try:
            face_resized = cv2.resize(face_img, (64, 64))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            face_normalized = cv2.equalizeHist(face_gray)
            encoding = face_normalized.flatten().astype(np.float32) / 255.0
            norm = np.linalg.norm(encoding)
            return encoding / norm if norm > 0 else encoding
        except Exception as e:
            logger.error(f"Simple CNN feature fallback failed: {e}")
            return None
    
    def _get_enhanced_cnn_features(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Enhanced CNN-based feature extraction for robust recognition"""
        try:
            # Multiple preprocessing versions
            face_versions = self._create_face_versions(face_img)
            all_features = []
            
            for version_name, face_version in face_versions.items():
                try:
                    # Resize and normalize
                    face_resized = cv2.resize(face_version, (128, 128))
                    face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
                    face_normalized = face_gray.astype(np.float32) / 255.0
                    
                    version_features = []
                    
                    # Enhanced edge detection
                    sobel_x = cv2.Sobel(face_normalized, cv2.CV_32F, 1, 0, ksize=3)
                    sobel_y = cv2.Sobel(face_normalized, cv2.CV_32F, 0, 1, ksize=3)
                    laplacian = cv2.Laplacian(face_normalized, cv2.CV_32F)
                    
                    # Statistical features from multiple filters
                    for filtered_img in [sobel_x, sobel_y, laplacian]:
                        version_features.extend([
                            np.mean(filtered_img), np.std(filtered_img),
                            np.max(filtered_img), np.min(filtered_img),
                            np.percentile(filtered_img, 25), np.percentile(filtered_img, 75)
                        ])
                    
                    # Enhanced texture features
                    lbp = self._calculate_lbp(face_gray)
                    hist = cv2.calcHist([lbp], [0], None, [256], [0, 256])
                    version_features.extend(hist.flatten()[:64])  # More histogram bins
                    
                    # Gabor filter responses for texture
                    gabor_responses = self._extract_gabor_features(face_normalized)
                    version_features.extend(gabor_responses)
                    
                    # HOG features for shape
                    hog_features = self._extract_hog_features(face_normalized)
                    version_features.extend(hog_features)
                    
                    all_features.extend(version_features)
                    
                except Exception as e:
                    logger.warning(f"Feature extraction failed for {version_name}: {e}")
                    continue
            
            if all_features:
                encoding = np.array(all_features, dtype=np.float32)
                # L2 normalize
                norm = np.linalg.norm(encoding)
                if norm > 0:
                    encoding = encoding / norm
                logger.info(f"Enhanced CNN features: {encoding.shape}")
                return encoding
                
        except Exception as e:
            logger.error(f"Enhanced CNN feature extraction failed: {e}")
        
        return None
    
    def _create_face_versions(self, face_img: np.ndarray) -> dict:
        """Create multiple versions of face for robust encoding"""
        versions = {}
        
        # Original face
        versions['original'] = face_img.copy()
        
        # Enhanced contrast
        lab = cv2.cvtColor(face_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        versions['enhanced'] = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Normalized lighting
        normalized = cv2.convertScaleAbs(face_img, alpha=1.2, beta=10)
        versions['normalized'] = normalized
        
        # Denoised version
        try:
            denoised = cv2.fastNlMeansDenoisingColored(face_img, None, 10, 10, 7, 21)
            versions['denoised'] = denoised
        except:
            versions['denoised'] = face_img.copy()
        
        # Sharpened version
        kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
        sharpened = cv2.filter2D(face_img, -1, kernel)
        versions['sharpened'] = sharpened
        
        return versions
    
    def _extract_gabor_features(self, face_gray: np.ndarray) -> List[float]:
        """Extract Gabor filter features for texture analysis"""
        features = []
        try:
            # Multiple Gabor filters with different orientations and frequencies
            for theta in [0, 45, 90, 135]:  # Orientations
                for frequency in [0.1, 0.3]:  # Frequencies
                    kernel = cv2.getGaborKernel((21, 21), 5, np.radians(theta), 
                                              2*np.pi*frequency, 0.5, 0, ktype=cv2.CV_32F)
                    filtered = cv2.filter2D(face_gray, cv2.CV_8UC3, kernel)
                    features.extend([np.mean(filtered), np.std(filtered)])
        except Exception:
            # Fallback features if Gabor fails
            features = [0.0] * 16
        
        return features
    
    def _extract_hog_features(self, face_gray: np.ndarray) -> List[float]:
        """Extract HOG features for shape analysis"""
        try:
            # Simple HOG-like features using gradients
            grad_x = cv2.Sobel(face_gray, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(face_gray, cv2.CV_32F, 0, 1, ksize=3)
            
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            orientation = np.arctan2(grad_y, grad_x)
            
            # Create histogram of oriented gradients
            hist, _ = np.histogram(orientation.flatten(), bins=9, range=(-np.pi, np.pi), 
                                 weights=magnitude.flatten())
            
            # Normalize
            hist = hist / (np.linalg.norm(hist) + 1e-7)
            
            return hist.tolist()
            
        except Exception:
            return [0.0] * 9
    
    def _calculate_encoding_confidence(self, encoding: np.ndarray) -> float:
        """Calculate confidence score for face encoding quality"""
        try:
            # Normalize encoding
            norm = np.linalg.norm(encoding)
            if norm == 0:
                return 0.0
            
            normalized = encoding / norm
            
            # Calculate metrics for encoding quality
            # 1. Variance (higher is better for distinctive features)
            variance = np.var(normalized)
            
            # 2. Non-zero ratio (more non-zero values indicate richer features)
            non_zero_ratio = np.count_nonzero(normalized) / len(normalized)
            
            # 3. Dynamic range
            dynamic_range = np.max(normalized) - np.min(normalized)
            
            # Combine metrics
            confidence = (variance * 0.4 + non_zero_ratio * 0.3 + dynamic_range * 0.3)
            
            return min(1.0, max(0.0, confidence))
            
        except Exception:
            return 0.5  # Default confidence
    
    def _calculate_lbp(self, image):
        """Local Binary Pattern calculation"""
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
        """Enhanced class photo processing with better face extraction"""
        faces = self.detect_faces_multi(image)
        encodings = []
        
        logger.info(f"Processing {len(faces)} detected faces")
        
        for i, (x, y, w, h) in enumerate(faces):
            if w < 25 or h < 25:  # Allow smaller faces
                logger.info(f"Skipping small face {i+1}: {w}x{h}")
                continue
            
            # Extract face region with adaptive padding
            padding = max(10, min(w, h) // 4)  # Adaptive padding based on face size
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding) # Corrected from x1
            y2 = min(image.shape[0], y + h + padding) # Corrected from y1
            
            face_img = image[y1:y2, x1:x2]
            
            if face_img.size > 0 and face_img.shape[0] > 20 and face_img.shape[1] > 20:
                # Directly call the encoding function for the cropped face
                encoding = self.get_face_encoding_multi(face_img)
                
                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"Successfully encoded face {i+1} (size: {w}x{h})")
                else:
                    logger.warning(f"Failed to encode face {i+1} (size: {w}x{h})")
        
        logger.info(f"Successfully extracted {len(encodings)} encodings from {len(faces)} detected faces")
        
        # If we got significantly fewer encodings than faces, log warning
        if len(faces) > 0 and len(encodings) < len(faces) * 0.7:
            logger.warning(f"Low encoding success rate: {len(encodings)}/{len(faces)} faces encoded")
        
        return encodings
    
    def compare_faces_advanced(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Ultra-robust face comparison for any angle/background/lighting"""
        try:
            if len(encoding1) != len(encoding2):
                logger.warning(f"Encoding length mismatch: {len(encoding1)} vs {len(encoding2)}")
                return 0.0
            
            # Ensure arrays are float32
            enc1 = np.array(encoding1, dtype=np.float32)
            enc2 = np.array(encoding2, dtype=np.float32)
            
            # L2 normalize
            norm1 = np.linalg.norm(enc1)
            norm2 = np.linalg.norm(enc2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            enc1_norm = enc1 / norm1
            enc2_norm = enc2 / norm2
            
            # Multiple advanced similarity metrics
            similarities = []
            
            # 1. Cosine similarity (most important for face recognition)
            cosine_sim = np.dot(enc1_norm, enc2_norm)
            similarities.append(('cosine', cosine_sim, 0.4))
            
            # 2. Euclidean distance similarity
            euclidean_dist = np.linalg.norm(enc1_norm - enc2_norm)
            euclidean_sim = 1.0 / (1.0 + euclidean_dist)
            similarities.append(('euclidean', euclidean_sim, 0.25))
            
            # 3. Manhattan distance similarity
            manhattan_dist = np.sum(np.abs(enc1_norm - enc2_norm))
            manhattan_sim = 1.0 / (1.0 + manhattan_dist)
            similarities.append(('manhattan', manhattan_sim, 0.15))
            
            # 4. Correlation coefficient
            try:
                correlation = np.corrcoef(enc1_norm, enc2_norm)[0, 1]
                if not np.isnan(correlation):
                    similarities.append(('correlation', abs(correlation), 0.1))
            except:
                pass
            
            # 5. Chi-square similarity for histogram-like features
            try:
                # Ensure positive values for chi-square
                enc1_pos = np.abs(enc1_norm) + 1e-10
                enc2_pos = np.abs(enc2_norm) + 1e-10
                chi2_dist = np.sum((enc1_pos - enc2_pos)**2 / (enc1_pos + enc2_pos))
                chi2_sim = 1.0 / (1.0 + chi2_dist)
                similarities.append(('chi2', chi2_sim, 0.1))
            except:
                pass
            
            # Weighted combination with adaptive thresholding
            total_weight = sum(weight for _, _, weight in similarities)
            if total_weight == 0:
                return 0.0
            
            combined_score = sum(sim * weight for _, sim, weight in similarities) / total_weight
            
            # Advanced score normalization for different conditions
            # Convert to 0-1 range with condition-aware scaling
            if combined_score > 0.8:  # High similarity - likely same person
                score = 0.7 + (combined_score - 0.8) * 1.5  # Boost high scores
            elif combined_score > 0.6:  # Medium similarity - possible match
                score = 0.4 + (combined_score - 0.6) * 1.5  # Moderate boost
            else:  # Low similarity - likely different person
                score = combined_score * 0.67  # Reduce low scores
            
            # Ensure score is in valid range
            score = max(0.0, min(1.0, score))
            
            # Additional validation for edge cases
            if score > 0.95:  # Very high scores need validation
                # Check if encodings are too similar (possible duplicate)
                if np.allclose(enc1_norm, enc2_norm, rtol=1e-3):
                    logger.warning("Encodings are nearly identical - possible duplicate")
                    score = 0.99  # Cap at 99% to indicate near-perfect match
            
            logger.debug(f"Similarity breakdown: {[(name, f'{sim:.3f}') for name, sim, _ in similarities]}, Final: {score:.3f}")
            
            return float(score)
            
        except Exception as e:
            logger.error(f"Advanced face comparison failed: {e}")
            return 0.0
    
    def train_classifiers(self, encodings: List[np.ndarray], labels: List[str]):
        """Train SVM and KNN classifiers"""
        if len(encodings) < 2:
            logger.warning("Not enough data to train classifiers")
            return
        
        X = np.array(encodings)
        y = np.array(labels)
        
        # Train SVM
        self.svm_classifier = SVC(kernel='rbf', probability=True)
        self.svm_classifier.fit(X, y)
        
        # Train KNN
        self.knn_classifier = KNeighborsClassifier(n_neighbors=min(3, len(set(labels))))
        self.knn_classifier.fit(X, y)
        
        logger.info("SVM and KNN classifiers trained")
    
    def predict_with_classifiers(self, encoding: np.ndarray) -> Tuple[str, float]:
        """Predict using trained classifiers"""
        if self.svm_classifier is None:
            return "unknown", 0.0
        
        try:
            # SVM prediction
            svm_proba = self.svm_classifier.predict_proba([encoding])[0]
            svm_pred = self.svm_classifier.classes_[np.argmax(svm_proba)]
            svm_conf = np.max(svm_proba)
            
            # KNN prediction
            knn_proba = self.knn_classifier.predict_proba([encoding])[0]
            knn_pred = self.knn_classifier.classes_[np.argmax(knn_proba)]
            knn_conf = np.max(knn_proba)
            
            # Combine predictions
            if svm_pred == knn_pred and svm_conf > 0.6 and knn_conf > 0.6:
                return svm_pred, (svm_conf + knn_conf) / 2
            
            return "unknown", 0.0
            
        except Exception as e:
            logger.error(f"Classifier prediction failed: {e}")
            return "unknown", 0.0
    
    # Compatibility methods
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        return self.get_face_encoding_multi(image)
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        return self.compare_faces_advanced(encoding1, encoding2)