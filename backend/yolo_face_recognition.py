import cv2
import numpy as np
import torch
from ultralytics import YOLO
from deepface import DeepFace
import os
import logging
from typing import List, Tuple, Optional
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class YOLOFaceRecognition:
    def __init__(self):
        """Initialize YOLO face detection and DeepFace recognition"""
        try:
            # Initialize YOLOv8 for face detection
            self.yolo_model = YOLO('yolov8n-face.pt')  # Lightweight face detection model
            logger.info("YOLOv8 face detection model loaded successfully")
        except Exception as e:
            logger.warning(f"YOLOv8 face model not found, using fallback: {e}")
            try:
                # Fallback to general YOLOv8 model
                self.yolo_model = YOLO('yolov8n.pt')
                logger.info("YOLOv8 general model loaded as fallback")
            except Exception as e2:
                logger.error(f"Failed to load YOLO model: {e2}")
                self.yolo_model = None
        
        # DeepFace configuration
        self.face_recognition_model = 'Facenet'  # Options: VGG-Face, Facenet, OpenFace, DeepFace
        self.detector_backend = 'opencv'  # Options: opencv, ssd, dlib, mtcnn, retinaface
        
        # Face detection confidence threshold
        self.confidence_threshold = 0.5
        self.recognition_threshold = 0.6
        
        logger.info("YOLO Face Recognition system initialized")
    
    def detect_faces_yolo(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces using YOLOv8
        Returns list of bounding boxes (x, y, w, h)
        """
        if self.yolo_model is None:
            return self._fallback_face_detection(image)
        
        try:
            # Run YOLO inference
            results = self.yolo_model(image, conf=self.confidence_threshold, verbose=False)
            
            faces = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        
                        # Convert to (x, y, w, h) format
                        x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                        
                        # Filter by confidence and reasonable face size
                        if confidence > self.confidence_threshold and w > 30 and h > 30:
                            faces.append((x, y, w, h))
            
            logger.info(f"YOLO detected {len(faces)} faces")
            return faces
            
        except Exception as e:
            logger.error(f"YOLO face detection failed: {e}")
            return self._fallback_face_detection(image)
    
    def _fallback_face_detection(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Fallback face detection using OpenCV Haar Cascades"""
        try:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
            logger.info(f"OpenCV detected {len(faces)} faces (fallback)")
            return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]
        except Exception as e:
            logger.error(f"Fallback face detection failed: {e}")
            return []
    
    def extract_face_encoding(self, image: np.ndarray, face_box: Optional[Tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        """
        Extract face encoding using DeepFace/FaceNet
        """
        try:
            if face_box:
                # Crop face from image
                x, y, w, h = face_box
                # Add padding around face
                padding = 20
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(image.shape[1], x + w + padding)
                y2 = min(image.shape[0], y + h + padding)
                
                face_img = image[y1:y2, x1:x2]
            else:
                face_img = image
            
            # Ensure face image is valid
            if face_img.size == 0 or face_img.shape[0] < 10 or face_img.shape[1] < 10:
                return None
            
            # Use DeepFace to extract embeddings
            embedding = DeepFace.represent(
                img_path=face_img,
                model_name=self.face_recognition_model,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            if embedding and len(embedding) > 0:
                return np.array(embedding[0]['embedding'])
            
        except Exception as e:
            logger.error(f"Face encoding extraction failed: {e}")
            # Fallback to simple feature extraction
            return self._simple_face_encoding(image, face_box)
        
        return None
    
    def _simple_face_encoding(self, image: np.ndarray, face_box: Optional[Tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        """Simple fallback face encoding using OpenCV"""
        try:
            if face_box:
                x, y, w, h = face_box
                face_img = image[y:y+h, x:x+w]
            else:
                face_img = image
            
            # Resize and normalize
            face_resized = cv2.resize(face_img, (128, 128))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            
            # Apply histogram equalization
            face_eq = cv2.equalizeHist(face_gray)
            
            # Extract features using LBP (Local Binary Patterns)
            lbp = self._calculate_lbp(face_eq)
            
            return lbp.flatten().astype(np.float32)
            
        except Exception as e:
            logger.error(f"Simple face encoding failed: {e}")
            return None
    
    def _calculate_lbp(self, image: np.ndarray, radius: int = 3, n_points: int = 24) -> np.ndarray:
        """Calculate Local Binary Pattern features"""
        def get_pixel(img, center, x, y):
            new_value = 0
            try:
                if img[x][y] >= center:
                    new_value = 1
            except:
                pass
            return new_value
        
        lbp = np.zeros_like(image)
        for i in range(radius, image.shape[0] - radius):
            for j in range(radius, image.shape[1] - radius):
                center = image[i][j]
                val = 0
                val |= get_pixel(image, center, i-1, j-1) << 7
                val |= get_pixel(image, center, i-1, j) << 6
                val |= get_pixel(image, center, i-1, j+1) << 5
                val |= get_pixel(image, center, i, j+1) << 4
                val |= get_pixel(image, center, i+1, j+1) << 3
                val |= get_pixel(image, center, i+1, j) << 2
                val |= get_pixel(image, center, i+1, j-1) << 1
                val |= get_pixel(image, center, i, j-1) << 0
                lbp[i][j] = val
        
        return lbp
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """
        Compare two face encodings and return similarity score
        Returns value between 0 and 1 (1 = identical)
        """
        try:
            # Normalize encodings
            encoding1_norm = encoding1 / (np.linalg.norm(encoding1) + 1e-8)
            encoding2_norm = encoding2 / (np.linalg.norm(encoding2) + 1e-8)
            
            # Calculate cosine similarity
            similarity = np.dot(encoding1_norm, encoding2_norm)
            
            # Convert to 0-1 range
            similarity = (similarity + 1) / 2
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Face comparison failed: {e}")
            return 0.0
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Process class photo and extract face encodings for all detected faces
        """
        # Detect faces using YOLO
        face_boxes = self.detect_faces_yolo(image)
        
        face_encodings = []
        for face_box in face_boxes:
            encoding = self.extract_face_encoding(image, face_box)
            if encoding is not None:
                face_encodings.append(encoding)
        
        logger.info(f"Extracted {len(face_encodings)} face encodings from class photo")
        return face_encodings
    
    def match_student_in_class(self, student_encodings: List[np.ndarray], class_encodings: List[np.ndarray]) -> Tuple[bool, float]:
        """
        Check if student is present in class photo
        Returns (is_present, best_match_score)
        """
        if not student_encodings or not class_encodings:
            return False, 0.0
        
        best_score = 0.0
        
        for student_encoding in student_encodings:
            for class_encoding in class_encodings:
                score = self.compare_faces(student_encoding, class_encoding)
                best_score = max(best_score, score)
                
                # If we find a good match, student is present
                if score > self.recognition_threshold:
                    logger.info(f"Student match found with score: {score:.3f}")
                    return True, score
        
        logger.info(f"No match found, best score: {best_score:.3f}")
        return False, best_score
    
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Get face encoding for a single face image
        Compatible with existing interface
        """
        # First detect faces
        faces = self.detect_faces_yolo(image)
        
        if len(faces) > 0:
            # Use the largest face
            largest_face = max(faces, key=lambda x: x[2] * x[3])
            return self.extract_face_encoding(image, largest_face)
        else:
            # Try to extract from whole image
            return self.extract_face_encoding(image)
    
    def detect_faces_yolo_compatible(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Detect faces and return encodings (compatible with existing interface)
        """
        return self.process_class_photo(image)
    
    def match_face_in_image(self, known_encoding: np.ndarray, detected_encodings: List[np.ndarray]) -> bool:
        """
        Check if known face matches any detected face (compatible with existing interface)
        """
        if not detected_encodings:
            return False
        
        for encoding in detected_encodings:
            score = self.compare_faces(known_encoding, encoding)
            if score > self.recognition_threshold:
                return True
        
        return False