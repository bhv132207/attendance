import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnterpriseFaceSystem:
    def __init__(self):
        self.recognition_threshold = 0.25  # Very low for registered students
        self.detectors = {}
        self.recognizers = {}
        self._init_detectors()
        self._init_recognizers()
        
    def _init_detectors(self):
        """Initialize face detection models"""
        # 1. RetinaFace (Primary)
        try:
            from retinaface import RetinaFace
            self.detectors['retinaface'] = RetinaFace
            logger.info("✓ RetinaFace loaded")
        except Exception as e:
            logger.warning(f"RetinaFace failed: {e}")
        
        # 2. MTCNN (Secondary)
        try:
            from mtcnn import MTCNN
            self.detectors['mtcnn'] = MTCNN()
            logger.info("✓ MTCNN loaded")
        except Exception as e:
            logger.warning(f"MTCNN failed: {e}")
        
        # 3. OpenCV (Fallback)
        try:
            self.detectors['opencv'] = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            logger.info("✓ OpenCV loaded")
        except Exception as e:
            logger.error(f"OpenCV failed: {e}")
    
    def _init_recognizers(self):
        """Initialize face recognition models"""
        # 1. ArcFace (Primary)
        try:
            import insightface
            self.recognizers['arcface'] = insightface.app.FaceAnalysis(
                providers=['CPUExecutionProvider']
            )
            self.recognizers['arcface'].prepare(ctx_id=0, det_size=(640, 640))
            logger.info("✓ ArcFace loaded")
        except Exception as e:
            logger.warning(f"ArcFace failed: {e}")
        
        # 2. FaceNet (Secondary)
        try:
            from facenet_pytorch import MTCNN as FaceNetMTCNN, InceptionResnetV1
            self.recognizers['facenet_detector'] = FaceNetMTCNN(
                image_size=160, margin=0, min_face_size=20,
                thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True
            )
            self.recognizers['facenet'] = InceptionResnetV1(pretrained='vggface2').eval()
            logger.info("✓ FaceNet loaded")
        except Exception as e:
            logger.warning(f"FaceNet failed: {e}")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Multi-tier face detection"""
        faces = []
        
        # Tier 1: RetinaFace
        if 'retinaface' in self.detectors:
            try:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                detections = self.detectors['retinaface'].detect_faces(rgb_image)
                
                # The retina-face library returns a dictionary where each value is a face detection
                if isinstance(detections, dict):
                    for face_key in detections:
                        detection = detections[face_key]
                        x1, y1, x2, y2 = detection['facial_area']
                        confidence = detection.get('score', 0.0)
                        if confidence > 0.5:
                            faces.append((int(x1), int(y1), int(x2-x1), int(y2-y1)))
                
                if faces:
                    logger.info(f"RetinaFace detected {len(faces)} faces")
                    return self._remove_duplicates(faces)
            except Exception as e:
                logger.warning(f"RetinaFace failed: {e}")
        
        # Tier 2: MTCNN
        if 'mtcnn' in self.detectors and not faces:
            try:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                detections = self.detectors['mtcnn'].detect_faces(rgb_image)
                
                for detection in detections:
                    if detection['confidence'] > 0.6:
                        x, y, w, h = detection['box']
                        faces.append((x, y, w, h))

            except Exception as e:
                logger.warning(f"MTCNN failed: {e}")
        
        if faces:
            logger.info(f"MTCNN detected {len(faces)} faces")
            return self._remove_duplicates(faces)

        # Tier 3: OpenCV
        if 'opencv' in self.detectors and not faces:
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                
                configs = [
                    {'scaleFactor': 1.05, 'minNeighbors': 2, 'minSize': (30, 30)},
                    {'scaleFactor': 1.1, 'minNeighbors': 3, 'minSize': (40, 40)},
                    {'scaleFactor': 1.2, 'minNeighbors': 4, 'minSize': (50, 50)}
                ]
                
                all_faces = []
                for config in configs:
                    detected = self.detectors['opencv'].detectMultiScale(gray, **config)
                    all_faces.extend(detected)
                
                faces = self._remove_duplicates(all_faces)
                if faces:
                    logger.info(f"OpenCV detected {len(faces)} faces")
                    
            except Exception as e:
                logger.error(f"OpenCV failed: {e}")
        
        return faces
    
    def _remove_duplicates(self, faces_list):
        """Remove overlapping detections"""
        if not faces_list:
            return []
        
        faces = [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces_list]
        unique = []
        
        for face in faces:
            x, y, w, h = face
            duplicate = False
            
            for existing in unique:
                ex, ey, ew, eh = existing
                
                overlap_x = max(0, min(x + w, ex + ew) - max(x, ex))
                overlap_y = max(0, min(y + h, ey + eh) - max(y, ey))
                overlap_area = overlap_x * overlap_y
                
                if overlap_area > 0.3 * min(w * h, ew * eh):
                    duplicate = True
                    break
            
            if not duplicate:
                unique.append(face)
        
        return unique
    
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Get face encoding using ensemble approach"""
        faces = self.detect_faces(image)
        if not faces:
            return None
        
        # Use largest face
        largest = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest
        
        # Extract with padding
        pad = int(min(w, h) * 0.2)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(image.shape[1], x + w + pad)
        y2 = min(image.shape[0], y + h + pad)
        
        face_img = image[y1:y2, x1:x2]
        if face_img.size == 0:
            return None
        
        encodings = []
        
        # ArcFace encoding (70% weight)
        arcface_enc = self._get_arcface_encoding(face_img)
        if arcface_enc is not None:
            encodings.append(('arcface', arcface_enc, 0.7))
        
        # FaceNet encoding (30% weight)
        facenet_enc = self._get_facenet_encoding(face_img)
        if facenet_enc is not None:
            encodings.append(('facenet', facenet_enc, 0.3))
        
        if not encodings:
            # Fallback to simple OpenCV encoding
            return self._get_opencv_encoding(face_img)
        
        # Ensemble combination
        if len(encodings) == 2:
            arc_enc, arc_weight = encodings[0][1], encodings[0][2]
            face_enc, face_weight = encodings[1][1], encodings[1][2]
            
            min_dim = min(len(arc_enc), len(face_enc))
            arc_enc = arc_enc[:min_dim]
            face_enc = face_enc[:min_dim]
            
            ensemble = arc_weight * arc_enc + face_weight * face_enc
            logger.info("Ensemble encoding created")
            return ensemble
        else:
            return encodings[0][1]
    
    def _get_arcface_encoding(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Get ArcFace encoding"""
        if 'arcface' not in self.recognizers:
            return None
        
        try:
            rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            faces = self.recognizers['arcface'].get(rgb_face)
            
            if faces and len(faces) > 0:
                embedding = faces[0].embedding
                embedding = embedding / np.linalg.norm(embedding)
                logger.info(f"ArcFace encoding: {embedding.shape}")
                return embedding
                
        except Exception as e:
            logger.warning(f"ArcFace encoding failed: {e}")
        
        return None
    
    def _get_facenet_encoding(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Get FaceNet encoding"""
        if 'facenet' not in self.recognizers:
            return None
        
        try:
            import torch
            from PIL import Image
            
            rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_face)
            
            face_tensor = self.recognizers['facenet_detector'](pil_image)
            
            if face_tensor is not None:
                face_tensor = face_tensor.unsqueeze(0)
                
                with torch.no_grad():
                    embedding = self.recognizers['facenet'](face_tensor)
                    embedding = embedding.cpu().numpy().flatten()
                    embedding = embedding / np.linalg.norm(embedding)
                    logger.info(f"FaceNet encoding: {embedding.shape}")
                    return embedding
                    
        except Exception as e:
            logger.warning(f"FaceNet encoding failed: {e}")
        
        return None
    
    def compare_faces(self, enc1: np.ndarray, enc2: np.ndarray) -> float:
        """Compare face encodings"""
        if enc1 is None or enc2 is None:
            return 0.0
        
        try:
            min_len = min(len(enc1), len(enc2))
            e1 = enc1[:min_len]
            e2 = enc2[:min_len]
            
            # Normalize
            e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 0 else e1
            e2 = e2 / np.linalg.norm(e2) if np.linalg.norm(e2) > 0 else e2
            
            # Cosine similarity
            cosine_sim = np.dot(e1, e2)
            
            # Euclidean similarity
            euclidean_dist = np.linalg.norm(e1 - e2)
            euclidean_sim = 1 / (1 + euclidean_dist)
            
            # Combined similarity
            similarity = 0.7 * cosine_sim + 0.3 * euclidean_sim
            
            logger.info(f"Similarity: {similarity:.3f}")
            return float(max(0, min(1, similarity)))
            
        except Exception as e:
            logger.error(f"Comparison failed: {e}")
            return 0.0
    
    def is_same_person(self, enc1: np.ndarray, enc2: np.ndarray) -> bool:
        """Check if same person"""
        similarity = self.compare_faces(enc1, enc2)
        match = similarity >= self.recognition_threshold
        logger.info(f"Match: {match} (sim: {similarity:.3f})")
        return match
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process class photo"""
        logger.info(f"Processing image: {image.shape}")
        encodings = []
        all_faces = set()

        # --- Multi-pass detection for maximum robustness ---
        # 1. Standard image
        faces_standard = self.detect_faces(image)
        for f in faces_standard: all_faces.add(f)
        logger.info(f"Standard detection found {len(faces_standard)} faces")

        # 2. Enhanced contrast image (for poor lighting)
        try:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            enhanced_lab = cv2.merge((cl, a, b))
            enhanced_image = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            faces_enhanced = self.detect_faces(enhanced_image)
            for f in faces_enhanced: all_faces.add(f)
            logger.info(f"Enhanced contrast detection found {len(faces_enhanced)} faces")
        except Exception as e:
            logger.warning(f"Enhanced contrast processing failed: {e}")

        # 3. Sharpened image (for slightly blurry photos)
        try:
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened_image = cv2.filter2D(image, -1, kernel)
            faces_sharpened = self.detect_faces(sharpened_image)
            for f in faces_sharpened: all_faces.add(f)
            logger.info(f"Sharpened image detection found {len(faces_sharpened)} faces")
        except Exception as e:
            logger.warning(f"Sharpening failed: {e}")

        # Remove duplicates from all passes
        faces = self._remove_duplicates(list(all_faces))
        logger.info(f"Total unique faces detected after all passes: {len(faces)}")
        
        if len(faces) == 0:
            # Try enhanced detection
            try:
                enhanced = cv2.convertScaleAbs(image, alpha=1.2, beta=30)
                faces = self.detect_faces(enhanced)
                logger.info(f"Enhanced detection: {len(faces)} faces")
            except:
                pass

        for i, (x, y, w, h) in enumerate(faces):
            if w < 30 or h < 30:
                continue
                
            pad = int(min(w, h) * 0.2)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(image.shape[1], x + w + pad)
            y2 = min(image.shape[0], y + h + pad)
            
            face_img = image[y1:y2, x1:x2]
            
            if face_img.size > 0:
                # Directly get encoding for the cropped face without re-detection
                arcface_enc = self._get_arcface_encoding(face_img)
                facenet_enc = self._get_facenet_encoding(face_img)
                
                encoding = None
                if arcface_enc is not None and facenet_enc is not None:
                    min_dim = min(len(arcface_enc), len(facenet_enc))
                    arc_enc = arcface_enc[:min_dim]
                    face_enc = facenet_enc[:min_dim]
                    encoding = 0.7 * arc_enc + 0.3 * face_enc
                elif arcface_enc is not None:
                    encoding = arcface_enc
                elif facenet_enc is not None:
                    encoding = facenet_enc

                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"Face {i+1} encoded directly")
        
        logger.info(f"Generated {len(encodings)} encodings")
        return encodings
    
    def _get_opencv_encoding(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Simple OpenCV encoding as fallback"""
        try:
            face_resized = cv2.resize(face_img, (64, 64))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            encoding = face_gray.flatten().astype(np.float32) / 255.0
            
            # Normalize
            norm = np.linalg.norm(encoding)
            if norm > 0:
                encoding = encoding / norm
            
            logger.info(f"OpenCV fallback encoding: {encoding.shape}")
            return encoding
        except Exception as e:
            logger.error(f"OpenCV encoding failed: {e}")
            return None
    
    def check_liveness(self, image: np.ndarray) -> bool:
        """Basic liveness check"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F).var()
            return laplacian > 30
        except:
            return True