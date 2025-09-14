import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProfessionalFaceSystem:
    def __init__(self):
        self.detectors = {}
        self.recognizers = {}
        self._init_detectors()
        self._init_recognizers()
        logger.info("Professional Face System initialized")
    
    def _init_detectors(self):
        """Initialize face detectors in order of preference"""
        # MTCNN (primary)
        try:
            from mtcnn import MTCNN
            self.detectors['mtcnn'] = MTCNN()
            logger.info("MTCNN loaded")
        except:
            logger.warning("MTCNN not available")
        
        # Haar Cascades (fallback)
        try:
            self.detectors['haar'] = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            logger.info("Haar Cascades loaded")
        except:
            logger.error("No face detectors available")
    
    def _init_recognizers(self):
        """Initialize face recognizers"""
        # ArcFace via InsightFace
        try:
            import insightface
            self.recognizers['arcface'] = insightface.app.FaceAnalysis()
            self.recognizers['arcface'].prepare(ctx_id=0, det_size=(640, 640))
            logger.info("ArcFace (InsightFace) loaded")
        except:
            logger.warning("ArcFace not available")
        
        # FaceNet
        try:
            from deepface import DeepFace
            self.recognizers['facenet'] = DeepFace
            logger.info("FaceNet loaded")
        except:
            logger.warning("FaceNet not available")
    
    def detect_faces_multi(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Multi-tier face detection"""
        # Try MTCNN first
        if 'mtcnn' in self.detectors:
            try:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = self.detectors['mtcnn'].detect_faces(rgb_image)
                if result:
                    face_list = []
                    for face in result:
                        if face['confidence'] > 0.8:
                            x, y, w, h = face['box']
                            face_list.append((int(x), int(y), int(w), int(h)))
                    if face_list:
                        logger.info(f"MTCNN detected {len(face_list)} faces")
                        return face_list
            except Exception as e:
                logger.warning(f"MTCNN failed: {e}")
        
        # Fallback to Haar Cascades
        if 'haar' in self.detectors:
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                faces = self.detectors['haar'].detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                )
                if len(faces) > 0:
                    face_list = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
                    logger.info(f"Haar Cascades detected {len(face_list)} faces")
                    return face_list
            except Exception as e:
                logger.warning(f"Haar Cascades failed: {e}")
        
        logger.warning("No faces detected by any method")
        return []
    
    def get_face_encoding_multi(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract face encoding using ensemble method"""
        faces = self.detect_faces_multi(image)
        if not faces:
            return None
        
        # Use largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # Extract face region
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_img = image[y1:y2, x1:x2]
        if face_img.size == 0:
            return None
        
        encodings = []
        
        # ArcFace encoding
        if 'arcface' in self.recognizers:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                faces = self.recognizers['arcface'].get(rgb_face)
                if faces:
                    encoding = faces[0].embedding
                    encodings.append(('arcface', encoding))
                    logger.info("ArcFace encoding extracted")
            except Exception as e:
                logger.warning(f"ArcFace encoding failed: {e}")
        
        # FaceNet encoding
        if 'facenet' in self.recognizers:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                embedding = self.recognizers['facenet'].represent(
                    img_path=rgb_face,
                    model_name='Facenet',
                    detector_backend='skip',
                    enforce_detection=False
                )
                if embedding:
                    encoding = np.array(embedding[0]['embedding'])
                    encodings.append(('facenet', encoding))
                    logger.info("FaceNet encoding extracted")
            except Exception as e:
                logger.warning(f"FaceNet encoding failed: {e}")
        
        if encodings:
            # Return ensemble encoding (concatenated)
            combined = np.concatenate([enc[1] for enc in encodings])
            return combined / np.linalg.norm(combined)
        
        return None
    
    def compare_faces_advanced(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Ensemble voting for face comparison"""
        try:
            if len(encoding1) != len(encoding2):
                return 0.0
            
            # Normalize encodings
            enc1 = encoding1 / np.linalg.norm(encoding1)
            enc2 = encoding2 / np.linalg.norm(encoding2)
            
            # Split encodings if they're concatenated
            if len(enc1) > 512:  # Likely concatenated
                mid = len(enc1) // 2
                arcface1, facenet1 = enc1[:mid], enc1[mid:]
                arcface2, facenet2 = enc2[:mid], enc2[mid:]
                
                # Individual similarities
                arcface_sim = np.dot(arcface1, arcface2)
                facenet_sim = np.dot(facenet1, facenet2)
                
                # Ensemble voting (weighted average)
                ensemble_score = 0.6 * arcface_sim + 0.4 * facenet_sim
            else:
                # Single model similarity
                ensemble_score = np.dot(enc1, enc2)
            
            # Convert to 0-1 range
            score = (ensemble_score + 1) / 2
            return max(0.0, min(1.0, score))
            
        except Exception as e:
            logger.error(f"Face comparison failed: {e}")
            return 0.0
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process class photo with professional detection"""
        faces = self.detect_faces_multi(image)
        encodings = []
        
        logger.info(f"Processing {len(faces)} detected faces")
        
        for i, (x, y, w, h) in enumerate(faces):
            if w < 30 or h < 30:
                continue
            
            # Extract face with padding
            padding = 15
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            face_img = image[y1:y2, x1:x2]
            
            if face_img.size > 0:
                encoding = self._extract_single_encoding(face_img)
                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"Encoded face {i+1}")
        
        logger.info(f"Extracted {len(encodings)} encodings")
        return encodings
    
    def _extract_single_encoding(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Extract encoding from single face"""
        encodings = []
        
        # ArcFace
        if 'arcface' in self.recognizers:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                faces = self.recognizers['arcface'].get(rgb_face)
                if faces:
                    encodings.append(faces[0].embedding)
            except:
                pass
        
        # FaceNet
        if 'facenet' in self.recognizers:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                embedding = self.recognizers['facenet'].represent(
                    img_path=rgb_face,
                    model_name='Facenet',
                    detector_backend='skip',
                    enforce_detection=False
                )
                if embedding:
                    encodings.append(np.array(embedding[0]['embedding']))
            except:
                pass
        
        if encodings:
            combined = np.concatenate(encodings)
            return combined / np.linalg.norm(combined)
        
        return None
    
    # Compatibility methods
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        return self.get_face_encoding_multi(image)
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        return self.compare_faces_advanced(encoding1, encoding2)