import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict
import torch
import torch.nn.functional as F
from base_face_system import BaseFaceSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SOTAFaceSystem(BaseFaceSystem):
    def __init__(self):
        self.recognition_threshold = 0.60  # Balanced threshold for better accuracy
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.backends = []
        self._init_detectors()
        self._init_recognizers()
        
    def _init_detectors(self):
        # RetinaFace (Best detection accuracy)
        try:
            from retinaface import RetinaFace
            self.retinaface = RetinaFace
            self.backends.append('retinaface')
            logger.info("RetinaFace loaded")
        except:
            pass
        
        # DSFD (Dual Shot Face Detector)
        try:
            import insightface
            self.insightface_app = insightface.app.FaceAnalysis(providers=['CPUExecutionProvider'])
            self.insightface_app.prepare(ctx_id=0, det_size=(640, 640))
            self.backends.append('insightface')
            logger.info("InsightFace DSFD loaded")
        except:
            pass
        
        # MTCNN fallback
        try:
            from mtcnn import MTCNN
            self.mtcnn = MTCNN()
            self.backends.append('mtcnn')
            logger.info("MTCNN loaded")
        except:
            pass
        
        logger.info(f"Detection backends: {self.backends}")
    
    def _init_recognizers(self):
        self.recognizers = []
        
        # ArcFace (InsightFace implementation)
        try:
            import insightface
            self.arcface_model = insightface.model_zoo.get_model('arcface_r100_v1')
            self.arcface_model.prepare(ctx_id=0)
            self.recognizers.append('arcface')
            logger.info("ArcFace loaded")
        except:
            pass
        
        # Vision Transformer for face recognition
        try:
            from transformers import ViTFeatureExtractor, ViTModel
            self.vit_extractor = ViTFeatureExtractor.from_pretrained('google/vit-base-patch16-224')
            self.vit_model = ViTModel.from_pretrained('google/vit-base-patch16-224')
            self.vit_model.eval()
            self.recognizers.append('vit')
            logger.info("Vision Transformer loaded")
        except:
            pass
        
        # DeepFace fallback
        try:
            from deepface import DeepFace
            self.DeepFace = DeepFace
            self.recognizers.append('deepface')
            logger.info("DeepFace loaded")
        except:
            pass
        
        logger.info(f"Recognition backends: {self.recognizers}")
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE for better detection in varied lighting."""
        try:
            # Convert to LAB color space to work on luminosity channel
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        except Exception as e:
            logger.warning(f"Could not enhance image contrast: {e}")
            return image # Return original image on failure

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """State-of-the-art face detection"""
        faces = []
        
        # RetinaFace (highest accuracy)
        if 'retinaface' in self.backends:
            try:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                detections = self.retinaface.detect_faces(rgb_image)
                
                for key, detection in detections.items():
                    if detection['score'] > 0.9:
                        area = detection['facial_area']
                        x, y, w, h = area[0], area[1], area[2]-area[0], area[3]-area[1]
                        if w > 80 and h > 80:
                            faces.append((int(x), int(y), int(w), int(h)))
                
                if faces:
                    logger.info(f"RetinaFace detected {len(faces)} faces")
                    return faces
            except Exception as e:
                logger.warning(f"RetinaFace failed: {e}")
        
        # --- Multi-Pass Strategy: If detection is poor, try with enhanced contrast ---
        if len(faces) < 3: # Heuristic: if few faces are found, lighting might be an issue
            logger.info("Initial detection found few faces. Trying again with enhanced contrast...")
            enhanced_image = self._enhance_contrast(image)
            if 'retinaface' in self.backends:
                try:
                    rgb_image = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2RGB)
                    detections = self.retinaface.detect_faces(rgb_image)
                    
                    enhanced_faces = []
                    for key, detection in detections.items():
                        if detection['score'] > 0.85: # Be a bit stricter on enhanced image
                            area = detection['facial_area']
                            x, y, w, h = area[0], area[1], area[2]-area[0], area[3]-area[1]
                            if w > 70 and h > 70:
                                enhanced_faces.append((int(x), int(y), int(w), int(h)))
                    if len(enhanced_faces) > len(faces):
                        logger.info(f"Enhanced contrast detection was better: {len(enhanced_faces)} faces found.")
                        return self._remove_duplicate_faces(faces + enhanced_faces)
                except Exception: pass # Ignore failure on second pass

        # InsightFace DSFD
        if 'insightface' in self.backends and not faces:
            try:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                detections = self.insightface_app.get(rgb_image)
                
                for detection in detections:
                    bbox = detection.bbox.astype(int)
                    x, y, x2, y2 = bbox
                    w, h = x2 - x, y2 - y
                    
                    if w > 80 and h > 80 and detection.det_score > 0.8:
                        faces.append((int(x), int(y), int(w), int(h)))
                
                if faces:
                    logger.info(f"InsightFace detected {len(faces)} faces")
                    return faces
            except Exception as e:
                logger.warning(f"InsightFace failed: {e}")
        
        # MTCNN fallback
        if 'mtcnn' in self.backends and not faces:
            try:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = self.mtcnn.detect_faces(rgb_image)
                
                for face in result:
                    if face['confidence'] > 0.9:
                        x, y, w, h = face['box']
                        if w > 80 and h > 80:
                            faces.append((int(x), int(y), int(w), int(h)))
                
                logger.info(f"MTCNN detected {len(faces)} faces")
            except Exception as e:
                logger.error(f"All detection methods failed: {e}")
        
        return self._remove_duplicate_faces(faces)

    def _get_sota_encoding_from_crop(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """
        Internal helper to get an encoding from an already-cropped face image.
        This avoids re-running detection.
        """
        if face_img.size == 0:
            return None

        # --- UNIFIED ENCODING LOGIC ---
        if 'deepface' in self.recognizers:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                embedding = self.DeepFace.represent(
                    img_path=rgb_face,
                    model_name='ArcFace',
                    detector_backend='skip',
                    enforce_detection=False
                )
                if embedding and len(embedding) > 0:
                    encoding = np.array(embedding[0]['embedding'])
                    logger.info(f"Generated consistent DeepFace ArcFace encoding: {encoding.shape}")
                    return encoding
            except Exception as e:
                logger.warning(f"DeepFace (for consistency) failed: {e}")

        if 'arcface' in self.recognizers:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                face_resized = cv2.resize(rgb_face, (112, 112))
                face_normalized = (face_resized - 127.5) / 128.0
                face_tensor = np.transpose(face_normalized, (2, 0, 1))
                face_tensor = np.expand_dims(face_tensor, axis=0).astype(np.float32)
                embedding = self.arcface_model.get_feat(face_tensor)
                if embedding is not None:
                    logger.info(f"ArcFace encoding: {embedding.shape}")
                    return embedding.flatten()
            except Exception as e:
                logger.warning(f"ArcFace encoding failed: {e}")

        if 'vit' in self.recognizers:
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                inputs = self.vit_extractor(images=rgb_face, return_tensors="pt")
                with torch.no_grad():
                    outputs = self.vit_model(**inputs)
                    embedding = outputs.last_hidden_state.mean(dim=1).squeeze()
                logger.info(f"ViT encoding: {embedding.shape}")
                return embedding.numpy()
            except Exception as e:
                logger.warning(f"ViT encoding failed: {e}")

        return None

    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """State-of-the-art face encoding"""
        faces = self.detect_faces(image)
        if not faces:
            return None
        
        # Use largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # Extract face with optimal padding
        padding = int(min(w, h) * 0.2)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_img = image[y1:y2, x1:x2]
        if face_img.size == 0:
            return None # Should not happen if size > 0
        return self._get_sota_encoding_from_crop(face_img)
    
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process class photo with SOTA methods"""
        faces = self.detect_faces(image)
        encodings = []
        
        logger.info(f"Processing {len(faces)} detected faces with SOTA methods")
        
        for i, (x, y, w, h) in enumerate(faces):
            if w < 80 or h < 80:
                logger.info(f"Skipping face {i+1} due to small size ({w}x{h})")
                continue
                
            face_img = image[y:y+h, x:x+w]
            if face_img.size > 0:
                encoding = self._get_sota_encoding_from_crop(face_img)
                if encoding is not None:
                    encodings.append(encoding)
                    logger.info(f"SOTA encoding extracted for face {i+1}")
        
        logger.info(f"Successfully extracted {len(encodings)} SOTA encodings")
        return encodings
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """State-of-the-art face comparison"""
        try:
            # --- DYNAMIC ENCODING MIGRATION ---
            if len(encoding1) != len(encoding2):
                logger.warning(f"Encoding length mismatch: {len(encoding1)} vs {len(encoding2)}. Cannot compare.")
                
                # Identify which is the old (long) and new (short) encoding
                if len(encoding1) > len(encoding2):
                    long_enc, short_enc = np.array(encoding1, dtype=np.float32), np.array(encoding2, dtype=np.float32)
                else:
                    long_enc, short_enc = np.array(encoding2, dtype=np.float32), np.array(encoding1, dtype=np.float32)

                # Strategy: Reduce the dimensionality of the longer vector to match the shorter one.
                # We can use a simple but effective method like averaging chunks.
                target_len = len(short_enc)
                long_len = len(long_enc)
                
                if long_len % target_len == 0:
                    chunk_size = long_len // target_len
                    # Reshape and average to reduce dimensionality
                    migrated_enc = long_enc.reshape(target_len, chunk_size).mean(axis=1)
                    encoding1, encoding2 = migrated_enc, short_enc
                    logger.info(f"Successfully migrated encoding from {long_len} to {target_len} for comparison.")
                else:
                    # If not perfectly divisible, just truncate (less accurate but better than nothing)
                    encoding1, encoding2 = long_enc[:target_len], short_enc
                    logger.warning("Migration by truncation (less accurate).")

            # Ensure encodings are numpy arrays
            enc1 = np.array(encoding1, dtype=np.float32)
            enc2 = np.array(encoding2, dtype=np.float32)
            
            # L2 normalization (crucial for accurate comparison)
            norm1 = np.linalg.norm(encoding1)
            norm2 = np.linalg.norm(encoding2)
            
            if norm1 == 0 or norm2 == 0:
                logger.warning("One or both encodings have zero norm.")
                return 0.0
            
            enc1_norm = enc1 / norm1
            enc2_norm = enc2 / norm2
            
            # --- Multi-Metric Comparison for Robustness ---
            # 1. Cosine similarity (primary metric for deep learning embeddings)
            cosine_sim = np.dot(enc1_norm, enc2_norm)
            
            # 2. Euclidean distance converted to similarity
            euclidean_dist = np.linalg.norm(enc1_norm - enc2_norm)
            euclidean_sim = 1.0 / (1.0 + euclidean_dist)
            
            # Weighted average for a more stable score
            # Give more weight to cosine similarity as it's standard for these models
            final_score = 0.8 * ((cosine_sim + 1) / 2) + 0.2 * euclidean_sim
            
            logger.info(f"SOTA comparison: cosine={cosine_sim:.3f}, euclidean_sim={euclidean_sim:.3f}, final_score={final_score:.3f}")
            return float(np.clip(final_score, 0, 1))
            
        except Exception as e:
            logger.error(f"SOTA face comparison failed: {e}")
            return 0.0