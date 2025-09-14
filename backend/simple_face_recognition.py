import cv2
import numpy as np
import os

class SimpleFaceRecognition:
    def __init__(self):
        # Load OpenCV face detector
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        print("Simple Face Recognition initialized with OpenCV")
    
    def detect_faces(self, image):
        """Enhanced face detection using OpenCV Haar Cascade"""
        # Preprocess image
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced_gray = clahe.apply(gray)
        
        # Multiple detection passes for group photos
        all_faces = set()
        
        # Detection configurations optimized for group photos
        detection_configs = [
            {'image': enhanced_gray, 'scale': 1.05, 'neighbors': 3, 'minSize': (25, 25)},
            {'image': enhanced_gray, 'scale': 1.1, 'neighbors': 4, 'minSize': (30, 30)},
            {'image': enhanced_gray, 'scale': 1.15, 'neighbors': 3, 'minSize': (35, 35)},
            {'image': gray, 'scale': 1.1, 'neighbors': 3, 'minSize': (25, 25)},
            {'image': gray, 'scale': 1.2, 'neighbors': 4, 'minSize': (20, 20)},
            {'image': gray, 'scale': 1.05, 'neighbors': 2, 'minSize': (20, 20)},  # Very sensitive
        ]
        
        for config in detection_configs:
            detected = self.face_cascade.detectMultiScale(
                config['image'], 
                scaleFactor=config['scale'], 
                minNeighbors=config['neighbors'], 
                minSize=config['minSize'],
                maxSize=(400, 400),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            # Add unique faces (avoid duplicates)
            for (x, y, w, h) in detected:
                face_tuple = (int(x), int(y), int(w), int(h))
                # Check for significant overlap with existing faces
                is_duplicate = False
                for existing_face in all_faces:
                    ex, ey, ew, eh = existing_face
                    # Calculate overlap percentage
                    overlap_x = max(0, min(x + w, ex + ew) - max(x, ex))
                    overlap_y = max(0, min(y + h, ey + eh) - max(y, ey))
                    overlap_area = overlap_x * overlap_y
                    face_area = w * h
                    existing_area = ew * eh
                    
                    # If overlap is more than 30% of smaller face, consider duplicate
                    if overlap_area > 0.3 * min(face_area, existing_area):
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    all_faces.add(face_tuple)
        
        faces = list(all_faces)
        
        print(f"Simple detection found {len(faces)} unique faces from multiple passes")
        return faces
    
    def get_face_encoding(self, image):
        """Extract simple face features using OpenCV"""
        faces = self.detect_faces(image)
        if len(faces) > 0:
            # Use largest face
            largest_face = max(faces, key=lambda x: x[2] * x[3])
            x, y, w, h = largest_face
            face_roi = image[y:y+h, x:x+w]
            # Resize to standard size and flatten as simple encoding
            face_resized = cv2.resize(face_roi, (100, 100))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            encoding = face_gray.flatten().astype(np.float32)
            # Normalize
            return encoding / np.linalg.norm(encoding)
        return None
    
    def process_class_photo(self, image):
        """Enhanced class photo processing with better face extraction"""
        faces = self.detect_faces(image)
        face_encodings = []
        
        print(f"Simple recognition detected {len(faces)} faces")
        
        for i, (x, y, w, h) in enumerate(faces):
            if w > 20 and h > 20:  # Allow smaller faces
                # Extract face with padding
                padding = max(5, min(w, h) // 6)
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(image.shape[1], x + w + padding)
                y2 = min(image.shape[0], y + h + padding)
                
                face_roi = image[y1:y2, x1:x2]
                
                if face_roi.size > 0:
                    # Resize to standard size
                    face_resized = cv2.resize(face_roi, (100, 100))
                    face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
                    
                    # Enhance face image
                    face_enhanced = cv2.equalizeHist(face_gray)
                    
                    # Create encoding
                    encoding = face_enhanced.flatten().astype(np.float32)
                    
                    # Normalize encoding
                    norm = np.linalg.norm(encoding)
                    if norm > 0:
                        encoding = encoding / norm
                        face_encodings.append(encoding)
                        print(f"Encoded face {i+1} successfully")
        
        print(f"Successfully extracted {len(face_encodings)} encodings")
        return face_encodings
    
    def compare_faces(self, encoding1, encoding2):
        """Enhanced face comparison for large student datasets"""
        try:
            # Ensure same length
            if len(encoding1) != len(encoding2):
                return 0.0
            
            # Convert to numpy arrays
            enc1 = np.array(encoding1, dtype=np.float32)
            enc2 = np.array(encoding2, dtype=np.float32)
            
            # Normalize encodings
            norm1 = np.linalg.norm(enc1)
            norm2 = np.linalg.norm(enc2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            enc1_norm = enc1 / norm1
            enc2_norm = enc2 / norm2
            
            # Multiple similarity metrics
            # 1. Cosine similarity
            cosine_sim = np.dot(enc1_norm, enc2_norm)
            
            # 2. Euclidean distance similarity
            euclidean_dist = np.linalg.norm(enc1_norm - enc2_norm)
            euclidean_sim = 1.0 / (1.0 + euclidean_dist)
            
            # 3. Correlation
            correlation = np.corrcoef(enc1_norm, enc2_norm)[0, 1]
            if np.isnan(correlation):
                correlation = 0.0
            
            # Weighted combination
            combined_score = (
                0.6 * cosine_sim +
                0.3 * euclidean_sim +
                0.1 * abs(correlation)
            )
            
            # Convert to 0-1 range with stricter scaling
            score = (combined_score + 1) / 2
            score = max(0.0, min(1.0, score))
            
            # Penalty for low-quality matches in large datasets
            if score < 0.6:
                score *= 0.7
            
            return score
            
        except Exception as e:
            print(f"Face comparison error: {e}")
            return 0.0