import cv2
import numpy as np
from deepface import DeepFace
try:
    import mediapipe as mp
    from facenet_pytorch import MTCNN, InceptionResnetV1
    import torch
    from PIL import Image
    ADVANCED_MODE = True
except ImportError:
    ADVANCED_MODE = False
    print("Using basic face recognition mode")

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("YOLO not available, using OpenCV for detection")

class FaceRecognitionService:
    def __init__(self):
        # Initialize YOLO if available
        self.yolo_model = None
        if YOLO_AVAILABLE:
            try:
                self.yolo_model = YOLO('yolov8n-face.pt')
            except:
                try:
                    self.yolo_model = YOLO('yolov8n.pt')
                except:
                    pass
        
        if ADVANCED_MODE:
            # Initialize MediaPipe Face Detection
            self.mp_face_detection = mp.solutions.face_detection
            self.mp_drawing = mp.solutions.drawing_utils
            self.face_detection = self.mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
            
            # Initialize FaceNet
            self.mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20)
            self.resnet = InceptionResnetV1(pretrained='vggface2').eval()
        
        # Always initialize OpenCV Haar Cascades as fallback
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
    def detect_faces_yolo(self, image):
        """Detect faces using available methods and return face encodings"""
        face_encodings = []
        
        if self.yolo_model is not None:
            # Use YOLO if available
            results = self.yolo_model(image)
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        face_crop = image[y1:y2, x1:x2]
                        encoding = self.get_face_encoding(face_crop)
                        if encoding is not None:
                            face_encodings.append(encoding)
        else:
            # Fallback to OpenCV detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            for (x, y, w, h) in faces:
                face_crop = image[y:y+h, x:x+w]
                encoding = self.get_face_encoding(face_crop)
                if encoding is not None:
                    face_encodings.append(encoding)
        
        return face_encodings
    
    def get_face_encoding(self, image):
        """Extract face encoding using available methods"""
        try:
            if ADVANCED_MODE:
                return self._get_advanced_encoding(image)
            else:
                return self._get_basic_encoding(image)
        except Exception as e:
            print(f"Error in face encoding: {e}")
            return None
    
    def _get_advanced_encoding(self, image):
        """Advanced encoding with MediaPipe and FaceNet"""
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect faces using MediaPipe
        results = self.face_detection.process(rgb_image)
        
        if results.detections:
            detection = results.detections[0]  # Use first detected face
            bbox = detection.location_data.relative_bounding_box
            
            h, w, _ = image.shape
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)
            
            # Extract face region
            face_crop = rgb_image[y:y+height, x:x+width]
            
            # Convert to PIL Image
            pil_image = Image.fromarray(face_crop)
            
            # Get face tensor using MTCNN
            face_tensor = self.mtcnn(pil_image)
            
            if face_tensor is not None:
                # Get face embedding using FaceNet
                with torch.no_grad():
                    embedding = self.resnet(face_tensor.unsqueeze(0))
                return embedding.numpy().flatten()
        
        return None
    
    def _get_basic_encoding(self, image):
        """Basic encoding using OpenCV and DeepFace"""
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces using Haar Cascades
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            # Use first detected face
            x, y, w, h = faces[0]
            face_crop = image[y:y+h, x:x+w]
            
            # Use DeepFace to get embedding
            try:
                embedding = DeepFace.represent(
                    img_path=face_crop,
                    model_name='Facenet',
                    enforce_detection=False
                )
                return np.array(embedding[0]['embedding'])
            except:
                # Fallback to simple feature extraction
                face_resized = cv2.resize(face_crop, (128, 128))
                return face_resized.flatten()[:512]  # Simple 512-dim vector
        
        return None
    
    def get_face_encoding_deepface(self, image):
        """Alternative face encoding using DeepFace with FaceNet"""
        try:
            # Use DeepFace to extract embeddings
            embedding = DeepFace.represent(
                img_path=image,
                model_name='Facenet',
                enforce_detection=False
            )
            return np.array(embedding[0]['embedding'])
        except Exception as e:
            print(f"Error in DeepFace encoding: {e}")
            return None
    
    def match_face_in_image(self, known_encoding, detected_encodings, threshold=0.8):
        """Match a known face encoding with detected faces"""
        for detected_encoding in detected_encodings:
            if ADVANCED_MODE:
                # Calculate cosine similarity
                similarity = np.dot(known_encoding, detected_encoding) / (
                    np.linalg.norm(known_encoding) * np.linalg.norm(detected_encoding)
                )
                if similarity > threshold:
                    return True
            else:
                # Use Euclidean distance for basic mode
                distance = np.linalg.norm(known_encoding - detected_encoding)
                if distance < (1.0 - threshold) * 1000:  # Adjust threshold for distance
                    return True
        
        return False
    
    def verify_faces_deepface(self, img1, img2):
        """Verify if two images contain the same person using DeepFace"""
        try:
            result = DeepFace.verify(
                img1_path=img1,
                img2_path=img2,
                model_name='Facenet',
                enforce_detection=False
            )
            return result['verified']
        except Exception as e:
            print(f"Error in face verification: {e}")
            return False
    
    def detect_and_recognize_batch(self, class_image, registered_students):
        """Process class photo and match with registered students"""
        # Detect all faces in class photo
        detected_faces = self.detect_faces_yolo(class_image)
        
        present_students = []
        
        # Match each registered student
        for student in registered_students:
            student_encodings = student.get('faceEncodings', [])
            
            for encoding in student_encodings:
                if self.match_face_in_image(np.array(encoding), detected_faces):
                    present_students.append(student)
                    break
        
        return present_students