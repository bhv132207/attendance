import torch
import onnx
import onnxruntime as ort
import numpy as np
from facenet_pytorch import InceptionResnetV1
import cv2

class ModelOptimizer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def convert_facenet_to_onnx(self):
        """Convert FaceNet model to ONNX for faster inference"""
        try:
            # Load pretrained FaceNet
            model = InceptionResnetV1(pretrained='vggface2').eval()
            
            # Create dummy input
            dummy_input = torch.randn(1, 3, 160, 160)
            
            # Export to ONNX
            torch.onnx.export(
                model,
                dummy_input,
                "facenet_optimized.onnx",
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            print("FaceNet model converted to ONNX successfully")
            return True
            
        except Exception as e:
            print(f"ONNX conversion error: {e}")
            return False
    
    def load_onnx_model(self, model_path="facenet_optimized.onnx"):
        """Load ONNX model for inference"""
        try:
            # Configure ONNX Runtime for optimal performance
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
            
            session = ort.InferenceSession(
                model_path,
                providers=providers
            )
            
            print(f"ONNX model loaded with providers: {session.get_providers()}")
            return session
            
        except Exception as e:
            print(f"ONNX model loading error: {e}")
            return None
    
    def optimize_image_processing(self, image):
        """Optimized image preprocessing pipeline"""
        # Resize with high-quality interpolation
        if image.shape[:2] != (160, 160):
            image = cv2.resize(image, (160, 160), interpolation=cv2.INTER_LANCZOS4)
        
        # Normalize efficiently
        image = image.astype(np.float32)
        image = (image - 127.5) / 128.0
        
        # Convert to CHW format
        image = np.transpose(image, (2, 0, 1))
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def batch_inference_onnx(self, session, images):
        """Perform batch inference using ONNX Runtime"""
        try:
            # Prepare batch
            batch_images = np.concatenate(images, axis=0)
            
            # Run inference
            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name
            
            embeddings = session.run([output_name], {input_name: batch_images})[0]
            
            # Normalize embeddings
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
            
            return embeddings
            
        except Exception as e:
            print(f"ONNX batch inference error: {e}")
            return None

class EdgeOptimizedFaceRecognition:
    def __init__(self):
        self.optimizer = ModelOptimizer()
        self.onnx_session = None
        
        # Try to load ONNX model
        try:
            self.onnx_session = self.optimizer.load_onnx_model()
        except:
            print("ONNX model not available, using PyTorch")
        
        # Fallback to PyTorch
        if self.onnx_session is None:
            self.pytorch_model = InceptionResnetV1(pretrained='vggface2').eval()
            if torch.cuda.is_available():
                self.pytorch_model = self.pytorch_model.cuda()
    
    def extract_embeddings_batch(self, face_images):
        """Extract embeddings from multiple faces efficiently"""
        if len(face_images) == 0:
            return []
        
        # Preprocess all images
        processed_images = []
        for face_image in face_images:
            processed = self.optimizer.optimize_image_processing(face_image)
            processed_images.append(processed)
        
        # Use ONNX if available
        if self.onnx_session is not None:
            embeddings = self.optimizer.batch_inference_onnx(self.onnx_session, processed_images)
            if embeddings is not None:
                return embeddings.tolist()
        
        # Fallback to PyTorch batch processing
        embeddings = []
        batch_tensor = torch.cat([torch.from_numpy(img) for img in processed_images], dim=0)
        
        if torch.cuda.is_available():
            batch_tensor = batch_tensor.cuda()
        
        with torch.no_grad():
            batch_embeddings = self.pytorch_model(batch_tensor)
            batch_embeddings = torch.nn.functional.normalize(batch_embeddings, p=2, dim=1)
            embeddings = batch_embeddings.cpu().numpy().tolist()
        
        return embeddings
    
    def fast_similarity_search(self, query_embedding, database_embeddings, threshold=0.6):
        """Optimized similarity search using vectorized operations"""
        query_embedding = np.array(query_embedding).reshape(1, -1)
        database_embeddings = np.array(database_embeddings)
        
        # Vectorized cosine similarity
        similarities = np.dot(database_embeddings, query_embedding.T).flatten()
        
        # Find matches above threshold
        matches = similarities > threshold
        match_indices = np.where(matches)[0]
        match_scores = similarities[matches]
        
        return match_indices, match_scores