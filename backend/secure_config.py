import os
from datetime import timedelta

class Config:
    # Security settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'your-secret-key-change-this'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    
    # Rate limiting
    RATELIMIT_STORAGE_URL = "memory://"
    RATELIMIT_DEFAULT = "100 per hour"
    
    # CORS settings
    CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:5000"]
    
    # Face recognition settings
    MAX_FACES_PER_IMAGE = 50
    MIN_FACE_SIZE = 50
    RECOGNITION_THRESHOLD = 0.7
    
    # Firebase security
    FIREBASE_TIMEOUT = 30  # seconds