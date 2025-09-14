#!/usr/bin/env python3
"""
PSNA Attendance System Backend
Run this script to start the Flask server
"""

import os
import sys
from app import app

if __name__ == '__main__':
    # Check if Firebase key exists
    if not os.path.exists('firebase-key.json'):
        print("⚠️  Firebase key file not found!")
        print("Please add your Firebase service account key as 'firebase-key.json'")
        print("You can download it from Firebase Console > Project Settings > Service Accounts")
        sys.exit(1)
    
    print("🚀 Starting PSNA Attendance System Backend...")
    print("📱 Frontend should connect to: http://localhost:5000")
    print("🔥 Firebase integration enabled")
    print("👁️  Face recognition with YOLO + DeepFace + FaceNet")
    
    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000,
        threaded=True
    )