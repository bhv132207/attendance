@echo off
echo Installing Enhanced Face Recognition Dependencies...
echo.

echo Installing core packages...
pip install Flask==2.3.3 Flask-CORS==4.0.0 firebase-admin==6.2.0
pip install opencv-python==4.8.1.78 numpy==1.24.3 Pillow==10.0.0

echo Installing face recognition libraries...
pip install mtcnn==0.1.1
pip install cmake==3.27.7
pip install dlib==19.24.2
pip install face-recognition==1.3.0

echo Installing deep learning frameworks...
pip install tensorflow==2.13.0
pip install torch==2.0.1 torchvision==0.15.2
pip install deepface==0.0.79

echo Installing additional ML libraries...
pip install scikit-learn==1.3.0
pip install ultralytics==8.0.196
pip install mediapipe==0.10.7

echo.
echo Installation complete!
echo Run: python app.py
pause