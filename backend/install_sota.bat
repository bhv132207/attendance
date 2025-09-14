@echo off
echo Installing State-of-the-Art Face Recognition Dependencies...
echo.

echo Installing core packages...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install transformers

echo Installing face detection libraries...
pip install retinaface-pytorch
pip install insightface
pip install onnxruntime

echo Installing additional dependencies...
pip install scikit-image
pip install albumentations

echo.
echo SOTA Face Recognition System installed!
echo Available models:
echo - RetinaFace (Detection)
echo - ArcFace (Recognition) 
echo - InsightFace (Detection + Recognition)
echo - Vision Transformer (Recognition)
echo.
pause