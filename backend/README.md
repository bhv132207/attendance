# PSNA Attendance System Backend

Flask backend with Firebase database and advanced face recognition using YOLO, DeepFace, and FaceNet.

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Firebase Setup
1. Go to [Firebase Console](https://console.firebase.google.com/)
2. Create a new project or select existing one
3. Go to Project Settings > Service Accounts
4. Generate new private key
5. Save the JSON file as `firebase-key.json` in the backend folder

### 3. Download YOLO Face Model
```bash
# The YOLO face model will be downloaded automatically on first run
# Or manually download yolov8n-face.pt to the backend folder
```

### 4. Run the Server
```bash
python run.py
```

## API Endpoints

### POST /api/register-student
Register a new student with face encodings
```json
{
  "name": "Student Name",
  "rollNumber": "CS001",
  "section": "A",
  "year": "3",
  "phoneNumber": "1234567890",
  "photos": ["base64_image1", "base64_image2", ...]
}
```

### POST /api/mark-attendance
Process class photo for attendance
```json
{
  "year": "3",
  "section": "A",
  "classPhoto": "base64_image"
}
```

### GET /api/get-report
Get attendance report
```
?date=2024-01-15&year=3&section=A
```

### GET /api/get-students
Get registered students
```
?year=3&section=A
```

## Face Recognition Pipeline

1. **YOLO Detection**: Detects faces in class photos
2. **Face Encoding**: Extracts 128-dimensional face encodings using face_recognition library
3. **DeepFace Alternative**: Uses FaceNet model for additional verification
4. **Matching**: Compares registered student encodings with detected faces
5. **Threshold**: Configurable similarity threshold for attendance marking

## Database Structure

### Students Collection
```json
{
  "name": "string",
  "rollNumber": "string",
  "section": "string",
  "year": "string",
  "phoneNumber": "string",
  "faceEncodings": ["array of 128-dim vectors"],
  "registrationDate": "ISO string"
}
```

### Attendance Collection
```json
{
  "date": "YYYY-MM-DD",
  "year": "string",
  "section": "string",
  "presentStudents": ["array of student objects"],
  "absentStudents": ["array of student objects"],
  "totalStudents": "number",
  "timestamp": "ISO string"
}
```

## Performance Notes

- Face detection: ~100-200ms per image
- Face encoding: ~50-100ms per face
- Face matching: ~1-5ms per comparison
- Batch processing optimized for class photos with multiple faces