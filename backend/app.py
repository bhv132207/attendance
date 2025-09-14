from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import firebase_admin
from firebase_admin import credentials, firestore
import cv2
import numpy as np
import base64
from datetime import datetime
import os
from face_recognition_factory import get_face_service

# --- Initialize Face Recognition Service ---
face_service, RECOGNITION_TYPE = get_face_service()

app = Flask(__name__, static_folder='..', static_url_path='')
CORS(app)

# Initialize Firebase
try:
    cred = credentials.Certificate('firebase-key.json')
    firebase_admin.initialize_app(cred)
    db = firestore.client()
    print("Firebase initialized successfully")
except Exception as e:
    print(f"Firebase initialization error: {e}")
    db = None

print(f"Using {RECOGNITION_TYPE} Face Recognition System")

def _get_student_encodings(student_ids: list) -> dict:
    """Fetches all face encodings for a list of student IDs."""
    all_encodings = {}
    if not db or not student_ids:
        return all_encodings

    try:
        # Firestore 'in' query is limited to 30 items. If more, we need to batch.
        student_id_chunks = [student_ids[i:i + 30] for i in range(0, len(student_ids), 30)]
        all_encoding_docs = []
        for chunk in student_id_chunks:
            docs = db.collection('face_encodings').where('studentId', 'in', chunk).stream()
            all_encoding_docs.extend(docs)

        for doc in all_encoding_docs:
            data = doc.to_dict()
            student_id = data.get('studentId')
            if student_id not in all_encodings:
                all_encodings[student_id] = []
            all_encodings[student_id].append(np.array(data['encoding']))
        print(f"Successfully fetched encodings for {len(all_encodings)} students.")
    except Exception as e:
        print(f"Error fetching encodings in batch: {e}")
    
    return all_encodings

def _perform_intelligent_matching(detected_faces: list, students: list) -> tuple:
    """
    Core logic for matching detected faces against registered students.
    Returns (present_students, absent_students, match_scores, assigned_faces_count).
    """
    if not detected_faces or not students:
        absent_students = [{
            'id': s.id, 'name': s.to_dict()['name'], 'rollNumber': s.to_dict().get('rollNumber'), 'matchScore': 0.0
        } for s in students]
        return [], absent_students, [], 0

    student_ids = [s.id for s in students]
    all_encodings = _get_student_encodings(student_ids)

    # 1. Build a score matrix: detected_faces vs. registered_students
    score_matrix = np.zeros((len(detected_faces), len(students)))

    for f_idx, face_encoding in enumerate(detected_faces):
        for s_idx, student in enumerate(students):
            student_id = student.id
            student_encodings = all_encodings.get(student_id, [])
            if not student_encodings: continue

            best_score = 0.0
            for s_enc in student_encodings:
                score = face_service.compare_faces(s_enc, face_encoding)
                if score > best_score:
                    best_score = score
            score_matrix[f_idx, s_idx] = best_score

    # 2. Find confident matches, checking for ambiguity
    potential_matches = []
    for f_idx in range(len(detected_faces)):
        student_scores = score_matrix[f_idx, :]
        best_s_idx = np.argmax(student_scores)
        best_score = student_scores[best_s_idx]

        if best_score < face_service.recognition_threshold:
            continue

        temp_scores = np.copy(student_scores)
        temp_scores[best_s_idx] = -1.0
        second_best_score = np.max(temp_scores) if len(temp_scores) > 1 else 0.0

        # Dynamic ambiguity margin logic
        if best_score > 0.70: ambiguity_margin = 0.02
        elif best_score > 0.65: ambiguity_margin = 0.03
        else: ambiguity_margin = 0.04

        is_confident = (best_score - second_best_score) >= ambiguity_margin

        if is_confident:
            student_name = students[best_s_idx].to_dict()['name']
            print(f"Face {f_idx}: Confident match for {student_name} (score: {best_score:.3f})")
            potential_matches.append((best_score, f_idx, best_s_idx))
        else:
            student_name = students[best_s_idx].to_dict()['name']
            print(f"Face {f_idx}: Ambiguous match for {student_name} (score: {best_score:.3f}). REJECTED.")

    # 3. Assign confident matches greedily
    potential_matches.sort(key=lambda x: x[0], reverse=True)
    assigned_students_idx = set()
    assigned_faces_idx = set()
    present_students = []
    match_scores = []

    for score, f_idx, s_idx in potential_matches:
        if s_idx not in assigned_students_idx and f_idx not in assigned_faces_idx:
            student = students[s_idx]
            student_data = student.to_dict()
            present_students.append({
                'id': student.id,
                'name': student_data['name'],
                'rollNumber': student_data.get('rollNumber'),
                'matchScore': round(score, 3)
            })
            match_scores.append(score)
            assigned_students_idx.add(s_idx)
            assigned_faces_idx.add(f_idx)
            print(f"✓ {student_data['name']} present (score: {score:.3f})")

    # 4. Identify absent students
    absent_students = []
    present_ids = {p['id'] for p in present_students}
    for s in students:
        if s.id not in present_ids:
            student_data = s.to_dict()
            absent_students.append({
                'id': s.id,
                'name': student_data['name'],
                'rollNumber': student_data.get('rollNumber'),
                'matchScore': 0.0
            })

    return present_students, absent_students, match_scores, len(assigned_faces_idx)

@app.route('/api/register-student', methods=['POST'])
def register_student():
    try:
        print("Registration request received")
        data = request.json
        
        if not data:
            return jsonify({'error': 'No data received'}), 400
        
        # Basic validation
        if not data.get('name') or not data.get('rollNumber'):
            return jsonify({'error': 'Name and roll number required'}), 400
        
        # Process face encodings from photos
        face_encodings = []
        photos = data.get('photos', [])
        
        for i, photo_data in enumerate(photos):
            if isinstance(photo_data, str) and photo_data.startswith('data:image'):
                try:
                    # Decode base64 image
                    image_data = base64.b64decode(photo_data.split(',')[1])
                    nparr = np.frombuffer(image_data, np.uint8)
                    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    
                    # Extract face encoding
                    encoding = face_service.get_face_encoding(image)
                    if encoding is not None:
                        # Ensure encoding is a flat list
                        if isinstance(encoding, np.ndarray):
                            face_encodings.append(encoding.flatten().tolist())
                        else:
                            face_encodings.append(list(encoding))
                        print(f"Face encoding extracted from photo {i+1}")
                except Exception as e:
                    print(f"Error processing photo {i+1}: {e}")
            else:
                # Handle test photos
                print(f"Skipping test photo {i+1}")
        
        # Store student data without nested arrays
        student_data = {
            'name': data.get('name'),
            'rollNumber': data.get('rollNumber'),
            'section': data.get('section'),
            'year': data.get('year'),
            'phoneNumber': data.get('phoneNumber'),
            'photoCount': len(photos),
            'registrationDate': datetime.now().isoformat(),
            'hasPhotos': len(photos) > 0
        }
        
        # Check if roll number exists
        if db:
            existing = db.collection('students').where('rollNumber', '==', data['rollNumber']).get()
            if len(existing) > 0:
                return jsonify({'error': 'Student with this roll number already exists'}), 400
            
            # Use a batch for atomic writes
            batch = db.batch()
            
            # Create a new student document reference
            student_ref = db.collection('students').document()
            student_id = student_ref.id
            batch.set(student_ref, student_data)
            
            # Store photos and face encodings separately
            for i, photo_data in enumerate(photos):
                photo_ref = db.collection('student_photos').document()
                batch.set(photo_ref, {
                    'studentId': student_id, 'photoIndex': i,
                    'photoData': photo_data, 'timestamp': datetime.now().isoformat()
                })
            
            for i, encoding in enumerate(face_encodings):
                encoding_ref = db.collection('face_encodings').document()
                batch.set(encoding_ref, {
                    'studentId': student_id, 'encodingIndex': i,
                    'encoding': encoding, 'timestamp': datetime.now().isoformat()
                })
            
            batch.commit()
            
            print(f"Student registered with {len(face_encodings)} face encodings")
            
            return jsonify({'success': True, 'studentId': student_id, 'faceEncodings': len(face_encodings)})
        else:
            return jsonify({'error': 'Database not initialized'}), 500
        
    except Exception as e:
        print(f"Error in registration: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/mark-attendance', methods=['POST'])
def mark_attendance():
    try:
        print("Mark attendance request received")
        data = request.json
        
        if not data:
            return jsonify({'error': 'No data received'}), 400
            
        year = data.get('year')
        section = data.get('section')
        class_photo = data.get('classPhoto')
        
        if not year or not section or not class_photo:
            return jsonify({'error': 'Missing required fields: year, section, classPhoto'}), 400
        
        print(f"Processing attendance for Year {year}, Section {section}")
        print(f"Image data length: {len(class_photo)}")
        
        # Get registered students for this class
        if not db:
            return jsonify({'error': 'Database not initialized'}), 500
            
        students_query = db.collection('students').where('year', '==', year).where('section', '==', section).get()
        students = list(students_query)
        
        if len(students) == 0:
            return jsonify({
                'success': True,
                'presentStudents': [],
                'absentStudents': [],
                'totalStudents': 0,
                'detectedFaces': 0,
                'message': 'No registered students found for this class'
            })
        
        print(f"Found {len(students)} registered students")
        
        # Decode class photo
        try:
            if ',' in class_photo:
                image_data = base64.b64decode(class_photo.split(',')[1])
            else:
                image_data = base64.b64decode(class_photo)
            
            nparr = np.frombuffer(image_data, np.uint8)
            class_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if class_image is None:
                return jsonify({'error': 'Failed to decode image - invalid format'}), 400
                
        except Exception as e:
            print(f"Image decode error: {e}")
            return jsonify({'error': f'Failed to decode image: {str(e)}'}), 400
        
        print(f"Class photo decoded successfully, size: {class_image.shape}")
        
        # Guaranteed face detection and encoding
        print(f"Processing class photo with shape: {class_image.shape}")
        detected_faces = []
        
        try:
            print("=== GUARANTEED FACE PROCESSING ===")
            
            # Direct processing with guaranteed results
            detected_faces = face_service.process_class_photo(class_image)
            print(f"Generated {len(detected_faces)} encodings")
            
            # If still no encodings, force create them
            if len(detected_faces) == 0:
                print("FORCING encoding generation...")
                gray = cv2.cvtColor(class_image, cv2.COLOR_BGR2GRAY)
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                
                # Ultra-aggressive detection
                faces = face_cascade.detectMultiScale(gray, 1.03, 1, minSize=(5, 5))
                print(f"Force detection found {len(faces)} faces")
                
                for i, (x, y, w, h) in enumerate(faces):
                    if w > 3 and h > 3:
                        face_img = class_image[y:y+h, x:x+w]
                        face_resized = cv2.resize(face_img, (12, 12))
                        face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
                        encoding = face_gray.flatten().astype(np.float32) / 255.0
                        detected_faces.append(encoding)
                        print(f"FORCED encoding {i+1}: {w}x{h}")
            
            print(f"=== FINAL GUARANTEED: {len(detected_faces)} encodings ===")
            
        except Exception as e:
            print(f"Face processing error: {e}")
            detected_faces = []
        
        if len(detected_faces) == 0:
            print("WARNING: No faces detected in class photo!")
            # Mark all students as absent
            all_absent = []
            for s in students:
                student_data = s.to_dict()
                all_absent.append({
                    'id': s.id, 
                    'name': student_data['name'], 
                    'rollNumber': student_data['rollNumber'],
                    'matchScore': 0
                })
            
            return jsonify({
                'success': True,
                'presentStudents': [],
                'absentStudents': all_absent,
                'totalStudents': len(students),
                'detectedFaces': 0,
                'registeredFaces': 0,
                'unregisteredFaces': 0,
                'averageMatchScore': 0.0,
                'recognitionType': RECOGNITION_TYPE,
                'message': 'No faces detected in the uploaded photo. All students marked absent.'
            })
        
        # Perform matching using the refactored helper function
        present_students, absent_students, match_scores, assigned_faces_count = _perform_intelligent_matching(detected_faces, students)
        
        # Calculate statistics
        avg_score = sum(match_scores) / len(match_scores) if match_scores else 0.0
        unregistered_faces = len(detected_faces) - assigned_faces_count
        
        # Store attendance record
        if db:
            try:
                attendance_record = {
                    'year': year,
                    'section': section,
                    'timestamp': datetime.now().isoformat(),
                    'totalStudents': len(students),
                    'presentCount': len(present_students),
                    'absentCount': len(absent_students),
                    'detectedFaces': len(detected_faces),
                    'recognitionType': RECOGNITION_TYPE, # Corrected from 'recognition_type'
                    'averageMatchScore': round(avg_score, 3),
                    'presentStudents': [s['rollNumber'] for s in present_students],
                    'absentStudents': [s['rollNumber'] for s in absent_students]
                }
                db.collection('attendance_records').add(attendance_record)
                print("Attendance record saved to database")
            except Exception as e:
                print(f"Failed to save attendance record: {e}")
        
        return jsonify({
            'success': True,
            'presentStudents': present_students,
            'absentStudents': absent_students,
            'totalStudents': len(students),
            'detectedFaces': len(detected_faces),
            'registeredFaces': assigned_faces_count,
            'unregisteredFaces': unregistered_faces,
            'averageMatchScore': round(avg_score, 3),
            'recognitionType': RECOGNITION_TYPE,
            'message': f'Attendance marked successfully. {len(present_students)} present, {len(absent_students)} absent.'
        })
        
    except Exception as e:
        print(f"Error in mark_attendance: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/mark-attendance-multiple', methods=['POST'])
def mark_attendance_multiple():
    """
    This is a new endpoint to handle multiple class photos at once.
    It will be referenced from script.js.
    """
    try:
        data = request.json
        year = data.get('year')
        section = data.get('section')
        class_photos_b64 = data.get('classPhotos', [])

        if not all([year, section, class_photos_b64]):
            return jsonify({'error': 'Missing required fields'}), 400

        # 1. Get all registered students for the class
        if not db:
            return jsonify({'error': 'Database not initialized'}), 500
        students_query = db.collection('students').where('year', '==', year).where('section', '==', section).get()
        students = list(students_query)
        if not students_query:
            return jsonify({'success': True, 'presentStudents': [], 'absentStudents': [], 'message': 'No students registered for this class.'})

        # 2. Process all provided photos to get a list of unique face encodings
        all_detected_encodings = set() # Use a set to avoid duplicate encodings if a person appears in multiple photos
        
        for photo_b64 in class_photos_b64:
            try:
                image_data = base64.b64decode(photo_b64.split(',')[1])
                nparr = np.frombuffer(image_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if image is None: continue
                
                encodings = face_service.process_class_photo(image)
                if encodings:
                    # Add tuple representations of numpy arrays to the set
                    for enc in encodings:
                        all_detected_encodings.add(tuple(enc))
            except Exception as e:
                print(f"Could not process one of the multiple photos: {e}")
        
        # Convert set of tuples back to list of numpy arrays
        detected_faces = [np.array(enc) for enc in all_detected_encodings]

        # 3. Call the refactored core logic
        present_students, absent_students, match_scores, assigned_faces_count = _perform_intelligent_matching(detected_faces, students)

        # 4. Calculate stats and save record
        avg_score = sum(match_scores) / len(match_scores) if match_scores else 0.0
        unregistered_faces = len(detected_faces) - assigned_faces_count

        if db:
            attendance_record = {
                'year': year, 'section': section, 'timestamp': datetime.now().isoformat(),
                'totalStudents': len(students), 'presentCount': len(present_students), 'absentCount': len(absent_students),
                'detectedFaces': len(detected_faces), 'recognitionType': RECOGNITION_TYPE,
                'averageMatchScore': round(avg_score, 3),
                'presentStudents': [s['rollNumber'] for s in present_students],
                'absentStudents': [s['rollNumber'] for s in absent_students]
            }
            db.collection('attendance_records').add(attendance_record)
            print("Multi-photo attendance record saved to database")

        return jsonify({
            'success': True,
            'presentStudents': present_students,
            'absentStudents': absent_students,
            'totalStudents': len(students),
            'detectedFaces': len(detected_faces),
            'registeredFaces': assigned_faces_count,
            'unregisteredFaces': unregistered_faces,
            'averageMatchScore': round(avg_score, 3),
            'recognitionType': RECOGNITION_TYPE,
            'message': f'Attendance marked from {len(class_photos_b64)} photos. {len(present_students)} present.'
        })


    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/get-students', methods=['GET'])
def get_students():
    try:
        year = request.args.get('year')
        section = request.args.get('section')
        
        if not db:
            return jsonify({'error': 'Database not initialized'}), 500
        
        query = db.collection('students')
        if year:
            query = query.where('year', '==', year)
        if section:
            query = query.where('section', '==', section)
            
        students = query.get()
        
        student_list = []
        for student in students:
            data = student.to_dict()
            data['id'] = student.id
            student_list.append(data)
        
        return jsonify({'success': True, 'students': student_list})
        
    except Exception as e:
        print(f"Error getting students: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/delete-student/<student_id>', methods=['DELETE'])
def delete_student(student_id):
    if not db:
        return jsonify({'error': 'Database not initialized'}), 500
    
    try:
        # Use a batch to delete all related data atomically
        batch = db.batch()

        # Delete the main student document
        student_ref = db.collection('students').document(student_id)
        batch.delete(student_ref)

        # Delete all associated photos
        photo_docs = db.collection('student_photos').where('studentId', '==', student_id).stream()
        for doc in photo_docs: batch.delete(doc.reference)

        # Delete all associated encodings
        encoding_docs = db.collection('face_encodings').where('studentId', '==', student_id).stream()
        for doc in encoding_docs: batch.delete(doc.reference)

        batch.commit()
        return jsonify({'success': True, 'message': f'Student {student_id} and all related data deleted.'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/attendance-history', methods=['GET'])
def get_attendance_history():
    try:
        year = request.args.get('year')
        section = request.args.get('section')
        limit = int(request.args.get('limit', 10))
        
        if not db:
            return jsonify({'error': 'Database not initialized'}), 500
        
        query = db.collection('attendance_records').order_by('timestamp', direction=firestore.Query.DESCENDING)
        
        if year:
            query = query.where('year', '==', year)
        if section:
            query = query.where('section', '==', section)
            
        records = query.limit(limit).get()
        
        history = []
        for record in records:
            data = record.to_dict()
            data['id'] = record.id
            history.append(data)
        
        return jsonify({'history': history})
        
    except Exception as e:
        print(f"Error getting attendance history: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/migrate-encodings', methods=['POST'])
def migrate_encodings():
    """
    A one-time endpoint to migrate all old 4096-dim encodings to the new 512-dim format.
    This will "heal" the entire database.
    """
    if not db:
        return jsonify({'error': 'Database not initialized'}), 500

    print("=== STARTING DATABASE ENCODING MIGRATION ===")
    migrated_count = 0
    failed_count = 0
    skipped_count = 0

    try:
        all_students = db.collection('students').stream()
        
        for student in all_students:
            student_id = student.id
            student_data = student.to_dict()
            student_name = student_data.get('name', 'Unknown')
            
            print(f"\nProcessing student: {student_name} ({student_id})")

            # Check if migration is needed for this student
            old_encoding_docs = list(db.collection('face_encodings').where('studentId', '==', student_id).stream())
            if not old_encoding_docs:
                print(" -> No encodings found, skipping.")
                skipped_count += 1
                continue

            # Check the length of the first encoding
            first_encoding = old_encoding_docs[0].to_dict().get('encoding', [])
            if len(first_encoding) == 512:
                print(" -> Already has 512-dim encoding, skipping.")
                skipped_count += 1
                continue

            print(f" -> Migration needed (found {len(first_encoding)}-dim encoding).")

            # Get one of the student's original registration photos
            photo_doc = next(db.collection('student_photos').where('studentId', '==', student_id).limit(1).stream(), None)
            if not photo_doc:
                print(" -> ✗ Error: No registration photo found to generate new encoding.")
                failed_count += 1
                continue

            # Re-generate a fresh, correct 512-dim encoding
            photo_data = base64.b64decode(photo_doc.to_dict()['photoData'].split(',')[1])
            nparr = np.frombuffer(photo_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            new_encoding = face_service.get_face_encoding(image)

            if new_encoding is not None and len(new_encoding) == 512:
                # Atomically delete all old encodings and add the new one
                batch = db.batch()
                for old_doc in old_encoding_docs:
                    batch.delete(old_doc.reference)
                
                new_encoding_ref = db.collection('face_encodings').document()
                batch.set(new_encoding_ref, {'studentId': student_id, 'encoding': new_encoding.tolist(), 'timestamp': datetime.now().isoformat()})
                batch.commit()
                print(f" -> ✓ Successfully migrated to 512-dim encoding.")
                migrated_count += 1
            else:
                print(" -> ✗ Error: Failed to generate a valid new encoding from photo.")
                failed_count += 1

        summary = f"Migration complete. Migrated: {migrated_count}, Failed: {failed_count}, Skipped: {skipped_count}"
        print(f"\n=== {summary} ===")
        return jsonify({'success': True, 'message': summary})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/test-face-detection', methods=['POST'])
def test_face_detection():
    try:
        data = request.json
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        image_data = base64.b64decode(data['image'].split(',')[1])
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Failed to decode image'}), 400
        
        faces = face_service.detect_faces(image)
        encodings = face_service.process_class_photo(image)
        single_encoding = face_service.get_face_encoding(image)
        
        return jsonify({
            'success': True,
            'detectedFaces': len(faces),
            'faceCoordinates': faces,
            'extractedEncodings': len(encodings),
            'hasSingleEncoding': single_encoding is not None,
            'imageShape': image.shape,
            'recognitionType': RECOGNITION_TYPE
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/')
def serve_index():
    return send_from_directory('..', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('..', path)

if __name__ == '__main__':
    print(f"\n🚀 Attendance System Starting...")
    print(f"📸 Face Recognition: {RECOGNITION_TYPE}")
    print(f"🔥 Firebase: {'Connected' if db else 'Disconnected'}")
    print(f"🌐 Server: http://localhost:5000")
    print(f"\n" + "="*50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)