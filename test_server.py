import requests
import json

def test_server():
    base_url = "http://localhost:5000"
    
    print("Testing PSNA Attendance System Server...")
    print("=" * 50)
    
    # Test 1: Health check
    try:
        response = requests.get(f"{base_url}/api/health")
        if response.status_code == 200:
            data = response.json()
            print("✓ Server is running")
            print(f"  Status: {data['status']}")
            print(f"  Firebase: {'Connected' if data['firebase_connected'] else 'Not Connected'}")
        else:
            print("✗ Server health check failed")
            return False
    except Exception as e:
        print(f"✗ Cannot connect to server: {e}")
        return False
    
    # Test 2: Firebase test
    try:
        response = requests.get(f"{base_url}/api/test")
        if response.status_code == 200:
            data = response.json()
            if data['success']:
                print("✓ Firebase connection working")
            else:
                print("✗ Firebase connection failed")
        else:
            print("✗ Firebase test failed")
    except Exception as e:
        print(f"✗ Firebase test error: {e}")
    
    # Test 3: Test attendance with no students
    try:
        test_data = {
            "year": "1",
            "section": "A",
            "classPhoto": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD//gA7Q1JFQVRPUjogZ2QtanBlZyB2MS4wICh1c2luZyBJSkcgSlBFRyB2ODApLCBxdWFsaXR5ID0gOTAK/9sAQwADAgIDAgIDAwMDBAMDBAUIBQUEBAUKBwcGCAwKDAwLCgsLDQ4SEA0OEQ4LCxAWEBETFBUVFQwPFxgWFBgSFBUU/9sAQwEDBAQFBAUJBQUJFA0LDRQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU/8AAEQgAAQABAwEiAAIRAQMRAf/EAB8AAAEFAQEBAQEBAAAAAAAAAAABAgMEBQYHCAkKC//EALUQAAIBAwMCBAMFBQQEAAABfQECAwAEEQUSITFBBhNRYQcicRQygZGhCCNCscEVUtHwJDNicoIJChYXGBkaJSYnKCkqNDU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6g4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2drh4uPk5ebn6Onq8fLz9PX29/j5+v/EAB8BAAMBAQEBAQEBAQEAAAAAAAABAgMEBQYHCAkKC//EALURAAIBAgQEAwQHBQQEAAECdwABAgMRBAUhMQYSQVEHYXETIjKBkQgUobHB0fAjM+HxFQkSQlJicvEzNDU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD9/KKKKAP/2Q=="
        }
        
        response = requests.post(f"{base_url}/api/mark-attendance", 
                               json=test_data,
                               headers={'Content-Type': 'application/json'})
        
        if response.status_code == 200:
            data = response.json()
            if data['success']:
                print("✓ Attendance marking endpoint working")
                print(f"  Total students: {data['totalStudents']}")
                print(f"  Present: {data.get('presentStudents', [])}")
                print(f"  Absent: {data.get('absentStudents', [])}")
            else:
                print("✗ Attendance marking failed")
        else:
            print(f"✗ Attendance marking error: {response.status_code}")
    except Exception as e:
        print(f"✗ Attendance test error: {e}")
    
    print("\nServer test completed!")
    print("You can now open http://localhost:5000 in your browser")

if __name__ == "__main__":
    test_server()