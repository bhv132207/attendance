import subprocess
import sys
import os

def find_python310():
    """Find Python 3.10 installation"""
    possible_paths = [
        r"C:\Users\shrir\AppData\Local\Programs\Python\Python310\python.exe",
        r"C:\Python310\python.exe",
        r"C:\Program Files\Python310\python.exe"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
    return None

def main():
    print("PSNA Attendance System Launcher")
    print("=" * 40)
    
    # Find Python 3.10
    python310_path = find_python310()
    
    if python310_path:
        print(f"Found Python 3.10: {python310_path}")
        
        # Change to backend directory
        backend_dir = os.path.join(os.path.dirname(__file__), "backend")
        os.chdir(backend_dir)
        
        print(f"Starting server from: {backend_dir}")
        print("Server will be available at: http://localhost:5000")
        print("Press Ctrl+C to stop the server")
        print("-" * 40)
        
        # Run the Flask app with Python 3.10
        subprocess.run([python310_path, "app.py"])
    else:
        print("Python 3.10 not found!")
        print("Please install Python 3.10 or run with current Python:")
        print("cd backend && python app.py")

if __name__ == "__main__":
    main()