#!/usr/bin/env python3
"""
Install script for attendance system dependencies
"""
import subprocess
import sys
import os

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ {package} installed successfully")
        return True
    except subprocess.CalledProcessError:
        print(f"✗ Failed to install {package}")
        return False

def main():
    print("Installing Attendance System Dependencies...")
    print("=" * 50)
    
    # Core dependencies
    core_packages = [
        "Flask==2.3.3",
        "Flask-CORS==4.0.0", 
        "firebase-admin==6.2.0",
        "opencv-python==4.8.1.78",
        "numpy==1.24.3",
        "Pillow==10.0.1",
        "python-dateutil==2.8.2"
    ]
    
    # Optional advanced packages
    optional_packages = [
        "dlib",
        "mtcnn==0.1.1",
        "retinaface==0.0.14"
    ]
    
    print("Installing core packages...")
    core_success = 0
    for package in core_packages:
        if install_package(package):
            core_success += 1
    
    print(f"\nCore packages: {core_success}/{len(core_packages)} installed")
    
    print("\nInstalling optional packages (for better face detection)...")
    optional_success = 0
    for package in optional_packages:
        if install_package(package):
            optional_success += 1
    
    print(f"Optional packages: {optional_success}/{len(optional_packages)} installed")
    
    print("\n" + "=" * 50)
    if core_success == len(core_packages):
        print("✓ Installation complete! Core system ready.")
        if optional_success > 0:
            print(f"✓ {optional_success} optional packages installed for enhanced detection.")
        else:
            print("⚠ No optional packages installed. Basic detection will be used.")
    else:
        print("✗ Installation incomplete. Some core packages failed.")
        print("Try running: pip install -r requirements.txt")
    
    print("\nNext steps:")
    print("1. Run: python test_face_detection.py")
    print("2. Start server: python app.py")

if __name__ == "__main__":
    main()