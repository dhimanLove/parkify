#!/usr/bin/env python3
"""
Setup script for Parking Slot Detection Project
This script sets up the project environment and downloads necessary files
"""

import os
import sys
import subprocess
import urllib.request
import shutil

def install_requirements():
    """Install required Python packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install requirements: {e}")
        return False

def download_yolov3_weights():
    """Download YOLOv3 weights file"""
    print("Downloading YOLOv3 weights...")
    
    # Try multiple sources
    urls = [
        "https://pjreddie.com/media/files/yolov3.weights",
        "https://github.com/pjreddie/darknet/releases/download/yolov3/yolov3.weights"
    ]
    
    for url in urls:
        try:
            print(f"Trying: {url}")
            urllib.request.urlretrieve(url, "yolov3.weights")
            
            # Check file size
            file_size = os.path.getsize("yolov3.weights")
            if file_size > 1000000:  # More than 1MB
                print(f"✓ YOLOv3 weights downloaded successfully ({file_size:,} bytes)")
                return True
            else:
                print(f"✗ Downloaded file too small ({file_size} bytes), trying next source...")
                os.remove("yolov3.weights")
                
        except Exception as e:
            print(f"✗ Failed to download from {url}: {e}")
            continue
    
    print("✗ Failed to download YOLOv3 weights from all sources")
    print("Please download manually from: https://pjreddie.com/media/files/yolov3.weights")
    return False

def create_sample_data():
    """Create sample data structure for testing"""
    print("Creating sample data structure...")
    
    # Create sample directories
    sample_dirs = [
        "FULL_IMAGE_1000x750/SUNNY/2020-01-01/camera1",
        "FULL_IMAGE_1000x750/RAINY/2020-01-01/camera2", 
        "FULL_IMAGE_1000x750/OVERCAST/2020-01-01/camera3",
        "LABELS",
        "PATCHES"
    ]
    
    for dir_path in sample_dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✓ Created directory: {dir_path}")
    
    # Create sample label file
    with open("LABELS/all.txt", "w") as f:
        f.write("# Sample label file\n")
        f.write("# Format: image_path label condition date camera_id filename\n")
        f.write("PATCHES/sample1.jpg 0 SUNNY 2020-01-01 camera1 sample1.jpg\n")
        f.write("PATCHES/sample2.jpg 1 RAINY 2020-01-01 camera2 sample2.jpg\n")
    
    print("✓ Sample data structure created")

def create_font_file():
    """Create a simple font file for testing"""
    print("Creating font file...")
    
    # Create a simple font directory
    os.makedirs("font", exist_ok=True)
    
    # Note: In production, you would need to download a proper font file
    # For now, we'll create a placeholder
    with open("font/README.txt", "w") as f:
        f.write("Font files should be placed here.\n")
        f.write("For Windows, you can use system fonts like 'arial.ttf'\n")
        f.write("For Linux/Mac, you can use fonts from /usr/share/fonts/\n")
    
    print("✓ Font directory created")

def run_tests():
    """Run the test script"""
    print("Running project tests...")
    try:
        subprocess.check_call([sys.executable, "test_project.py"])
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Tests failed: {e}")
        return False

def main():
    """Main setup function"""
    print("=" * 60)
    print("PARKING SLOT DETECTION PROJECT SETUP")
    print("=" * 60)
    
    steps = [
        ("Installing Requirements", install_requirements),
        ("Downloading YOLOv3 Weights", download_yolov3_weights),
        ("Creating Sample Data", create_sample_data),
        ("Creating Font Files", create_font_file),
        ("Running Tests", run_tests)
    ]
    
    results = []
    
    for step_name, step_func in steps:
        print(f"\n{step_name}:")
        print("-" * len(step_name))
        try:
            result = step_func()
            results.append((step_name, result))
        except Exception as e:
            print(f"✗ {step_name} failed with exception: {e}")
            results.append((step_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("SETUP SUMMARY")
    print("=" * 60)
    
    passed = 0
    for step_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{step_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} steps completed successfully")
    
    if passed >= len(results) - 1:  # Allow one failure (like weights download)
        print("🎉 Setup completed! The project is ready to use.")
        print("\nNext steps:")
        print("1. Download the CNRPARK dataset if you want to use real data")
        print("2. Run 'python parkify_live.py' to start the detection")
        print("3. Check the README.md for more information")
    else:
        print("⚠️  Setup completed with some issues. Please check the errors above.")

if __name__ == "__main__":
    main()

