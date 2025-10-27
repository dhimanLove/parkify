#!/usr/bin/env python3
"""
Simple test script for OpenCV-based parking detection
This version works without TensorFlow dependencies
"""

import cv2
import numpy as np
import os

def test_opencv_imports():
    """Test OpenCV and basic imports"""
    print("Testing OpenCV imports...")
    
    try:
        import cv2
        print(f"✓ OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy version: {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print(f"✓ Pandas version: {pd.__version__}")
    except ImportError as e:
        print(f"✗ Pandas import failed: {e}")
        return False
    
    try:
        import matplotlib
        print(f"✓ Matplotlib version: {matplotlib.__version__}")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False
    
    return True

def test_file_structure():
    """Test if required files exist"""
    print("\nTesting file structure...")
    
    required_files = [
        "yolov3.cfg",
        "coco.names"
    ]
    
    required_dirs = [
        "model_data",
        "parkings",
        "font",
        "FULL_IMAGE_1000x750"
    ]
    
    all_good = True
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ {file_path} exists")
        else:
            print(f"✗ {file_path} missing")
            all_good = False
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"✓ {dir_path}/ directory exists")
        else:
            print(f"✗ {dir_path}/ directory missing")
            all_good = False
    
    return all_good

def create_test_image():
    """Create a test image for detection"""
    print("\nCreating test image...")
    
    # Create a simple test image with rectangles (simulating cars)
    img = np.zeros((416, 416, 3), dtype=np.uint8)
    img.fill(128)  # Gray background
    
    # Draw rectangles (simulating cars)
    cv2.rectangle(img, (50, 50), (150, 150), (255, 255, 255), -1)
    cv2.rectangle(img, (200, 100), (300, 200), (255, 255, 255), -1)
    cv2.rectangle(img, (100, 250), (200, 350), (255, 255, 255), -1)
    
    # Save test image
    cv2.imwrite("test_image.jpg", img)
    print("✓ Test image created: test_image.jpg")
    
    return "test_image.jpg"

def test_opencv_detection():
    """Test OpenCV-based detection"""
    print("\nTesting OpenCV detection...")
    
    try:
        # Import our OpenCV detection function
        from parkify_opencv import detect_cars_opencv, draw_detections
        
        # Create test image
        test_img_path = create_test_image()
        
        # Load and process image
        image = cv2.imread(test_img_path)
        boxes = detect_cars_opencv(image)
        
        print(f"✓ Detection completed - Found {len(boxes)} objects")
        
        # Draw detections
        result = draw_detections(image.copy(), boxes)
        cv2.imwrite("test_result.jpg", result)
        print("✓ Detection result saved: test_result.jpg")
        
        # Clean up
        os.remove(test_img_path)
        
        return True
        
    except Exception as e:
        print(f"✗ Detection test failed: {e}")
        return False

def test_video_processing():
    """Test video processing capabilities"""
    print("\nTesting video processing...")
    
    try:
        # Create a simple test video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('test_video.mp4', fourcc, 20.0, (640, 480))
        
        for i in range(30):  # 30 frames
            # Create a frame with moving rectangle
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame.fill(50)
            
            # Moving rectangle
            x = int(50 + i * 10)
            cv2.rectangle(frame, (x, 200), (x + 100, 300), (255, 255, 255), -1)
            
            out.write(frame)
        
        out.release()
        print("✓ Test video created: test_video.mp4")
        
        # Test reading the video
        cap = cv2.VideoCapture('test_video.mp4')
        if cap.isOpened():
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"✓ Video reading test passed - {frame_count} frames")
            cap.release()
            
            # Clean up
            os.remove('test_video.mp4')
            return True
        else:
            print("✗ Failed to read test video")
            return False
            
    except Exception as e:
        print(f"✗ Video processing test failed: {e}")
        return False

def main():
    """Main test function"""
    print("=" * 60)
    print("OPENCV PARKING DETECTION PROJECT TEST")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_opencv_imports),
        ("File Structure Test", test_file_structure),
        ("OpenCV Detection Test", test_opencv_detection),
        ("Video Processing Test", test_video_processing)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * len(test_name))
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All tests passed! The OpenCV version is ready to run.")
        print("\nYou can now use:")
        print("python parkify_opencv.py --image your_image.jpg")
        print("python parkify_opencv.py --video your_video.mp4")
    else:
        print("⚠️  Some tests failed. Please check the issues above.")
        print("\nNote: This OpenCV version provides basic car detection")
        print("without requiring TensorFlow or complex ML models.")

if __name__ == "__main__":
    main()
