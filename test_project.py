#!/usr/bin/env python3
"""
Test script for the parking slot detection project
This script tests the basic functionality without requiring the full dataset
"""

import os
import sys
import numpy as np
from PIL import Image
import cv2

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import tensorflow as tf
        print(f"✓ TensorFlow version: {tf.__version__}")
    except ImportError as e:
        print(f"✗ TensorFlow import failed: {e}")
        return False
    
    try:
        from yolo3.model import yolo_body, tiny_yolo_body
        print("✓ YOLO3 model imports successful")
    except ImportError as e:
        print(f"✗ YOLO3 model import failed: {e}")
        return False
    
    try:
        from yolo3.utils import letterbox_image
        print("✓ YOLO3 utils imports successful")
    except ImportError as e:
        print(f"✗ YOLO3 utils import failed: {e}")
        return False
    
    try:
        from yolo import YOLO
        print("✓ YOLO class import successful")
    except ImportError as e:
        print(f"✗ YOLO class import failed: {e}")
        return False
    
    return True

def test_file_structure():
    """Test if required files and directories exist"""
    print("\nTesting file structure...")
    
    required_files = [
        "yolov3.cfg",
        "yolov3.weights", 
        "coco.names",
        "model_data/yolo_anchors.txt",
        "model_data/coco_classes.txt"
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

def test_yolo_initialization():
    """Test YOLO class initialization"""
    print("\nTesting YOLO initialization...")
    
    try:
        from yolo import YOLO
        
        # Try to initialize YOLO with minimal settings
        yolo = YOLO(
            model_path="./model_data/trained_weights_final.h5",
            score=0.1,
            iou=0.4
        )
        print("✓ YOLO initialization successful")
        return True
        
    except Exception as e:
        print(f"✗ YOLO initialization failed: {e}")
        print("Note: This is expected if model weights are not available")
        return False

def create_test_image():
    """Create a test image for detection"""
    print("\nCreating test image...")
    
    # Create a simple test image with a rectangle (simulating a car)
    img = np.zeros((416, 416, 3), dtype=np.uint8)
    img.fill(128)  # Gray background
    
    # Draw a rectangle (simulating a car)
    cv2.rectangle(img, (100, 100), (200, 200), (255, 255, 255), -1)
    
    # Save test image
    cv2.imwrite("test_image.jpg", img)
    print("✓ Test image created: test_image.jpg")
    
    return "test_image.jpg"

def test_detection():
    """Test detection on a simple image"""
    print("\nTesting detection...")
    
    try:
        from yolo import YOLO
        
        # Create test image
        test_img_path = create_test_image()
        
        # Initialize YOLO
        yolo = YOLO(score=0.1)
        
        # Load and process image
        image = Image.open(test_img_path)
        result = yolo.detect_image(image, draw=True)
        
        print("✓ Detection test completed")
        
        # Clean up
        os.remove(test_img_path)
        
        return True
        
    except Exception as e:
        print(f"✗ Detection test failed: {e}")
        return False

def main():
    """Main test function"""
    print("=" * 50)
    print("PARKING SLOT DETECTION PROJECT TEST")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("File Structure Test", test_file_structure),
        ("YOLO Initialization Test", test_yolo_initialization),
        ("Detection Test", test_detection)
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
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All tests passed! The project is ready to run.")
    else:
        print("⚠️  Some tests failed. Please check the issues above.")
        print("\nNote: Some failures may be expected if:")
        print("- Model weights are not available")
        print("- Required datasets are not downloaded")
        print("- Dependencies are not installed")

if __name__ == "__main__":
    main()
