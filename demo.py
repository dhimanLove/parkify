#!/usr/bin/env python3
"""
Simple Parking Detection Demo
This script demonstrates the parking detection functionality using OpenCV
"""

import cv2
import numpy as np
import os
import argparse
from parkify_opencv import detect_cars_opencv, draw_detections, process_video, process_image

def create_demo_image():
    """Create a demo parking lot image"""
    print("Creating demo parking lot image...")
    
    # Create a parking lot background
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    img.fill(100)  # Dark gray background
    
    # Draw parking lot lines
    cv2.line(img, (0, 200), (800, 200), (255, 255, 255), 2)
    cv2.line(img, (0, 300), (800, 300), (255, 255, 255), 2)
    cv2.line(img, (0, 400), (800, 400), (255, 255, 255), 2)
    cv2.line(img, (0, 500), (800, 500), (255, 255, 255), 2)
    
    # Draw vertical lines for parking spaces
    for x in range(0, 800, 100):
        cv2.line(img, (x, 200), (x, 500), (255, 255, 255), 1)
    
    # Add some cars (rectangles)
    cv2.rectangle(img, (50, 220), (90, 280), (0, 0, 255), -1)  # Red car
    cv2.rectangle(img, (150, 220), (190, 280), (0, 255, 0), -1)  # Green car
    cv2.rectangle(img, (350, 320), (390, 380), (255, 0, 0), -1)  # Blue car
    
    # Add some empty spaces (just the lines)
    # Space at (250, 220) - empty
    # Space at (450, 220) - empty
    
    cv2.imwrite("demo_parking_lot.jpg", img)
    print("Demo image saved as: demo_parking_lot.jpg")
    return "demo_parking_lot.jpg"

def create_demo_video():
    """Create a demo video with moving cars"""
    print("Creating demo video...")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('demo_parking.mp4', fourcc, 10.0, (800, 600))
    
    for frame_num in range(50):
        # Create parking lot background
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        img.fill(100)
        
        # Draw parking lot lines
        cv2.line(img, (0, 200), (800, 200), (255, 255, 255), 2)
        cv2.line(img, (0, 300), (800, 300), (255, 255, 255), 2)
        cv2.line(img, (0, 400), (800, 400), (255, 255, 255), 2)
        cv2.line(img, (0, 500), (800, 500), (255, 255, 255), 2)
        
        for x in range(0, 800, 100):
            cv2.line(img, (x, 200), (x, 500), (255, 255, 255), 1)
        
        # Add moving car
        car_x = int(50 + frame_num * 5)
        if car_x < 750:
            cv2.rectangle(img, (car_x, 220), (car_x + 40, 280), (0, 0, 255), -1)
        
        # Add stationary cars
        cv2.rectangle(img, (150, 220), (190, 280), (0, 255, 0), -1)
        cv2.rectangle(img, (350, 320), (390, 380), (255, 0, 0), -1)
        
        # Add frame number
        cv2.putText(img, f"Frame {frame_num}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(img)
    
    out.release()
    print("Demo video saved as: demo_parking.mp4")
    return "demo_parking.mp4"

def main():
    """Main demo function"""
    parser = argparse.ArgumentParser(description='Parking Detection Demo')
    parser.add_argument('--demo', action='store_true', help='Run demo with generated content')
    parser.add_argument('--image', type=str, help='Path to input image file')
    parser.add_argument('--video', type=str, help='Path to input video file')
    parser.add_argument('--output', type=str, help='Path to output file')
    
    args = parser.parse_args()
    
    if args.demo:
        print("=" * 60)
        print("PARKING DETECTION DEMO")
        print("=" * 60)
        
        # Create demo content
        demo_image = create_demo_image()
        demo_video = create_demo_video()
        
        print("\nProcessing demo image...")
        process_image(demo_image, "demo_result.jpg", show_preview=False)
        
        print("\nProcessing demo video...")
        process_video(demo_video, "demo_result.mp4", show_preview=False)
        
        print("\nDemo completed!")
        print("Generated files:")
        print("- demo_parking_lot.jpg (input image)")
        print("- demo_parking.mp4 (input video)")
        print("- demo_result.jpg (detection result)")
        print("- demo_result.mp4 (detection result)")
        
        # Clean up
        os.remove(demo_image)
        os.remove(demo_video)
        
    elif args.image:
        if not os.path.exists(args.image):
            print(f"Error: Image file not found: {args.image}")
            return
        
        output = args.output or f"{os.path.splitext(args.image)[0]}_detected.jpg"
        process_image(args.image, output)
        
    elif args.video:
        if not os.path.exists(args.video):
            print(f"Error: Video file not found: {args.video}")
            return
        
        output = args.output or f"{os.path.splitext(args.video)[0]}_detected.mp4"
        process_video(args.video, output)
        
    else:
        print("Please specify --demo, --image, or --video")
        print("Use --help for more information")

if __name__ == "__main__":
    main()

