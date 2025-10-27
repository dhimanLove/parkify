#!/usr/bin/env python3
"""
Ultra-Accurate Parking Detection System
Optimized specifically for parking space detection accuracy
"""

import cv2
import numpy as np
import os
import sys
import argparse
from datetime import datetime

def detect_parking_spaces_ultra(image):
    """
    Ultra-accurate parking space detection using multiple techniques
    """
    spaces = []
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Method 1: Line-based detection
    line_spaces = detect_spaces_by_lines(gray)
    
    # Method 2: Contour-based detection
    contour_spaces = detect_spaces_by_contours(gray)
    
    # Method 3: Template-based detection (if we had parking space templates)
    # template_spaces = detect_spaces_by_template(gray)
    
    # Combine all detections
    all_spaces = line_spaces + contour_spaces
    
    # Remove overlapping detections
    final_spaces = non_max_suppression_spaces(all_spaces, overlap_threshold=0.3)
    
    return final_spaces

def detect_spaces_by_lines(gray):
    """
    Detect parking spaces using line detection
    """
    spaces = []
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)
    
    # Detect lines using HoughLinesP
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                           minLineLength=50, maxLineGap=10)
    
    if lines is not None:
        # Separate horizontal and vertical lines
        horizontal_lines = []
        vertical_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            
            if abs(angle) < 15:  # Horizontal lines
                horizontal_lines.append((x1, y1, x2, y2))
            elif abs(angle - 90) < 15:  # Vertical lines
                vertical_lines.append((x1, y1, x2, y2))
        
        # Find parking spaces by analyzing line intersections
        spaces = find_spaces_from_lines(horizontal_lines, vertical_lines, gray.shape)
    
    return spaces

def detect_spaces_by_contours(gray):
    """
    Detect parking spaces using contour analysis
    """
    spaces = []
    
    # Apply threshold
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if 5000 < area < 50000:  # Parking space size range
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate aspect ratio
            aspect_ratio = w / h
            
            # Parking spaces typically have aspect ratios between 0.5 and 2.0
            if 0.5 <= aspect_ratio <= 2.0:
                # Additional check: contour should be reasonably rectangular
                rect_area = w * h
                contour_area = cv2.contourArea(contour)
                fill_ratio = contour_area / rect_area
                
                if fill_ratio > 0.6:  # Good rectangles have high fill ratio
                    spaces.append((x, y, x + w, y + h))
    
    return spaces

def find_spaces_from_lines(horizontal_lines, vertical_lines, image_shape):
    """
    Find parking spaces by analyzing line intersections
    """
    spaces = []
    
    if len(horizontal_lines) < 2 or len(vertical_lines) < 2:
        return spaces
    
    # Sort lines
    horizontal_lines.sort(key=lambda x: x[1])  # Sort by y coordinate
    vertical_lines.sort(key=lambda x: x[0])    # Sort by x coordinate
    
    # Find intersections and create parking spaces
    for i in range(len(horizontal_lines) - 1):
        for j in range(len(vertical_lines) - 1):
            # Get line coordinates
            h1 = horizontal_lines[i]
            h2 = horizontal_lines[i + 1]
            v1 = vertical_lines[j]
            v2 = vertical_lines[j + 1]
            
            # Calculate intersection points
            x1 = max(h1[0], h1[2], v1[0], v1[2])
            y1 = max(h1[1], h1[3], v1[1], v1[3])
            x2 = min(h2[0], h2[2], v2[0], v2[2])
            y2 = min(h2[1], h2[3], v2[1], v2[3])
            
            # Check if this forms a valid parking space
            if x2 > x1 and y2 > y1:
                width = x2 - x1
                height = y2 - y1
                
                # Parking spaces should be reasonably sized
                if 50 < width < 200 and 100 < height < 300:
                    spaces.append((x1, y1, x2, y2))
    
    return spaces

def detect_cars_ultra(image):
    """
    Ultra-accurate car detection using multiple techniques
    """
    # Method 1: Color-based detection
    color_boxes = detect_cars_by_color_ultra(image)
    
    # Method 2: Edge-based detection
    edge_boxes = detect_cars_by_edges_ultra(image)
    
    # Method 3: Contour-based detection
    contour_boxes = detect_cars_by_contours_ultra(image)
    
    # Method 4: Motion-based detection (if we had previous frames)
    # motion_boxes = detect_cars_by_motion(image, previous_frame)
    
    # Combine all detections
    all_boxes = color_boxes + edge_boxes + contour_boxes
    
    # Remove overlapping detections using Non-Maximum Suppression
    final_boxes = non_max_suppression_cars(all_boxes, overlap_threshold=0.3)
    
    return final_boxes

def detect_cars_by_color_ultra(image):
    """
    Ultra-accurate car detection based on colors
    """
    boxes = []
    
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define color ranges for common car colors (more precise)
    color_ranges = [
        # Black cars
        (np.array([0, 0, 0]), np.array([180, 255, 50])),
        # White cars
        (np.array([0, 0, 200]), np.array([180, 30, 255])),
        # Red cars
        (np.array([0, 50, 50]), np.array([10, 255, 255])),
        (np.array([170, 50, 50]), np.array([180, 255, 255])),
        # Blue cars
        (np.array([100, 50, 50]), np.array([130, 255, 255])),
        # Gray cars
        (np.array([0, 0, 50]), np.array([180, 30, 200])),
        # Silver cars
        (np.array([0, 0, 100]), np.array([180, 20, 200])),
        # Green cars
        (np.array([40, 50, 50]), np.array([80, 255, 255])),
        # Yellow cars
        (np.array([20, 50, 50]), np.array([40, 255, 255])),
    ]
    
    for lower, upper in color_ranges:
        # Create mask for this color
        mask = cv2.inRange(hsv, lower, upper)
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if 2000 < area < 40000:  # Reasonable car size
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                # Cars typically have aspect ratios between 1.2 and 3.5
                if 1.2 <= aspect_ratio <= 3.5:
                    boxes.append((x, y, x + w, y + h))
    
    return boxes

def detect_cars_by_edges_ultra(image):
    """
    Ultra-accurate car detection using edge detection
    """
    boxes = []
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply bilateral filter to reduce noise while keeping edges sharp
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Apply adaptive thresholding for better edge detection
    thresh = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    
    # Morphological operations to clean up the image
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # Edge detection with multiple methods
    edges_canny = cv2.Canny(cleaned, 30, 100)
    edges_sobelx = cv2.Sobel(cleaned, cv2.CV_64F, 1, 0, ksize=3)
    edges_sobely = cv2.Sobel(cleaned, cv2.CV_64F, 0, 1, ksize=3)
    edges_sobel = np.sqrt(edges_sobelx**2 + edges_sobely**2)
    edges_sobel = np.uint8(edges_sobel / np.max(edges_sobel) * 255)
    
    # Combine edge detection methods
    combined_edges = cv2.bitwise_or(edges_canny, edges_sobel)
    
    # Find contours
    contours, _ = cv2.findContours(combined_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if 2000 < area < 50000:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            
            if 1.2 <= aspect_ratio <= 3.5:
                # Additional check: contour should be reasonably rectangular
                rect_area = w * h
                contour_area = cv2.contourArea(contour)
                fill_ratio = contour_area / rect_area
                
                if fill_ratio > 0.5:
                    boxes.append((x, y, x + w, y + h))
    
    return boxes

def detect_cars_by_contours_ultra(image):
    """
    Ultra-accurate car detection using contour analysis
    """
    boxes = []
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply threshold
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if 2000 < area < 40000:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate various properties
            aspect_ratio = w / h
            extent = area / (w * h)
            
            # Check if it's a reasonable car shape
            if 1.0 <= aspect_ratio <= 4.0 and extent > 0.4:
                # Additional check: convexity
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                if hull_area > 0:
                    solidity = area / hull_area
                    if solidity > 0.7:  # Cars are relatively solid shapes
                        boxes.append((x, y, x + w, y + h))
    
    return boxes

def non_max_suppression_cars(boxes, overlap_threshold=0.3):
    """
    Apply Non-Maximum Suppression to remove overlapping car detections
    """
    if len(boxes) == 0:
        return []
    
    # Convert to numpy array
    boxes = np.array(boxes)
    
    # Calculate areas
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    
    # Sort by area (largest first)
    indices = np.argsort(areas)[::-1]
    
    keep = []
    while len(indices) > 0:
        # Pick the largest box
        current = indices[0]
        keep.append(current)
        
        if len(indices) == 1:
            break
            
        # Calculate IoU with remaining boxes
        remaining = indices[1:]
        
        # Calculate intersection
        xx1 = np.maximum(x1[current], x1[remaining])
        yy1 = np.maximum(y1[current], y1[remaining])
        xx2 = np.minimum(x2[current], x2[remaining])
        yy2 = np.minimum(y2[current], y2[remaining])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        intersection = w * h
        
        # Calculate union
        union = areas[current] + areas[remaining] - intersection
        
        # Calculate IoU
        iou = intersection / union
        
        # Keep boxes with IoU below threshold
        indices = remaining[iou <= overlap_threshold]
    
    return boxes[keep].tolist()

def non_max_suppression_spaces(boxes, overlap_threshold=0.3):
    """
    Apply Non-Maximum Suppression to remove overlapping space detections
    """
    if len(boxes) == 0:
        return []
    
    # Convert to numpy array
    boxes = np.array(boxes)
    
    # Calculate areas
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    
    # Sort by area (largest first)
    indices = np.argsort(areas)[::-1]
    
    keep = []
    while len(indices) > 0:
        # Pick the largest box
        current = indices[0]
        keep.append(current)
        
        if len(indices) == 1:
            break
            
        # Calculate IoU with remaining boxes
        remaining = indices[1:]
        
        # Calculate intersection
        xx1 = np.maximum(x1[current], x1[remaining])
        yy1 = np.maximum(y1[current], y1[remaining])
        xx2 = np.minimum(x2[current], x2[remaining])
        yy2 = np.minimum(y2[current], y2[remaining])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        intersection = w * h
        
        # Calculate union
        union = areas[current] + areas[remaining] - intersection
        
        # Calculate IoU
        iou = intersection / union
        
        # Keep boxes with IoU below threshold
        indices = remaining[iou <= overlap_threshold]
    
    return boxes[keep].tolist()

def draw_detections_ultra(image, car_boxes, space_boxes=None):
    """Draw detection boxes on image with ultra-enhanced visualization"""
    result_image = image.copy()
    
    # Draw parking spaces first (in blue)
    if space_boxes:
        for i, (x1, y1, x2, y2) in enumerate(space_boxes):
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(result_image, f"Space {i+1}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    
    # Draw cars with confidence-based colors
    for i, (x1, y1, x2, y2) in enumerate(car_boxes):
        # Calculate confidence based on box size and position
        width = x2 - x1
        height = y2 - y1
        area = width * height
        
        # Higher confidence for larger, well-proportioned boxes
        confidence = min(1.0, area / 10000)  # Normalize confidence
        
        # Choose color based on confidence
        if confidence > 0.7:
            color = (0, 255, 0)  # Green for high confidence
            thickness = 3
        elif confidence > 0.4:
            color = (0, 255, 255)  # Yellow for medium confidence
            thickness = 2
        else:
            color = (0, 165, 255)  # Orange for low confidence
            thickness = 2
        
        # Draw rectangle
        cv2.rectangle(result_image, (x1, y1), (x2, y2), color, thickness)
        
        # Draw confidence score
        label = f"Car {i+1} ({confidence:.2f})"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        
        # Draw label background
        cv2.rectangle(result_image, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # Draw label text
        cv2.putText(result_image, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    return result_image

def process_video_ultra(input_path, output_path=None, show_preview=True):
    """
    Process video file for ultra-accurate car and parking space detection
    """
    print(f"Processing video: {input_path}")
    
    # Open video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {input_path}")
        return False
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Setup video writer if output path is specified
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Output will be saved to: {output_path}")
    
    frame_count = 0
    car_count = 0
    space_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detect cars and parking spaces
            car_boxes = detect_cars_ultra(frame)
            space_boxes = detect_parking_spaces_ultra(frame)
            
            car_count += len(car_boxes)
            space_count += len(space_boxes)
            
            # Draw detections
            result_frame = draw_detections_ultra(frame, car_boxes, space_boxes)
            
            # Add frame info
            cv2.putText(result_frame, f"Frame: {frame_count}/{total_frames}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(result_frame, f"Cars: {len(car_boxes)} | Spaces: {len(space_boxes)}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Write frame to output video
            if writer:
                writer.write(result_frame)
            
            # Show preview
            if show_preview:
                cv2.imshow('Ultra-Accurate Parking Detection', result_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Stopped by user")
                    break
            
            # Progress update
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"Progress: {progress:.1f}% - Cars: {car_count}, Spaces: {space_count}")
    
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    finally:
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        print(f"\nProcessing complete!")
        print(f"Total frames processed: {frame_count}")
        print(f"Total cars detected: {car_count}")
        print(f"Total parking spaces detected: {space_count}")
        if output_path:
            print(f"Output saved to: {output_path}")

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='Ultra-Accurate Parking Detection using OpenCV')
    parser.add_argument('--video', type=str, help='Path to input video file')
    parser.add_argument('--image', type=str, help='Path to input image file')
    parser.add_argument('--output', type=str, help='Path to output file')
    parser.add_argument('--no-preview', action='store_true', help='Disable preview window')
    
    args = parser.parse_args()
    
    if not args.video and not args.image:
        print("Error: Please specify either --video or --image")
        parser.print_help()
        return
    
    if args.video and args.image:
        print("Error: Please specify either --video or --image, not both")
        return
    
    show_preview = not args.no_preview
    
    if args.video:
        if not os.path.exists(args.video):
            print(f"Error: Video file not found: {args.video}")
            return
        
        # Generate output filename if not provided
        if not args.output:
            base_name = os.path.splitext(os.path.basename(args.video))[0]
            args.output = f"{base_name}_ultra_detection.mp4"
        
        process_video_ultra(args.video, args.output, show_preview)
    
    elif args.image:
        if not os.path.exists(args.image):
            print(f"Error: Image file not found: {args.image}")
            return
        
        # Generate output filename if not provided
        if not args.output:
            base_name = os.path.splitext(os.path.basename(args.image))[0]
            args.output = f"{base_name}_ultra_detection.jpg"
        
        # For images, we'll use the video processing function with a single frame
        # This is a simplified approach for demonstration
        print("Image processing not implemented in this version. Use --video instead.")

if __name__ == "__main__":
    main()

