#!/usr/bin/env python3
"""
Human Detection System using YOLOv8s
Detects and tracks humans in real-time from webcam or video feed
"""

import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort
import time
import argparse


class HumanDetector:
    def __init__(self, model_path='yolov8s.pt', conf_threshold=0.5, iou_threshold=0.45):
        """
        Initialize the human detector
        
        Args:
            model_path: Path to YOLOv8 model file
            conf_threshold: Confidence threshold for detections
            iou_threshold: IOU threshold for NMS
        """
        print(f"Loading YOLOv8 model from {model_path}...")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.tracker = Sort()
        
        # COCO dataset class ID for person is 0
        self.person_class_id = 0
        
        # Colors for visualization
        self.colors = {}
        
        print("Model loaded successfully!")
    
    def get_color(self, track_id):
        """Get a consistent color for each track ID"""
        if track_id not in self.colors:
            # Generate a random but consistent color for this ID
            np.random.seed(int(track_id))
            self.colors[track_id] = tuple(map(int, np.random.randint(0, 255, 3)))
        return self.colors[track_id]
    
    def detect_humans(self, frame):
        """
        Detect humans in a frame
        
        Args:
            frame: Input image frame (BGR format)
            
        Returns:
            detections: List of detections [x1, y1, x2, y2, confidence]
        """
        # Run YOLOv8 inference
        results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)
        
        detections = []
        
        # Process results
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get class ID
                class_id = int(box.cls[0])
                
                # Only process person detections (class 0 in COCO)
                if class_id == self.person_class_id:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0])
                    
                    detections.append([x1, y1, x2, y2, confidence])
        
        return np.array(detections) if detections else np.empty((0, 5))
    
    def draw_detections(self, frame, tracked_objects):
        """
        Draw bounding boxes and tracking information on frame
        
        Args:
            frame: Input image frame
            tracked_objects: Tracked objects from SORT tracker
            
        Returns:
            annotated_frame: Frame with drawn bounding boxes
        """
        annotated_frame = frame.copy()
        
        for obj in tracked_objects:
            x1, y1, x2, y2, track_id = obj[:5]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            track_id = int(track_id)
            
            # Get color for this track
            color = self.get_color(track_id)
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Calculate center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Draw center point
            cv2.circle(annotated_frame, (center_x, center_y), 5, color, -1)
            
            # Draw label with track ID
            label = f"Person #{track_id}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # Draw label background
            cv2.rectangle(annotated_frame, 
                         (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), 
                         color, -1)
            
            # Draw label text
            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw crosshair at center
            crosshair_size = 10
            cv2.line(annotated_frame, 
                    (center_x - crosshair_size, center_y), 
                    (center_x + crosshair_size, center_y), 
                    (0, 255, 0), 2)
            cv2.line(annotated_frame, 
                    (center_x, center_y - crosshair_size), 
                    (center_x, center_y + crosshair_size), 
                    (0, 255, 0), 2)
        
        return annotated_frame
    
    def process_video(self, source=0, display=True, save_output=None):
        """
        Process video stream for human detection
        
        Args:
            source: Video source (0 for webcam, or path to video file)
            display: Whether to display the output
            save_output: Path to save output video (optional)
        """
        # Open video capture
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video properties: {width}x{height} @ {fps} FPS")
        
        # Setup video writer if saving output
        writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(save_output, fourcc, fps, (width, height))
            print(f"Saving output to {save_output}")
        
        frame_count = 0
        start_time = time.time()
        
        print("\nStarting detection... Press 'q' to quit")
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("End of video stream")
                    break
                
                frame_count += 1
                
                # Detect humans
                detections = self.detect_humans(frame)
                
                # Update tracker
                tracked_objects = self.tracker.update(detections)
                
                # Draw detections
                annotated_frame = self.draw_detections(frame, tracked_objects)
                
                # Calculate and display FPS
                elapsed_time = time.time() - start_time
                current_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                
                # Add info overlay
                info_text = f"FPS: {current_fps:.1f} | Humans: {len(tracked_objects)}"
                cv2.putText(annotated_frame, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Display frame
                if display:
                    cv2.imshow('Human Detection - YOLOv8s', annotated_frame)
                
                # Save frame
                if writer:
                    writer.write(annotated_frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nQuitting...")
                    break
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()
            
            # Print statistics
            elapsed_time = time.time() - start_time
            avg_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            print(f"\nProcessed {frame_count} frames in {elapsed_time:.2f} seconds")
            print(f"Average FPS: {avg_fps:.2f}")


def main():
    parser = argparse.ArgumentParser(description='Human Detection using YOLOv8s')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for webcam, or path to video file)')
    parser.add_argument('--model', type=str, default='yolov8s.pt',
                       help='Path to YOLOv8 model file')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold (0-1)')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='IOU threshold for NMS (0-1)')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable display window')
    parser.add_argument('--save', type=str, default=None,
                       help='Path to save output video')
    
    args = parser.parse_args()
    
    # Convert source to int if it's a number (webcam)
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Initialize detector
    detector = HumanDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou
    )
    
    # Process video
    detector.process_video(
        source=source,
        display=not args.no_display,
        save_output=args.save
    )


if __name__ == '__main__':
    main()
