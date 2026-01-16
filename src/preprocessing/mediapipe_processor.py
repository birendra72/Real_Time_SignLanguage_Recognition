"""
MediaPipe Processor for Hand and Face Keypoint Extraction

This module uses MediaPipe to detect and track hands and faces in real-time,
extracting keypoints for robust sign language recognition.

Features:
    - Hand detection and tracking (21 landmarks per hand)
    - Face mesh detection (468 facial landmarks)
    - Bounding box extraction for hand region
    - Normalized landmark coordinates
    - Support for non-manual cues (facial expressions)
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, Optional, Dict, List


class MediaPipeProcessor:
    """
    Real-time hand and face keypoint extraction using MediaPipe
    
    Args:
        hand_detection_confidence (float): Minimum confidence for hand detection (default: 0.7)
        hand_tracking_confidence (float): Minimum confidence for hand tracking (default: 0.5)
        max_num_hands (int): Maximum number of hands to detect (default: 1)
        face_detection_confidence (float): Minimum confidence for face detection (default: 0.5)
        detect_face (bool): Whether to detect face landmarks (default: True)
    """
    
    def __init__(
        self,
        hand_detection_confidence=0.7,
        hand_tracking_confidence=0.5,
        max_num_hands=1,
        face_detection_confidence=0.5,
        detect_face=True
    ):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=hand_detection_confidence,
            min_tracking_confidence=hand_tracking_confidence
        )
        
        # Initialize MediaPipe Face Mesh (if needed)
        self.detect_face = detect_face
        if detect_face:
            self.mp_face = mp.solutions.face_mesh
            self.face_mesh = self.mp_face.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                min_detection_confidence=face_detection_confidence
            )
        
        # Drawing utilities
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Store configuration
        self.max_num_hands = max_num_hands
        
    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a single frame to extract hand and face landmarks
        
        Args:
            frame (np.ndarray): Input frame (BGR format from OpenCV)
            
        Returns:
            Dict containing:
                - 'hand_detected': bool, whether hand was detected
                - 'hand_landmarks': np.ndarray of shape (21, 3) or None
                - 'hand_bbox': tuple (x, y, w, h) or None
                - 'hand_crop': np.ndarray cropped hand region or None
                - 'face_detected': bool, whether face was detected (if enabled)
                - 'face_landmarks': np.ndarray of shape (468, 3) or None (if enabled)
        """
        result = {
            'hand_detected': False,
            'hand_landmarks': None,
            'hand_bbox': None,
            'hand_crop': None,
            'face_detected': False,
            'face_landmarks': None
        }
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        # Process hands
        hand_results = self.hands.process(frame_rgb)
        
        if hand_results.multi_hand_landmarks:
            # Get first hand (primary hand)
            hand_landmarks = hand_results.multi_hand_landmarks[0]
            
            # Extract normalized landmarks as numpy array
            landmarks_array = np.array([
                [lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark
            ])  # Shape: (21, 3)
            
            # Calculate bounding box
            bbox = self._get_hand_bbox(landmarks_array, w, h)
            
            # Crop hand region
            if bbox is not None:
                x, y, box_w, box_h = bbox
                hand_crop = frame[y:y+box_h, x:x+box_w].copy()
                result['hand_crop'] = hand_crop
            
            result['hand_detected'] = True
            result['hand_landmarks'] = landmarks_array
            result['hand_bbox'] = bbox
        
        # Process face (if enabled)
        if self.detect_face:
            face_results = self.face_mesh.process(frame_rgb)
            
            if face_results.multi_face_landmarks:
                face_landmarks = face_results.multi_face_landmarks[0]
                
                # Extract normalized landmarks
                face_landmarks_array = np.array([
                    [lm.x, lm.y, lm.z] for lm in face_landmarks.landmark
                ])  # Shape: (468, 3)
                
                result['face_detected'] = True
                result['face_landmarks'] = face_landmarks_array
        
        return result
    
    def _get_hand_bbox(
        self, 
        landmarks: np.ndarray, 
        img_w: int, 
        img_h: int, 
        padding: float = 0.2
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Calculate bounding box from hand landmarks with padding
        
        Args:
            landmarks (np.ndarray): Hand landmarks (21, 3) in normalized coordinates
            img_w (int): Image width
            img_h (int): Image height
            padding (float): Padding ratio around bounding box (default: 0.2)
            
        Returns:
            Tuple (x, y, w, h) or None if invalid
        """
        # Convert normalized coordinates to pixel coordinates
        x_coords = landmarks[:, 0] * img_w
        y_coords = landmarks[:, 1] * img_h
        
        # Get bounding box
        x_min, x_max = int(np.min(x_coords)), int(np.max(x_coords))
        y_min, y_max = int(np.min(y_coords)), int(np.max(y_coords))
        
        # Add padding
        width = x_max - x_min
        height = y_max - y_min
        
        pad_x = int(width * padding)
        pad_y = int(height * padding)
        
        x_min = max(0, x_min - pad_x)
        y_min = max(0, y_min - pad_y)
        x_max = min(img_w, x_max + pad_x)
        y_max = min(img_h, y_max + pad_y)
        
        # Ensure square bounding box (better for model input)
        width = x_max - x_min
        height = y_max - y_min
        max_side = max(width, height)
        
        # Center the square
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2
        
        x_min = max(0, center_x - max_side // 2)
        y_min = max(0, center_y - max_side // 2)
        x_max = min(img_w, x_min + max_side)
        y_max = min(img_h, y_min + max_side)
        
        # Adjust if boundary exceeded
        width = x_max - x_min
        height = y_max - y_min
        
        if width > 0 and height > 0:
            return (x_min, y_min, width, height)
        
        return None
    
    def draw_landmarks(
        self, 
        frame: np.ndarray, 
        process_result: Dict,
        draw_hand: bool = True,
        draw_face: bool = False,
        draw_bbox: bool = True
    ) -> np.ndarray:
        """
        Draw hand and face landmarks on frame for visualization
        
        Args:
            frame (np.ndarray): Input frame
            process_result (Dict): Result from process_frame()
            draw_hand (bool): Whether to draw hand landmarks (default: True)
            draw_face (bool): Whether to draw face mesh (default: False)
            draw_bbox (bool): Whether to draw bounding box (default: True)
            
        Returns:
            np.ndarray: Frame with drawn landmarks
        """
        frame_copy = frame.copy()
        h, w = frame.shape[:2]
        
        # Draw hand landmarks
        if draw_hand and process_result['hand_detected']:
            landmarks = process_result['hand_landmarks']
            
            # Convert to pixel coordinates and draw
            for idx, (x, y, z) in enumerate(landmarks):
                px, py = int(x * w), int(y * h)
                cv2.circle(frame_copy, (px, py), 3, (0, 255, 0), -1)
            
            # Draw connections
            connections = self.mp_hands.HAND_CONNECTIONS
            for connection in connections:
                start_idx, end_idx = connection
                start_point = landmarks[start_idx]
                end_point = landmarks[end_idx]
                
                start_px = (int(start_point[0] * w), int(start_point[1] * h))
                end_px = (int(end_point[0] * w), int(end_point[1] * h))
                
                cv2.line(frame_copy, start_px, end_px, (0, 255, 0), 2)
        
        # Draw bounding box
        if draw_bbox and process_result['hand_bbox'] is not None:
            x, y, box_w, box_h = process_result['hand_bbox']
            cv2.rectangle(
                frame_copy, 
                (x, y), 
                (x + box_w, y + box_h), 
                (255, 0, 0), 
                2
            )
            cv2.putText(
                frame_copy,
                "Hand",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )
        
        # Draw face landmarks (simplified - only key points)
        if draw_face and process_result['face_detected']:
            face_landmarks = process_result['face_landmarks']
            # Draw only a subset of face landmarks for clarity
            key_indices = [10, 152, 234, 454, 93, 323]  # Key facial points
            for idx in key_indices:
                if idx < len(face_landmarks):
                    x, y, z = face_landmarks[idx]
                    px, py = int(x * w), int(y * h)
                    cv2.circle(frame_copy, (px, py), 2, (0, 0, 255), -1)
        
        return frame_copy
    
    def preprocess_for_model(
        self,
        hand_crop: np.ndarray,
        target_size: Tuple[int, int] = (224, 224)
    ) -> np.ndarray:
        """
        Preprocess cropped hand image for model input
        
        Args:
            hand_crop (np.ndarray): Cropped hand region
            target_size (Tuple[int, int]): Target size for resizing (default: 224x224)
            
        Returns:
            np.ndarray: Preprocessed image normalized to [0, 1]
        """
        # Resize to target size
        resized = cv2.resize(hand_crop, target_size, interpolation=cv2.INTER_LINEAR)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        return normalized
    
    def close(self):
        """Release resources"""
        self.hands.close()
        if self.detect_face:
            self.face_mesh.close()


def test_mediapipe():
    """Test MediaPipe processor with webcam"""
    print("Testing MediaPipe Processor...")
    print("Press 'q' to quit")
    
    # Initialize processor
    processor = MediaPipeProcessor(
        hand_detection_confidence=0.7,
        hand_tracking_confidence=0.5,
        max_num_hands=1,
        detect_face=True
    )
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Process frame
            result = processor.process_frame(frame)
            
            # Draw landmarks
            vis_frame = processor.draw_landmarks(
                frame, 
                result,
                draw_hand=True,
                draw_face=True,
                draw_bbox=True
            )
            
            # Display detection status
            status_text = ""
            if result['hand_detected']:
                status_text += "Hand: ✓ "
            else:
                status_text += "Hand: ✗ "
            
            if result['face_detected']:
                status_text += "Face: ✓"
            else:
                status_text += "Face: ✗"
            
            cv2.putText(
                vis_frame,
                status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if result['hand_detected'] else (0, 0, 255),
                2
            )
            
            # Show frame
            cv2.imshow('MediaPipe Test', vis_frame)
            
            # Exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        processor.close()
        print("Test completed!")


if __name__ == "__main__":
    test_mediapipe()
