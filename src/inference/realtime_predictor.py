"""
Real-Time Sign Language Predictor

This module handles real-time inference from webcam feed,
combining MediaPipe hand detection with the trained model for predictions.

Features:
    - Real-time webcam capture
    - Hand detection and preprocessing
    - Model inference with temporal smoothing
    - FPS tracking
    - Confidence-based filtering
"""

import cv2
import torch
import numpy as np
from collections import deque
from typing import Optional, Tuple
import time

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from src.preprocessing.mediapipe_processor import MediaPipeProcessor
from src.models.mobilenet_lstm import MobileNetLSTM


class RealtimePredictor:
    """
    Real-time ASL gesture prediction from webcam
    
    Args:
        model_path (str): Path to trained model checkpoint
        config (dict): Configuration dictionary
        device (str): Device to use ('cuda' or 'cpu', default: 'auto')
    """
    
    def __init__(
        self,
        model_path: str,
        config: dict,
        device: str = 'auto'
    ):
        self.config = config
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # Initialize MediaPipe processor
        mp_config = config.get('mediapipe', {})
        self.mp_processor = MediaPipeProcessor(
            hand_detection_confidence=mp_config.get('hand_detection_confidence', 0.7),
            hand_tracking_confidence=mp_config.get('hand_tracking_confidence', 0.5),
            max_num_hands=mp_config.get('max_num_hands', 1),
            face_detection_confidence=mp_config.get('face_detection_confidence', 0.5),
            detect_face=True
        )
        
        # Class labels (A-Z + special classes: del, nothing, space)
        self.classes = [chr(i) for i in range(ord('A'), ord('Z') + 1)] + ['del', 'nothing', 'space']
        
        # Inference configuration
        inf_config = config.get('inference', {})
        self.confidence_threshold = inf_config.get('confidence_threshold', 0.7)
        self.temporal_window = inf_config.get('temporal_window', 5)
        
        # Temporal smoothing buffer
        self.prediction_buffer = deque(maxlen=self.temporal_window)
        
        # FPS tracking
        self.fps_buffer = deque(maxlen=30)
        self.last_time = time.time()
        
        # Model input size
        self.input_size = tuple(config['model']['input_size'])
        
        # Normalization parameters (ImageNet)
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])
    
    def _load_model(self, model_path: str) -> MobileNetLSTM:
        """Load trained model from checkpoint"""
        print(f"Loading model from: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Create model
        model = MobileNetLSTM(
            num_classes=self.config['model']['num_classes'],
            lstm_hidden_size=self.config['model']['lstm_hidden_size'],
            lstm_num_layers=self.config['model']['lstm_num_layers'],
            dropout=self.config['model']['dropout'],
            pretrained=False  # Using saved weights
        ).to(self.device)
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"Model loaded successfully (Val Acc: {checkpoint.get('val_acc', 0):.2f}%)")
        
        return model
    
    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for model input
        
        Args:
            image (np.ndarray): Input image (BGR)
            
        Returns:
            torch.Tensor: Preprocessed tensor of shape (1, 3, 224, 224)
        """
        # Convert BGR to RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to model input size
        resized = cv2.resize(rgb, self.input_size, interpolation=cv2.INTER_LINEAR)
        
        # Normalize to [0, 1]
        normalized = resized.astype(np.float32) / 255.0
        
        # Apply ImageNet normalization
        normalized = (normalized - self.mean) / self.std
        
        # Convert to tensor (C, H, W) - ensure float32 for model compatibility
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).float()
        
        # Add batch dimension (1, C, H, W)
        tensor = tensor.unsqueeze(0)
        
        return tensor.to(self.device)
    
    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Predict ASL gesture from image
        
        Args:
            image (np.ndarray): Input image (preprocessed for model)
            
        Returns:
            tuple: (predicted_class, confidence)
        """
        # Preprocess
        input_tensor = self.preprocess_image(image)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(input_tensor, sequence_length=1)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_idx = probabilities.max(1)
        
        predicted_class = self.classes[predicted_idx.item()]
        confidence_value = confidence.item()
        
        return predicted_class, confidence_value
    
    def predict_with_smoothing(
        self, 
        predicted_class: str, 
        confidence: float
    ) -> Tuple[Optional[str], float]:
        """
        Apply temporal smoothing to predictions
        
        Args:
            predicted_class (str): Current prediction
            confidence (float): Current confidence
            
        Returns:
            tuple: (smoothed_prediction, smoothed_confidence) or (None, 0) if below threshold
        """
        # Add to buffer
        self.prediction_buffer.append((predicted_class, confidence))
        
        # Get most common prediction
        if len(self.prediction_buffer) >= self.temporal_window:
            predictions = [p[0] for p in self.prediction_buffer]
            confidences = [p[1] for p in self.prediction_buffer]
            
            # Count occurrences
            from collections import Counter
            pred_counts = Counter(predictions)
            most_common_pred = pred_counts.most_common(1)[0][0]
            
            # Average confidence for most común prediction
            avg_confidence = np.mean([
                conf for pred, conf in self.prediction_buffer 
                if pred == most_common_pred
            ])
            
            # Check threshold
            if avg_confidence >= self.confidence_threshold:
                return most_common_pred, avg_confidence
        
        return None, 0.0
    
    def update_fps(self):
        """Update FPS calculation"""
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time)
        self.fps_buffer.append(fps)
        self.last_time = current_time
    
    def get_fps(self) -> float:
        """Get average FPS"""
        if len(self.fps_buffer) > 0:
            return np.mean(self.fps_buffer)
        return 0.0
    
    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Process a single frame: detect hand, predict gesture
        
        Args:
            frame (np.ndarray): Input frame from webcam
            
        Returns:
            dict: Results containing:
                - 'hand_detected': bool
                - 'prediction': str or None
                - 'confidence': float
                - 'hand_bbox': tuple or None
                - 'fps': float
                - 'hand_landmarks': np.ndarray or None
        """
        self.update_fps()
        
        # Process with MediaPipe
        mp_result = self.mp_processor.process_frame(frame)
        
        result = {
            'hand_detected': mp_result['hand_detected'],
            'prediction': None,
            'confidence': 0.0,
            'hand_bbox': mp_result['hand_bbox'],
            'fps': self.get_fps(),
            'hand_landmarks': mp_result['hand_landmarks']
        }
        
        # If hand detected, predict gesture
        if mp_result['hand_detected'] and mp_result['hand_crop'] is not None:
            # Predict from hand crop
            pred_class, pred_conf = self.predict(mp_result['hand_crop'])
            
            # Apply temporal smoothing
            smoothed_pred, smoothed_conf = self.predict_with_smoothing(
                pred_class, pred_conf
            )
            
            result['prediction'] = smoothed_pred
            result['confidence'] = smoothed_conf
        
        return result
    
    def run(
        self, 
        camera_id: int = 0,
        window_name: str = 'ASL Recognition',
        show_visualization: bool = True
    ):
        """
        Run real-time prediction from webcam
        
        Args:
            camera_id (int): Camera device ID
            window_name (str): Window name for display
            show_visualization (bool): Whether to show visualization
        """
        print(f"Starting webcam capture (Camera ID: {camera_id})...")
        print("Press 'q' to quit")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        # Set resolution
        cam_config = self.config.get('camera', {})
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_config.get('default_width', 640))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_config.get('default_height', 480))
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                # Process frame
                result = self.process_frame(frame)
                
                # Visualization
                if show_visualization:
                    vis_frame = self._visualize_result(frame, result)
                    cv2.imshow(window_name, vis_frame)
                
                # Exit on 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.mp_processor.close()
            print("Capture stopped")
    
    def _visualize_result(self, frame: np.ndarray, result: dict) -> np.ndarray:
        """Visualize prediction results on frame"""
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]
        
        # Draw hand bounding box
        if result['hand_bbox'] is not None:
            x, y, box_w,box_h = result['hand_bbox']
            cv2.rectangle(vis_frame, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2)
        
        # Draw hand landmarks
        if result['hand_landmarks'] is not None:
            for lm_x, lm_y, _ in result['hand_landmarks']:
                px, py = int(lm_x * w), int(lm_y * h)
                cv2.circle(vis_frame, (px, py), 3, (0, 255, 0), -1)
        
        # Draw prediction
        if result['prediction'] is not None:
            # Prediction text
            text = f"{result['prediction']}: {result['confidence']*100:.1f}%"
            cv2.putText(
                vis_frame,
                text,
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3
            )
        else:
            # No prediction
            status = "No hand detected" if not result['hand_detected'] else "Low confidence"
            cv2.putText(
                vis_frame,
                status,
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2
            )
        
        # Draw FPS
        fps_text = f"FPS: {result['fps']:.1f}"
        cv2.putText(
            vis_frame,
            fps_text,
            (w - 150, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )
        
        return vis_frame
    
    def close(self):
        """Release resources"""
        self.mp_processor.close()


def main():
    """Main function for testing"""
    import yaml
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Model path
    model_path = os.path.join(config['data']['models_path'], 'best_model.pth')
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using: python src/training/train.py")
        return
    
    # Create predictor
    predictor = RealtimePredictor(model_path, config)
    
    # Run
    predictor.run(camera_id=config['camera']['camera_id'])


if __name__ == "__main__":
    main()
