# src/pose_detector.py

import cv2
import numpy as np
import mediapipe as mp
import base64
from typing import Optional, Dict

from src.angles import calculate_angle
from src.pose_rules import evaluate_pose

class PoseDetector:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
    def process_frame(self, base64_image: str) -> Optional[Dict]:
        """Process a video frame and return pose analysis"""
        try:
            # Decode base64 image
            image_data = base64.b64decode(
                base64_image.split(',')[1] if ',' in base64_image else base64_image
            )
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return None
            
            # Convert to RGB for MediaPipe
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.pose.process(image_rgb)
            
            if not results.pose_landmarks:
                return None
            
            # Extract landmarks
            landmarks = results.pose_landmarks.landmark
            
            # Calculate joint angles
            joint_angles = self.calculate_joint_angles(landmarks)
            
            # Evaluate pose
            pose_eval = evaluate_pose(joint_angles, landmarks)
            
            return {
                "pose": pose_eval["pose_name"],
                "confidence": pose_eval["confidence"],
                "errors": pose_eval["errors"],
                "joint_angles": joint_angles,
                "landmarks_detected": True
            }
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            return None
    
    def calculate_joint_angles(self, landmarks) -> Dict[str, float]:
        """Calculate key joint angles from landmarks"""
        mp_pose = self.mp_pose.PoseLandmark
        
        angles = {}
        
        try:
            # Left elbow
            angles["left_elbow"] = calculate_angle(
                landmarks[mp_pose.LEFT_SHOULDER],
                landmarks[mp_pose.LEFT_ELBOW],
                landmarks[mp_pose.LEFT_WRIST]
            )
            
            # Right elbow
            angles["right_elbow"] = calculate_angle(
                landmarks[mp_pose.RIGHT_SHOULDER],
                landmarks[mp_pose.RIGHT_ELBOW],
                landmarks[mp_pose.RIGHT_WRIST]
            )
            
            # Left knee
            angles["left_knee"] = calculate_angle(
                landmarks[mp_pose.LEFT_HIP],
                landmarks[mp_pose.LEFT_KNEE],
                landmarks[mp_pose.LEFT_ANKLE]
            )
            
            # Right knee
            angles["right_knee"] = calculate_angle(
                landmarks[mp_pose.RIGHT_HIP],
                landmarks[mp_pose.RIGHT_KNEE],
                landmarks[mp_pose.RIGHT_ANKLE]
            )
            
            # Left hip
            angles["left_hip"] = calculate_angle(
                landmarks[mp_pose.LEFT_SHOULDER],
                landmarks[mp_pose.LEFT_HIP],
                landmarks[mp_pose.LEFT_KNEE]
            )
            
            # Right hip
            angles["right_hip"] = calculate_angle(
                landmarks[mp_pose.RIGHT_SHOULDER],
                landmarks[mp_pose.RIGHT_HIP],
                landmarks[mp_pose.RIGHT_KNEE]
            )
            
            # Left shoulder
            angles["left_shoulder"] = calculate_angle(
                landmarks[mp_pose.LEFT_ELBOW],
                landmarks[mp_pose.LEFT_SHOULDER],
                landmarks[mp_pose.LEFT_HIP]
            )
            
            # Right shoulder
            angles["right_shoulder"] = calculate_angle(
                landmarks[mp_pose.RIGHT_ELBOW],
                landmarks[mp_pose.RIGHT_SHOULDER],
                landmarks[mp_pose.RIGHT_HIP]
            )
            
        except Exception as e:
            print(f"Error calculating angles: {e}")
        
        return angles