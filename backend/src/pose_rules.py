# src/pose_rules.py

from typing import Dict, List, Tuple

def evaluate_pose(joint_angles: Dict[str, float], landmarks) -> Dict:
    """
    Evaluate pose and detect errors based on joint angles.
    
    Args:
        joint_angles: Dictionary of joint angles
        landmarks: MediaPipe pose landmarks
    
    Returns:
        Dictionary with pose_name, confidence, and errors
    """
    
    # Detect which pose the user is attempting
    pose_name, confidence = detect_pose_type(joint_angles, landmarks)
    
    # Check for errors based on detected pose
    errors = check_pose_errors(pose_name, joint_angles)
    
    return {
        "pose_name": pose_name,
        "confidence": confidence,
        "errors": errors
    }


def detect_pose_type(joint_angles: Dict[str, float], landmarks) -> Tuple[str, float]:
    """
    Detect which yoga pose is being performed.
    
    Returns:
        Tuple of (pose_name, confidence_score)
    """
    
    left_knee = joint_angles.get("left_knee", 180)
    right_knee = joint_angles.get("right_knee", 180)
    left_hip = joint_angles.get("left_hip", 180)
    right_hip = joint_angles.get("right_hip", 180)
    left_shoulder = joint_angles.get("left_shoulder", 90)
    right_shoulder = joint_angles.get("right_shoulder", 90)
    
    # Tree Pose - one leg straight, other bent
    if (left_knee < 100 and right_knee > 160) or (right_knee < 100 and left_knee > 160):
        return "tree_pose", 0.8
    
    # Warrior II - one knee bent ~90°, other straight, wide stance
    if 80 < left_knee < 120 and 160 < right_knee < 180:
        return "warrior_ii", 0.85
    
    if 80 < right_knee < 120 and 160 < left_knee < 180:
        return "warrior_ii", 0.85
    
    # Mountain Pose - standing straight, neutral position
    if (left_knee > 160 and right_knee > 160 and 
        left_hip > 160 and right_hip > 160):
        return "mountain_pose", 0.9
    
    # Chair Pose - both knees bent evenly, hips back
    if 70 < left_knee < 120 and 70 < right_knee < 120 and abs(left_knee - right_knee) < 15:
        return "chair_pose", 0.75
    
    # Downward Dog - hips high, knees straight, arms extended
    if (left_knee > 150 and right_knee > 150 and 
        (left_hip < 100 or right_hip < 100)):
        return "downward_dog", 0.7
    
    # Plank - straight body line
    if (left_knee > 160 and right_knee > 160 and
        140 < left_hip < 180 and 140 < right_hip < 180 and
        70 < left_shoulder < 110 and 70 < right_shoulder < 110):
        return "plank", 0.75
    
    # Unknown pose
    return "unknown", 0.3


def check_pose_errors(pose_name: str, joint_angles: Dict[str, float]) -> List[str]:
    """
    Check for common errors in specific poses.
    
    Args:
        pose_name: Name of detected pose
        joint_angles: Dictionary of joint angles
    
    Returns:
        List of error descriptions
    """
    errors = []
    
    if pose_name == "warrior_ii":
        errors.extend(_check_warrior_ii_errors(joint_angles))
    
    elif pose_name == "tree_pose":
        errors.extend(_check_tree_pose_errors(joint_angles))
    
    elif pose_name == "chair_pose":
        errors.extend(_check_chair_pose_errors(joint_angles))
    
    elif pose_name == "mountain_pose":
        errors.extend(_check_mountain_pose_errors(joint_angles))
    
    elif pose_name == "downward_dog":
        errors.extend(_check_downward_dog_errors(joint_angles))
    
    elif pose_name == "plank":
        errors.extend(_check_plank_errors(joint_angles))
    
    return errors


def _check_warrior_ii_errors(joint_angles: Dict[str, float]) -> List[str]:
    """Check Warrior II specific errors"""
    errors = []
    
    left_knee = joint_angles.get("left_knee", 180)
    right_knee = joint_angles.get("right_knee", 180)
    left_shoulder = joint_angles.get("left_shoulder", 90)
    right_shoulder = joint_angles.get("right_shoulder", 90)
    
    # Determine which is the front leg
    front_knee = min(left_knee, right_knee)
    
    # Front knee should be ~90 degrees
    if front_knee < 80:
        errors.append("front_knee_too_bent")
    elif front_knee > 110:
        errors.append("front_knee_too_straight")
    
    # Check shoulder alignment
    if abs(left_shoulder - right_shoulder) > 20:
        errors.append("shoulders_tilted")
    
    return errors


def _check_tree_pose_errors(joint_angles: Dict[str, float]) -> List[str]:
    """Check Tree Pose specific errors"""
    errors = []
    
    left_knee = joint_angles.get("left_knee", 180)
    right_knee = joint_angles.get("right_knee", 180)
    left_hip = joint_angles.get("left_hip", 180)
    right_hip = joint_angles.get("right_hip", 180)
    
    # Standing leg should be straight
    if left_knee < 160 and right_knee < 160:
        errors.append("standing_leg_bent")
    
    # Check hip alignment
    if abs(left_hip - right_hip) > 25:
        errors.append("hips_misaligned")
    
    return errors


def _check_chair_pose_errors(joint_angles: Dict[str, float]) -> List[str]:
    """Check Chair Pose specific errors"""
    errors = []
    
    left_knee = joint_angles.get("left_knee", 180)
    right_knee = joint_angles.get("right_knee", 180)
    
    # Knees should be even
    if abs(left_knee - right_knee) > 15:
        errors.append("uneven_knees")
    
    # Should be deep enough (knees bent)
    if left_knee > 110 or right_knee > 110:
        errors.append("not_deep_enough")
    
    return errors


def _check_mountain_pose_errors(joint_angles: Dict[str, float]) -> List[str]:
    """Check Mountain Pose specific errors"""
    errors = []
    
    left_shoulder = joint_angles.get("left_shoulder", 90)
    right_shoulder = joint_angles.get("right_shoulder", 90)
    
    # Shoulders should be relaxed and even
    if abs(left_shoulder - right_shoulder) > 15:
        errors.append("shoulders_uneven")
    
    return errors


def _check_downward_dog_errors(joint_angles: Dict[str, float]) -> List[str]:
    """Check Downward Dog specific errors"""
    errors = []
    
    left_knee = joint_angles.get("left_knee", 180)
    right_knee = joint_angles.get("right_knee", 180)
    
    # Knees should be straight
    if left_knee < 150 or right_knee < 150:
        errors.append("knees_bent")
    
    return errors


def _check_plank_errors(joint_angles: Dict[str, float]) -> List[str]:
    """Check Plank specific errors"""
    errors = []
    
    left_hip = joint_angles.get("left_hip", 180)
    right_hip = joint_angles.get("right_hip", 180)
    
    # Hips should not sag or pike
    if left_hip > 180 or right_hip > 180:
        errors.append("hips_sagging")
    elif left_hip < 140 or right_hip < 140:
        errors.append("hips_too_high")
    
    return errors