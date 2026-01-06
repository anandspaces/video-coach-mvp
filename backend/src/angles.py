# src/angles.py

import math

def calculate_angle(point1, point2, point3) -> float:
    """
    Calculate angle between three points.
    Point2 is the vertex of the angle.
    
    Args:
        point1, point2, point3: MediaPipe landmark objects with x, y attributes
    
    Returns:
        Angle in degrees (0-180)
    """
    try:
        # Get coordinates
        x1, y1 = point1.x, point1.y
        x2, y2 = point2.x, point2.y
        x3, y3 = point3.x, point3.y
        
        # Calculate angle using atan2
        angle = math.degrees(
            math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2)
        )
        
        # Normalize to 0-180 range
        angle = abs(angle)
        if angle > 180:
            angle = 360 - angle
            
        return round(angle, 2)
        
    except Exception as e:
        print(f"Error calculating angle: {e}")
        return 0.0