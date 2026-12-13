import cv2
import numpy as np

class SurveillanceZone:
    """Zone polygonale surveillée (ex: zone interdite, entrée de parking)."""

    def __init__(self, points, name="zone_1", color=(0, 0, 255)):
        self.points = np.array(points, dtype=np.int32)
        self.name = name
        self.color = color

    def contains_point(self, x, y):
        result = cv2.pointPolygonTest(self.points, (float(x), float(y)), False)
        return result >= 0

    def contains_box(self, box_xyxy):
        """Teste l'intrusion à partir du centre bas de la boîte
        (approximation de la position au sol d'une personne)."""
        x1, y1, x2, y2 = box_xyxy
        cx = (x1 + x2) / 2
        cy = y2
        return self.contains_point(cx, cy)

    def draw(self, frame, active=False):
        overlay = frame.copy()
        fill_color = (0, 0, 255) if active else self.color
        cv2.fillPoly(overlay, [self.points], fill_color)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, dst=frame)
        cv2.polylines(frame, [self.points], True, fill_color, 2)
        cv2.putText(frame, self.name, tuple(self.points[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, fill_color, 2)
        return frame