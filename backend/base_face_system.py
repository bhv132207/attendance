import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

class BaseFaceSystem(ABC):
    """
    Abstract base class for all face recognition systems.
    Provides a common interface and shared utility methods.
    """
    def __init__(self, recognition_threshold: float = 0.6):
        self.recognition_threshold = recognition_threshold

    @abstractmethod
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces in an image and return bounding boxes."""
        pass

    @abstractmethod
    def get_face_encoding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract a face encoding from an image containing a single face."""
        pass

    @abstractmethod
    def process_class_photo(self, image: np.ndarray) -> List[np.ndarray]:
        """Process a class photo and extract all face encodings."""
        pass

    @abstractmethod
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> float:
        """Compare two face encodings and return a similarity score."""
        pass

    def is_same_person(self, encoding1: np.ndarray, encoding2: np.ndarray) -> bool:
        """Determine if two encodings belong to the same person based on the threshold."""
        similarity = self.compare_faces(encoding1, encoding2)
        return similarity >= self.recognition_threshold

    def _remove_duplicate_faces(self, faces_list: List[Tuple[int, int, int, int]], overlap_thresh: float = 0.4) -> List[Tuple[int, int, int, int]]:
        """
        Remove overlapping face detections using non-maximum suppression.
        A general utility that can be used by any detection implementation.
        """
        if not faces_list:
            return []

        # Convert to int for calculations
        boxes = np.array([[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h in faces_list])
        
        if len(boxes) == 0:
            return []

        pick = []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        idxs = np.argsort(y2)

        while len(idxs) > 0:
            last = len(idxs) - 1
            i = idxs[last]
            pick.append(i)

            # Find the largest (x, y) coordinates for the start of the bounding box
            # and the smallest (x, y) coordinates for the end of the bounding box
            xx1 = np.maximum(x1[i], x1[idxs[:last]])
            yy1 = np.maximum(y1[i], y1[idxs[:last]])
            xx2 = np.minimum(x2[i], x2[idxs[:last]])
            yy2 = np.minimum(y2[i], y2[idxs[:last]])

            # Compute the width and height of the bounding box
            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)

            # Compute the ratio of overlap
            overlap = (w * h) / area[idxs[:last]]

            # Delete all indexes from the index list that have overlap
            idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlap_thresh)[0])))

        # Return only the bounding boxes that were picked
        final_faces = []
        for i in pick:
            w = x2[i] - x1[i]
            h = y2[i] - y1[i]
            final_faces.append((x1[i], y1[i], w, h))
            
        return final_faces