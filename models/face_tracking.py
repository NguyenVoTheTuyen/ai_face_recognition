import numpy as np
import cv2
import logging
from typing import List, Tuple, Dict, Optional
from collections import defaultdict
import time

logger = logging.getLogger(__name__)

class FaceTracker:
    """
    Face Tracking sử dụng SORT (Simple Online and Realtime Tracking) algorithm
    để theo dõi khuôn mặt qua nhiều frame và tránh nhận diện lặp lại
    """
    
    def __init__(self, max_disappeared=30, max_distance=100, min_hits=3):
        """
        Khởi tạo Face Tracker
        
        Args:
            max_disappeared (int): Số frame tối đa khuôn mặt có thể biến mất trước khi bị xóa
            max_distance (float): Khoảng cách tối đa để gán ID (pixels)
            min_hits (int): Số lần phát hiện tối thiểu để tạo track mới
        """
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_hits = min_hits
        
        # Tracking data
        self.next_id = 1
        self.tracks = {}  # {track_id: track_data}
        self.disappeared = {}  # {track_id: disappeared_count}
        self.last_recognition = {}  # {track_id: (name, confidence, timestamp)}
        
        # Recognition cooldown (seconds)
        self.recognition_cooldown = 30.0
        
        logger.info(f"✅ Khởi tạo Face Tracker - Max disappeared: {max_disappeared}, Max distance: {max_distance}")
    
    def update(self, face_locations: List[Tuple], recognized_faces: List[Tuple] = None) -> Dict:
        """
        Cập nhật tracking với danh sách khuôn mặt mới
        
        Args:
            face_locations: List of (top, right, bottom, left) bounding boxes
            recognized_faces: List of (name, confidence) tuples (optional)
            
        Returns:
            Dict với tracking results: {track_id: {'bbox': bbox, 'name': name, 'confidence': conf}}
        """
        current_time = time.time()
        
        # Tăng disappeared count cho tất cả tracks hiện tại
        for track_id in list(self.disappeared.keys()):
            self.disappeared[track_id] += 1
        
        # Xóa tracks đã biến mất quá lâu
        tracks_to_delete = []
        for track_id, disappeared_count in self.disappeared.items():
            if disappeared_count > self.max_disappeared:
                tracks_to_delete.append(track_id)
        
        for track_id in tracks_to_delete:
            self._delete_track(track_id)
        
        # Nếu không có khuôn mặt mới, trả về empty
        if not face_locations:
            return {}
        
        # Tạo centroids từ bounding boxes
        centroids = []
        for (top, right, bottom, left) in face_locations:
            center_x = (left + right) / 2.0
            center_y = (top + bottom) / 2.0
            centroids.append((center_x, center_y))
        
        # Nếu chưa có tracks, tạo mới
        if not self.tracks:
            for i, (centroid, bbox) in enumerate(zip(centroids, face_locations)):
                self._create_track(centroid, bbox, recognized_faces[i] if recognized_faces else None)
        else:
            # Gán khuôn mặt mới với tracks hiện tại
            self._update_tracks(centroids, face_locations, recognized_faces)
        
        # Trả về kết quả tracking
        return self._get_tracking_results(current_time)
    
    def _create_track(self, centroid: Tuple[float, float], bbox: Tuple, recognition: Tuple = None):
        """Tạo track mới"""
        track_id = self.next_id
        self.next_id += 1
        
        self.tracks[track_id] = {
            'centroid': centroid,
            'bbox': bbox,
            'hits': 1,
            'last_seen': time.time()
        }
        
        self.disappeared[track_id] = 0
        
        # Lưu thông tin nhận dạng nếu có
        if recognition:
            name, confidence = recognition
            self.last_recognition[track_id] = (name, confidence, time.time())
            logger.info(f"🆕 Tạo track mới ID {track_id} cho {name} (confidence: {confidence:.2f})")
        else:
            logger.info(f"🆕 Tạo track mới ID {track_id} (chưa nhận dạng)")
    
    def _update_tracks(self, centroids: List[Tuple], bboxes: List[Tuple], recognized_faces: List[Tuple] = None):
        """Cập nhật tracks hiện tại với centroids mới"""
        if not self.tracks:
            return
        
        # Tính khoảng cách giữa centroids hiện tại và mới
        track_ids = list(self.tracks.keys())
        track_centroids = [self.tracks[tid]['centroid'] for tid in track_ids]
        
        # Sử dụng Hungarian algorithm để gán optimal
        distances = self._compute_distances(track_centroids, centroids)
        assignments = self._assign_tracks(distances)
        
        # Cập nhật tracks đã được gán
        used_centroid_indices = set()
        for track_idx, centroid_idx in assignments.items():
            if centroid_idx is not None:
                track_id = track_ids[track_idx]
                centroid = centroids[centroid_idx]
                bbox = bboxes[centroid_idx]
                
                # Cập nhật track
                self.tracks[track_id]['centroid'] = centroid
                self.tracks[track_id]['bbox'] = bbox
                self.tracks[track_id]['hits'] += 1
                self.tracks[track_id]['last_seen'] = time.time()
                self.disappeared[track_id] = 0
                
                # Cập nhật thông tin nhận dạng nếu có
                if recognized_faces and centroid_idx < len(recognized_faces):
                    name, confidence = recognized_faces[centroid_idx]
                    self.last_recognition[track_id] = (name, confidence, time.time())
                
                used_centroid_indices.add(centroid_idx)
        
        # Tạo tracks mới cho centroids chưa được gán
        for i, (centroid, bbox) in enumerate(zip(centroids, bboxes)):
            if i not in used_centroid_indices:
                recognition = recognized_faces[i] if recognized_faces and i < len(recognized_faces) else None
                self._create_track(centroid, bbox, recognition)
    
    def _compute_distances(self, track_centroids: List[Tuple], centroids: List[Tuple]) -> np.ndarray:
        """Tính khoảng cách Euclidean giữa track centroids và centroids mới"""
        if not track_centroids or not centroids:
            return np.array([])
        
        distances = np.zeros((len(track_centroids), len(centroids)))
        for i, track_centroid in enumerate(track_centroids):
            for j, centroid in enumerate(centroids):
                distances[i, j] = np.sqrt(
                    (track_centroid[0] - centroid[0])**2 + 
                    (track_centroid[1] - centroid[1])**2
                )
        
        return distances
    
    def _assign_tracks(self, distances: np.ndarray) -> Dict[int, Optional[int]]:
        """Gán tracks với centroids mới sử dụng greedy assignment"""
        if distances.size == 0:
            return {}
        
        assignments = {}
        used_centroids = set()
        
        # Sắp xếp theo khoảng cách
        indices = np.argsort(distances, axis=1)
        
        for track_idx in range(len(distances)):
            for centroid_idx in indices[track_idx]:
                if centroid_idx not in used_centroids and distances[track_idx, centroid_idx] < self.max_distance:
                    assignments[track_idx] = centroid_idx
                    used_centroids.add(centroid_idx)
                    break
            else:
                assignments[track_idx] = None
        
        return assignments
    
    def _delete_track(self, track_id: int):
        """Xóa track"""
        if track_id in self.tracks:
            del self.tracks[track_id]
        if track_id in self.disappeared:
            del self.disappeared[track_id]
        if track_id in self.last_recognition:
            del self.last_recognition[track_id]
        
        logger.debug(f"🗑️ Xóa track ID {track_id}")
    
    def _get_tracking_results(self, current_time: float) -> Dict:
        """Lấy kết quả tracking hiện tại"""
        results = {}
        
        for track_id, track_data in self.tracks.items():
            # Kiểm tra cooldown cho recognition
            name = "Unknown"
            confidence = 0.0
            
            if track_id in self.last_recognition:
                last_name, last_confidence, last_time = self.last_recognition[track_id]
                if current_time - last_time < self.recognition_cooldown:
                    name = last_name
                    confidence = last_confidence
            
            results[track_id] = {
                'bbox': track_data['bbox'],
                'centroid': track_data['centroid'],
                'name': name,
                'confidence': confidence,
                'hits': track_data['hits'],
                'last_seen': track_data['last_seen']
            }
        
        return results
    
    def get_active_tracks(self) -> List[int]:
        """Lấy danh sách track IDs đang hoạt động"""
        return list(self.tracks.keys())
    
    def get_track_info(self, track_id: int) -> Optional[Dict]:
        """Lấy thông tin chi tiết của một track"""
        if track_id not in self.tracks:
            return None
        
        track_data = self.tracks[track_id]
        name = "Unknown"
        confidence = 0.0
        
        if track_id in self.last_recognition:
            name, confidence, _ = self.last_recognition[track_id]
        
        return {
            'track_id': track_id,
            'bbox': track_data['bbox'],
            'centroid': track_data['centroid'],
            'name': name,
            'confidence': confidence,
            'hits': track_data['hits'],
            'last_seen': track_data['last_seen'],
            'disappeared': self.disappeared.get(track_id, 0)
        }
    
    def force_recognize_track(self, track_id: int, name: str, confidence: float):
        """Buộc nhận dạng một track"""
        if track_id in self.tracks:
            self.last_recognition[track_id] = (name, confidence, time.time())
            logger.info(f"🎯 Buộc nhận dạng track {track_id} là {name} (confidence: {confidence:.2f})")
    
    def get_statistics(self) -> Dict:
        """Lấy thống kê tracking"""
        active_tracks = len(self.tracks)
        recognized_tracks = len([tid for tid in self.tracks.keys() if tid in self.last_recognition])
        
        return {
            'total_tracks': self.next_id - 1,
            'active_tracks': active_tracks,
            'recognized_tracks': recognized_tracks,
            'max_disappeared': self.max_disappeared,
            'max_distance': self.max_distance,
            'min_hits': self.min_hits
        }
    
    def reset(self):
        """Reset toàn bộ tracking"""
        self.tracks.clear()
        self.disappeared.clear()
        self.last_recognition.clear()
        self.next_id = 1
        logger.info("🔄 Reset Face Tracker")
