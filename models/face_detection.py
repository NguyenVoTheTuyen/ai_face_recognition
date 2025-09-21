import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict, Any
import os
import json
from datetime import datetime

# Import các module khác
try:
    import insightface
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    logging.warning("InsightFace not available")

from .face_alignment import FaceAlignment
from .face_embedding import FaceEmbedding

logger = logging.getLogger(__name__)

class FaceDetector:
    """Face Detection với InsightFace - FIXED VERSION"""
    
    def __init__(self, 
                 rtsp_url: str = None,
                 face_confidence: float = 0.75,
                 face_size: Tuple[int, int] = (512, 512),
                 enable_landmark_alignment: bool = True,
                 enable_embedding: bool = True,
                 embedding_model: str = 'insightface',
                 enable_tracking: bool = False,
                 tracking_threshold: float = 0.7):
        
        self.rtsp_url = rtsp_url
        self.face_confidence = face_confidence
        self.enable_landmark_alignment = enable_landmark_alignment
        self.enable_embedding = enable_embedding
        self.embedding_model = embedding_model
        self.enable_tracking = enable_tracking
        self.tracking_threshold = tracking_threshold
        
        # Khởi tạo InsightFace
        self.app = None
        if INSIGHTFACE_AVAILABLE:
            try:
                self.app = insightface.app.FaceAnalysis()
                # FIXED: Giảm threshold để detect được ảnh từ thispersondoesnotexist.com
                self.app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.3)
                logger.info("✅ InsightFace initialized successfully")
            except Exception as e:
                logger.error(f"❌ Failed to initialize InsightFace: {e}")
                self.app = None
        
        # Khởi tạo Face Alignment
        self.face_alignment = FaceAlignment(
            face_size=face_size,
            enable_landmark_alignment=enable_landmark_alignment
        )
        
        # Khởi tạo Face Embedding
        if enable_embedding:
            self.face_embedding = FaceEmbedding(
                model_name=embedding_model,
                embedding_size=512,
                enable_face_recognition=True
            )
            # TRUYỀN INSIGHTFACE INSTANCE
            if INSIGHTFACE_AVAILABLE and embedding_model == 'insightface' and self.app:
                self.face_embedding.model = self.app
                logger.info("✅ Face Embedding sử dụng chung InsightFace instance")
        else:
            self.face_embedding = None
        
        # Lưu InsightFace faces
        self.insightface_faces = []
    
    def detect_faces_in_frame(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces trong frame và lưu InsightFace faces"""
        if self.app is None:
            logger.warning("InsightFace app not initialized")
            return []
        
        try:
            # Detect faces với InsightFace
            faces = self.app.get(frame)
            
            # Lưu InsightFace faces để sử dụng cho embedding
            self.insightface_faces = faces
            
            # Convert to bounding boxes - FIXED: Sử dụng bbox trực tiếp từ InsightFace
            face_locations = []
            for face in faces:
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox
                
                # FIXED: Không mở rộng bounding box để tránh noise
                # Chỉ đảm bảo tọa độ trong giới hạn frame
                h, w = frame.shape[:2]
                x1 = max(0, min(x1, w-1))
                y1 = max(0, min(y1, h-1))
                x2 = max(x1+1, min(x2, w))
                y2 = max(y1+1, min(y2, h))
                
                # FIXED: Sử dụng format (top, right, bottom, left) như code gốc
                face_locations.append((y1, x2, y2, x1))
            
            logger.info(f"✅ Detected {len(face_locations)} faces with InsightFace")
            return face_locations
            
        except Exception as e:
            logger.error(f"❌ Error detecting faces: {e}")
            return []
    
    def align_faces(self, frame: np.ndarray, face_locations: List[Tuple[int, int, int, int]]) -> List[np.ndarray]:
        """Align faces từ frame - FIXED: Sử dụng landmarks từ InsightFace"""
        if not face_locations:
            return []
        
        try:
            aligned_faces = []
            
            # FIXED: Sử dụng InsightFace faces để có landmarks
            if self.insightface_faces and len(self.insightface_faces) >= len(face_locations):
                logger.info("✅ Using InsightFace faces for alignment with landmarks")
                
                for i, face_location in enumerate(face_locations):
                    if i < len(self.insightface_faces):
                        insightface_face = self.insightface_faces[i]
                        
                        # Cắt khuôn mặt từ frame
                        top, right, bottom, left = face_location
                        face_image = frame[top:bottom, left:right]
                        
                        if face_image.size > 0:
                            # Sử dụng landmarks từ InsightFace nếu có
                            landmarks = None
                            if hasattr(insightface_face, 'kps') and insightface_face.kps is not None:
                                landmarks = insightface_face.kps
                                logger.info(f"✅ Using landmarks for face {i}: {landmarks.shape}")
                            
                            # Align với landmarks
                            aligned_face = self.face_alignment.process_face(frame, face_location, landmarks)
                            if aligned_face is not None:
                                aligned_faces.append(aligned_face)
            else:
                # Fallback: align đơn giản không có landmarks
                logger.warning("⚠️ Fallback: Aligning faces without landmarks")
                for face_location in face_locations:
                    top, right, bottom, left = face_location
                    face_image = frame[top:bottom, left:right]
                    
                    if face_image.size > 0:
                        aligned_face = self.face_alignment.resize_face(face_image)
                        if aligned_face is not None:
                            aligned_faces.append(aligned_face)
            
            logger.info(f"✅ Aligned {len(aligned_faces)} faces")
            return aligned_faces
            
        except Exception as e:
            logger.error(f"❌ Error aligning faces: {e}")
            return []
    
    def recognize_faces(self, aligned_faces: List[np.ndarray], threshold: float = 0.70) -> List[Tuple[str, float]]:
        """Recognize faces với direct embedding"""
        if not self.enable_embedding or not self.face_embedding or not aligned_faces:
            return [("Unknown", 0.0)] * len(aligned_faces)
        
        try:
            # SỬ DỤNG INSIGHTFACE FACES TRỰC TIẾP
            if self.insightface_faces and len(self.insightface_faces) >= len(aligned_faces):
                logger.info("✅ Using InsightFace faces directly for recognition")
                
                # Extract embeddings từ InsightFace faces
                embeddings = []
                for i, face in enumerate(self.insightface_faces[:len(aligned_faces)]):
                    if hasattr(face, 'embedding') and face.embedding is not None:
                        embeddings.append(face.embedding)
                        logger.info(f"✅ Direct embedding extracted for face {i}: {face.embedding.shape}")
                    else:
                        # Fallback to aligned face
                        embedding = self.face_embedding.extract_embedding(aligned_faces[i])
                        embeddings.append(embedding)
                
                # Thực hiện recognition
                return self.face_embedding.recognize_faces_with_embeddings(embeddings, threshold)
            else:
                # Fallback to old method
                logger.warning("⚠️ Using fallback recognition method")
                embeddings = []
                for face_image in aligned_faces:
                    embedding = self.face_embedding.extract_embedding(face_image)
                    embeddings.append(embedding)
                
                return self.face_embedding.recognize_faces_with_embeddings(embeddings, threshold)
                
        except Exception as e:
            logger.error(f"Error recognizing faces: {e}")
            return [("Unknown", 0.0)] * len(aligned_faces)
    
    def add_face_to_database(self, name: str, aligned_faces: List[np.ndarray]) -> int:
        """Add face to database với direct embedding"""
        if not self.enable_embedding or not self.face_embedding or not aligned_faces:
            return 0
        
        success_count = 0
        
        # SỬ DỤNG INSIGHTFACE FACES TRỰC TIẾP
        if self.insightface_faces and len(self.insightface_faces) >= len(aligned_faces):
            logger.info("✅ Using InsightFace faces directly for database")
            
            for i, face in enumerate(self.insightface_faces[:len(aligned_faces)]):
                face_name = f"{name}_{i+1}" if len(aligned_faces) > 1 else name
                
                if hasattr(face, 'embedding') and face.embedding is not None:
                    # Sử dụng embedding trực tiếp từ InsightFace face
                    self.face_embedding.face_database[face_name] = face.embedding
                    self.face_embedding._save_face_database()
                    success_count += 1
                    logger.info(f"✅ Added {face_name} to database using direct embedding")
                else:
                    # Fallback to old method
                    if self.face_embedding.add_face_to_database(face_name, aligned_faces[i]):
                        success_count += 1
        else:
            # Fallback to old method
            logger.warning("⚠️ Using fallback database method")
            for i, face_image in enumerate(aligned_faces):
                face_name = f"{name}_{i+1}" if len(aligned_faces) > 1 else name
                if self.face_embedding.add_face_to_database(face_name, face_image):
                    success_count += 1
        
        return success_count
    
    def get_face_count(self, frame: np.ndarray = None) -> int:
        """Get số lượng khuôn mặt trong frame"""
        if frame is None:
            return 0
        
        try:
            face_locations = self.detect_faces_in_frame(frame)
            return len(face_locations)
        except Exception as e:
            logger.error(f"Error getting face count: {e}")
            return 0
    
    def get_database_info(self):
        """Get database info"""
        if not self.enable_embedding or not self.face_embedding:
            return {"error": "Face embedding not enabled"}
        
        return self.face_embedding.get_database_info()
