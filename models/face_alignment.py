import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

class FaceAlignment:
    """Class để cắt và căn chỉnh khuôn mặt (Face Alignment)"""
    
    def __init__(self, face_size=(256, 256), enable_landmark_alignment=True):
        """
        Khởi tạo FaceAlignment
        
        Args:
            face_size (tuple): Kích thước chuẩn cho face alignment (width, height)
            enable_landmark_alignment (bool): Bật/tắt alignment dựa trên landmark
        """
        self.face_size = face_size
        self.enable_landmark_alignment = enable_landmark_alignment
        
        # Landmark points cho alignment (mắt, mũi, miệng)
        self.landmark_points = np.array([
            [30.2946, 51.6963],  # Left eye
            [65.5318, 51.5014],  # Right eye
            [48.0252, 71.7366],  # Nose
            [33.5493, 92.3655],  # Left mouth
            [62.7299, 92.2041]   # Right mouth
        ], dtype=np.float32)
        
        logger.info(f"✅ Khởi tạo Face Alignment thành công - Kích thước: {face_size}")
    
    def extract_face(self, frame: np.ndarray, face_location: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Cắt khuôn mặt từ frame
        
        Args:
            frame: Frame ảnh gốc
            face_location: Vị trí khuôn mặt (top, right, bottom, left)
            
        Returns:
            Ảnh khuôn mặt đã cắt hoặc None nếu lỗi
        """
        try:
            top, right, bottom, left = face_location
            
            # Đảm bảo tọa độ trong giới hạn frame
            h, w = frame.shape[:2]
            top = max(0, top)
            left = max(0, left)
            bottom = min(h, bottom)
            right = min(w, right)
            
            # Kiểm tra kích thước hợp lệ
            if bottom <= top or right <= left:
                logger.warning("Kích thước khuôn mặt không hợp lệ")
                return None
            
            # Cắt khuôn mặt
            face_crop = frame[top:bottom, left:right]
            
            if face_crop.size == 0:
                logger.warning("Khuôn mặt cắt được có kích thước 0")
                return None
            
            return face_crop
            
        except Exception as e:
            logger.error(f"Lỗi khi cắt khuôn mặt: {e}")
            return None
    
    def resize_face(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Resize khuôn mặt về kích thước chuẩn với chất lượng cao nhất
        
        Args:
            face_crop: Ảnh khuôn mặt đã cắt
            
        Returns:
            Ảnh khuôn mặt đã resize với chất lượng cao
        """
        try:
            # 1. Giữ ảnh tự nhiên, không enhance quá mức
            enhanced_crop = face_crop  # Sử dụng ảnh gốc để giữ tự nhiên
            
            # 2. Resize với interpolation tốt nhất - luôn dùng LANCZOS4 cho chất lượng cao
            resized_face = cv2.resize(enhanced_crop, self.face_size, interpolation=cv2.INTER_LANCZOS4)
            
            # 3. Chỉ áp dụng CLAHE nhẹ để cải thiện contrast tự nhiên
            if len(resized_face.shape) == 3:
                lab = cv2.cvtColor(resized_face, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8))  # Giảm clipLimit
                l = clahe.apply(l)
                enhanced_lab = cv2.merge([l, a, b])
                resized_face = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            
            # 4. Không sharpening để giữ hoàn toàn tự nhiên
            
            return resized_face
            
        except Exception as e:
            logger.error(f"Lỗi khi resize khuôn mặt: {e}")
            return face_crop
    
    def _enhance_face_quality(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Cải thiện chất lượng ảnh khuôn mặt trước khi resize
        """
        try:
            # 1. Giảm noise với bilateral filter
            denoised = cv2.bilateralFilter(face_crop, 9, 75, 75)
            
            # 2. Cải thiện contrast với CLAHE
            if len(denoised.shape) == 3:
                lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
                l = clahe.apply(l)
                enhanced_lab = cv2.merge([l, a, b])
                enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            else:
                enhanced = denoised
            
            # 3. Tăng độ sắc nét nhẹ
            kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
            sharpened = cv2.filter2D(enhanced, -1, kernel)
            
            return np.clip(sharpened, 0, 255).astype(np.uint8)
            
        except Exception as e:
            logger.warning(f"Lỗi khi enhance face quality: {e}")
            return face_crop
    
    def _post_process_aligned_face(self, aligned_face: np.ndarray) -> np.ndarray:
        """
        Post-processing tối thiểu để giữ ảnh tự nhiên
        """
        try:
            # Chỉ áp dụng CLAHE nhẹ để cải thiện contrast tự nhiên
            if len(aligned_face.shape) == 3:
                lab = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8,8))  # Rất nhẹ
                l = clahe.apply(l)
                enhanced_lab = cv2.merge([l, a, b])
                final_face = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            else:
                final_face = aligned_face
            
            # Không sharpening, không contrast adjustment để giữ hoàn toàn tự nhiên
            return final_face
            
        except Exception as e:
            logger.warning(f"Lỗi khi post-process aligned face: {e}")
            return aligned_face
    
    def align_face_landmarks(self, face_crop: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """
        Căn chỉnh khuôn mặt dựa trên landmark (mắt, mũi, miệng)
        
        Args:
            face_crop: Ảnh khuôn mặt đã cắt
            landmarks: Landmark points từ InsightFace
            
        Returns:
            Ảnh khuôn mặt đã căn chỉnh
        """
        try:
            if landmarks is None or len(landmarks) < 5:
                logger.warning("Không đủ landmark points để alignment")
                return self.resize_face(face_crop)
            
            # Lấy 5 điểm landmark chính (mắt, mũi, miệng)
            if len(landmarks) >= 5:
                # Sử dụng 5 điểm đầu tiên
                src_points = landmarks[:5].astype(np.float32)
            else:
                logger.warning("Không đủ landmark points")
                return self.resize_face(face_crop)
            
            # Tính toán transformation matrix
            dst_points = self.landmark_points * np.array([self.face_size[0]/112, self.face_size[1]/112])
            
            # Đảm bảo format đúng cho getAffineTransform
            # Cần 3 điểm, mỗi điểm có 2 tọa độ (x, y)
            src_3_points = src_points[:3].reshape(-1, 2).astype(np.float32)
            dst_3_points = dst_points[:3].reshape(-1, 2).astype(np.float32)
            
            # Kiểm tra format
            if src_3_points.shape != (3, 2) or dst_3_points.shape != (3, 2):
                logger.warning(f"Landmark format không đúng: src={src_3_points.shape}, dst={dst_3_points.shape}")
                return self.resize_face(face_crop)
            
            # Tìm transformation matrix
            transform_matrix = cv2.getAffineTransform(src_3_points, dst_3_points)
            
            # Áp dụng transformation
            aligned_face = cv2.warpAffine(
                face_crop, 
                transform_matrix, 
                self.face_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101
            )
            
            return aligned_face
            
        except Exception as e:
            logger.error(f"Lỗi khi align khuôn mặt với landmark: {e}")
            return self.resize_face(face_crop)
    
    def process_face(self, frame: np.ndarray, face_location: Tuple[int, int, int, int], 
                    landmarks: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Xử lý hoàn chỉnh một khuôn mặt: cắt + resize + alignment
        
        Args:
            frame: Frame ảnh gốc
            face_location: Vị trí khuôn mặt (top, right, bottom, left)
            landmarks: Landmark points từ InsightFace (optional)
            
        Returns:
            Ảnh khuôn mặt đã xử lý hoàn chỉnh hoặc None nếu lỗi
        """
        try:
            # Bước 1: Cắt khuôn mặt
            face_crop = self.extract_face(frame, face_location)
            if face_crop is None:
                return None
            
            # Bước 2: Alignment với landmark nếu có
            if self.enable_landmark_alignment and landmarks is not None:
                aligned_face = self.align_face_landmarks(face_crop, landmarks)
            else:
                aligned_face = self.resize_face(face_crop)
            
            return aligned_face
            
        except Exception as e:
            logger.error(f"Lỗi khi xử lý khuôn mặt: {e}")
            return None
    
    def process_multiple_faces(self, frame: np.ndarray, face_locations: List[Tuple[int, int, int, int]], 
                              landmarks_list: Optional[List[np.ndarray]] = None) -> List[np.ndarray]:
        """
        Xử lý nhiều khuôn mặt cùng lúc
        
        Args:
            frame: Frame ảnh gốc
            face_locations: Danh sách vị trí khuôn mặt
            landmarks_list: Danh sách landmark points (optional)
            
        Returns:
            Danh sách ảnh khuôn mặt đã xử lý
        """
        processed_faces = []
        
        for i, face_location in enumerate(face_locations):
            landmarks = landmarks_list[i] if landmarks_list and i < len(landmarks_list) else None
            processed_face = self.process_face(frame, face_location, landmarks)
            
            if processed_face is not None:
                processed_faces.append(processed_face)
        
        return processed_faces
    
    def draw_alignment_info(self, frame: np.ndarray, face_locations: List[Tuple[int, int, int, int]], 
                           processed_faces: List[np.ndarray]) -> np.ndarray:
        """
        Vẽ thông tin alignment lên frame
        
        Args:
            frame: Frame ảnh gốc
            face_locations: Danh sách vị trí khuôn mặt
            processed_faces: Danh sách ảnh khuôn mặt đã xử lý
            
        Returns:
            Frame với thông tin alignment
        """
        try:
            frame_with_info = frame.copy()
            
            for i, (face_location, processed_face) in enumerate(zip(face_locations, processed_faces)):
                top, right, bottom, left = face_location
                
                # Vẽ bounding box
                cv2.rectangle(frame_with_info, (left, top), (right, bottom), (0, 255, 0), 2)
                
                # Vẽ thông tin alignment
                info_text = f"Face {i+1}: {processed_face.shape[1]}x{processed_face.shape[0]}"
                cv2.putText(frame_with_info, info_text, (left, top - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Vẽ tổng số khuôn mặt đã xử lý
            total_text = f"Aligned Faces: {len(processed_faces)}"
            cv2.putText(frame_with_info, total_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            return frame_with_info
            
        except Exception as e:
            logger.error(f"Lỗi khi vẽ thông tin alignment: {e}")
            return frame
    
    def save_aligned_faces(self, processed_faces: List[np.ndarray], output_dir: str = "aligned_faces") -> List[str]:
        """
        Lưu các ảnh khuôn mặt đã alignment
        
        Args:
            processed_faces: Danh sách ảnh khuôn mặt đã xử lý
            output_dir: Thư mục lưu ảnh
            
        Returns:
            Danh sách đường dẫn file đã lưu
        """
        import os
        import time
        
        try:
            # Tạo thư mục nếu chưa có
            os.makedirs(output_dir, exist_ok=True)
            
            saved_paths = []
            timestamp = int(time.time())
            
            for i, face in enumerate(processed_faces):
                filename = f"aligned_face_{timestamp}_{i}.jpg"
                filepath = os.path.join(output_dir, filename)
                
                # Lưu với chất lượng tự nhiên (85% quality)
                cv2.imwrite(filepath, face, [cv2.IMWRITE_JPEG_QUALITY, 85])
                saved_paths.append(filepath)
            
            logger.info(f"Đã lưu {len(saved_paths)} ảnh khuôn mặt vào {output_dir}")
            return saved_paths
            
        except Exception as e:
            logger.error(f"Lỗi khi lưu ảnh khuôn mặt: {e}")
            return []