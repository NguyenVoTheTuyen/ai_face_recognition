import cv2
import threading
import time
import logging
from .face_detection import FaceDetector
import numpy as np

logger = logging.getLogger(__name__)

class RTSPCamera:
    def __init__(self, rtsp_url, enable_face_detection=True, detection_method='mediapipe', 
                 face_confidence=0.7, enable_alignment=True, face_size=(224, 224),
                 enable_embedding=True, embedding_model='insightface', enable_tracking=True):
        self.rtsp_url = rtsp_url
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.enable_face_detection = enable_face_detection
        self.enable_alignment = enable_alignment
        self.face_size = face_size
        self.enable_embedding = enable_embedding
        self.embedding_model = embedding_model
        self.enable_tracking = enable_tracking
        
        # Khởi tạo Face Detector với Face Alignment + Embedding
        if self.enable_face_detection:
            self.face_detector = FaceDetector(
                rtsp_url=rtsp_url,
                face_confidence=face_confidence,
                face_size=face_size,
                enable_landmark_alignment=enable_alignment,
                enable_embedding=enable_embedding,
                embedding_model=embedding_model,
                enable_tracking=enable_tracking
            )
        else:
            self.face_detector = None
        
    def connect(self):
        """Kết nối đến RTSP stream"""
        try:
            logger.info(f"Đang kết nối đến: {self.rtsp_url}")
            
            # Thử các backend khác nhau (ưu tiên FFMPEG cho HEVC)
            backends = [
                (cv2.CAP_FFMPEG, "FFMPEG"),
                (cv2.CAP_GSTREAMER, "GSTREAMER"), 
                (cv2.CAP_ANY, "ANY"),
                (cv2.CAP_V4L2, "V4L2")
            ]
            
            for backend_id, backend_name in backends:
                try:
                    logger.info(f"Thử backend: {backend_name}")
                    self.cap = cv2.VideoCapture(self.rtsp_url, backend_id)
                    
                    # Set timeout và codec options
                    self.cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)  # Tăng timeout
                    self.cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)
                    
                    # Cấu hình cho HEVC/H.265
                    if backend_name == "FFMPEG":
                        # Bỏ qua lỗi HEVC reference frame
                        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'H264'))
                        # Cấu hình camera để tối ưu chất lượng detection
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Giảm buffer để tránh lag
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Tăng resolution cho detection tốt hơn
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)  # HD quality
                        self.cap.set(cv2.CAP_PROP_FPS, 30)  # Đảm bảo 30 FPS
                        self.cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.5)  # Tối ưu brightness
                        self.cap.set(cv2.CAP_PROP_CONTRAST, 0.5)  # Tối ưu contrast
                    
                    if self.cap.isOpened():
                        # Test đọc 1 frame
                        ret, frame = self.cap.read()
                        if ret and frame is not None:
                            logger.info(f"✅ Kết nối thành công với {backend_name}")
                            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                            return True
                        else:
                            logger.warning(f"Backend {backend_name}: Kết nối được nhưng không đọc được frame")
                    else:
                        logger.warning(f"Backend {backend_name}: Không thể mở stream")
                        
                    self.cap.release()
                    
                except Exception as e:
                    logger.warning(f"Backend {backend_name} failed: {e}")
                    continue
            
            logger.error("❌ Không thể kết nối với bất kỳ backend nào")
            return False
            
        except Exception as e:
            logger.error(f"Lỗi khi kết nối RTSP: {e}")
            return False
    
    def start_streaming(self):
        """Bắt đầu streaming"""
        if not self.connect():
            logger.error("Không thể kết nối đến camera. Kiểm tra:")
            logger.error("1. Camera có đang hoạt động không?")
            logger.error("2. RTSP URL có đúng không?")
            logger.error("3. Username/password có đúng không?")
            logger.error("4. Network có thể truy cập camera không?")
            return False
            
        self.running = True
        
        def stream_loop():
            """Vòng lặp streaming với tối ưu hóa hiệu suất"""
            frame_count = 0
            last_face_detection_time = 0
            face_detection_interval = 0.5  # Chỉ detect mỗi 0.5 giây
            consecutive_failures = 0
            max_failures = 10
            hevc_error_count = 0
            max_hevc_errors = 50
            
            while self.running:
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    consecutive_failures = 0
                    hevc_error_count = 0
                    
                    # Giữ ảnh tự nhiên, không enhance quá mức
                    # frame = self._enhance_frame_quality(frame)  # Tắt enhancement để giữ tự nhiên
                    
                    current_time = time.time()
                
                    # Chỉ detect face mỗi 0.5 giây để giảm tải
                    if (self.enable_face_detection and self.face_detector and 
                        current_time - last_face_detection_time >= face_detection_interval):
                        try:
                            logger.debug("🔍 Bắt đầu phát hiện và alignment khuôn mặt...")
                            
                            # FIXED: Detect faces và align với InsightFace
                            face_locations = self.face_detector.detect_faces_in_frame(frame)
                            aligned_faces = self.face_detector.align_faces(frame, face_locations)
                            embeddings = self.face_detector.insightface_faces
                            landmarks_list = []  # Không cần landmarks cho RTSP
                            tracking_results = {}  # Không cần tracking cho RTSP
                            
                            if face_locations and aligned_faces:
                                # FIXED: Sử dụng aligned_faces từ InsightFace thay vì tự crop
                                logger.info(f"✅ RTSP: Using {len(aligned_faces)} InsightFace aligned faces")
                                # Không cần chuẩn hóa thêm vì InsightFace đã xử lý tốt
                                
                                # Xử lý tracking results cho greeting
                                if tracking_results:
                                    # Chào hỏi dựa trên tracking results
                                    for track_id, track_data in tracking_results.items():
                                        name = track_data['name']
                                        confidence = track_data['confidence']
                                        
                                        if name != "Unknown" and confidence > 0.7:
                                            # Kiểm tra xem đã chào track này chưa (trong 30 giây)
                                            last_greeting_key = f"greeting_track_{track_id}"
                                            if not hasattr(self, last_greeting_key) or current_time - getattr(self, last_greeting_key, 0) > 30:
                                                print(f"👋 Xin chào {name}! (Track ID: {track_id}, Độ tin cậy: {confidence:.2f})")
                                                setattr(self, last_greeting_key, current_time)
                                
                                # FIXED: Nhận dạng truyền thống với chào hỏi cải tiến
                                elif self.enable_embedding and aligned_faces:
                                    recognized_faces = self.face_detector.recognize_faces(aligned_faces, threshold=0.70)
                                    logger.info(f"🎯 Nhận dạng: {[f'{name} ({conf:.2f})' for name, conf in recognized_faces]}")
                                    
                                    # Chào hỏi người dùng mới với thông báo rõ ràng
                                    for i, (name, confidence) in enumerate(recognized_faces):
                                        if name != "Unknown" and confidence > 0.70:
                                            # Kiểm tra xem đã chào người này chưa (trong 60 giây)
                                            last_greeting_key = f"greeting_{name}_{i}"
                                            if not hasattr(self, last_greeting_key) or current_time - getattr(self, last_greeting_key, 0) > 60:
                                                # Hiển thị thông báo chào mừng rõ ràng
                                                greeting_message = f"👋 XIN CHÀO {name.upper()}!"
                                                confidence_message = f"🎯 Độ tin cậy: {confidence:.2f} ({confidence*100:.0f}%)"
                                                status_message = f"✅ Hệ thống đã nhận dạng thành công!"
                                                
                                                print("=" * 60)
                                                print(greeting_message)
                                                print(confidence_message)
                                                print(status_message)
                                                print("=" * 60)
                                                
                                                setattr(self, last_greeting_key, current_time)
                                
                                # KHÔNG vẽ bounding box để tránh delay
                                # Chỉ log thông tin nhận dạng
                                if tracking_results:
                                    recognized_count = len([t for t in tracking_results.values() if t['name'] != 'Unknown'])
                                    logger.info(f"✅ Phát hiện {len(face_locations)} khuôn mặt, tracking {len(tracking_results)} tracks, nhận dạng {recognized_count} người")
                                else:
                                    logger.info(f"✅ Phát hiện {len(face_locations)} khuôn mặt")
                                
                                # # Lưu aligned faces mỗi 10 giây để tránh spam
                                # if current_time - getattr(self, 'last_save_time', 0) > 10:
                                #     saved_paths = self.face_detector.save_aligned_faces(aligned_faces)
                                #     if saved_paths:
                                #         logger.info(f"💾 Đã lưu {len(saved_paths)} ảnh aligned")
                                #     self.last_save_time = current_time
                            else:
                                logger.debug("Không có khuôn mặt được phát hiện")
                            
                            last_face_detection_time = current_time
                        except Exception as e:
                            logger.error(f"Lỗi khi phát hiện và alignment khuôn mặt: {e}")
                
                    # Skip frames để giảm tải (chỉ xử lý mỗi 3 frame)
                    if frame_count % 3 == 0:
                        with self.lock:
                            self.frame = frame.copy()
                    
                    frame_count += 1
                    
                else:
                    consecutive_failures += 1
                    hevc_error_count += 1
                    
                    # Log khác nhau cho HEVC errors vs general errors
                    if hevc_error_count <= max_hevc_errors:
                        logger.debug(f"HEVC decode error (lần thứ {hevc_error_count}) - tiếp tục...")
                    else:
                        logger.warning(f"Không thể đọc frame từ camera (lần thứ {consecutive_failures})")
                    
                    # Chỉ dừng nếu có quá nhiều lỗi liên tiếp (không phải HEVC)
                    if consecutive_failures >= max_failures:
                        logger.error("Quá nhiều lỗi đọc frame, dừng streaming")
                        self.running = False
                        break
                    
                    # Nếu có quá nhiều lỗi HEVC, thử reconnect
                    if hevc_error_count >= max_hevc_errors:
                        logger.warning("Quá nhiều lỗi HEVC, thử kết nối lại...")
                        if self.connect():
                            hevc_error_count = 0
                            consecutive_failures = 0
                        else:
                            logger.error("Không thể kết nối lại camera")
                            self.running = False
                            break
                        
                    time.sleep(0.01)  # Giảm delay để xử lý nhanh hơn
                    
        self.stream_thread = threading.Thread(target=stream_loop, daemon=True)
        self.stream_thread.start()
        return True
    
    def _enhance_frame_quality(self, frame):
        """Cải thiện chất lượng ảnh để tăng độ chính xác face detection"""
        try:
            # 1. Tăng độ sắc nét (sharpening)
            kernel = np.array([[-1,-1,-1],
                             [-1, 9,-1],
                             [-1,-1,-1]])
            sharpened = cv2.filter2D(frame, -1, kernel)
            
            # 2. Cải thiện contrast và brightness
            enhanced = cv2.convertScaleAbs(sharpened, alpha=1.2, beta=10)
            
            # 3. Giảm noise
            denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
            
            # 4. Cải thiện histogram (CLAHE)
            lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            l = clahe.apply(l)
            enhanced_lab = cv2.merge([l, a, b])
            final_frame = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            
            return final_frame
            
        except Exception as e:
            logger.warning(f"Lỗi khi enhance frame quality: {e}")
            return frame  # Trả về frame gốc nếu có lỗi
    
    def get_frame(self):
        """Lấy frame hiện tại"""
        with self.lock:
            return self.frame.copy() if self.frame is not None else None
    
    def stop_streaming(self):
        """Dừng streaming"""
        self.running = False
        if self.cap:
            self.cap.release()
        
        # Giải phóng face detector
        if self.face_detector:
            self.face_detector.release()
            
        logger.info("Đã dừng RTSP streaming")
    
    def get_face_count(self):
        """Lấy số lượng khuôn mặt trong frame hiện tại"""
        if not self.enable_face_detection or not self.face_detector:
            return 0
        
        with self.lock:
            if self.frame is not None:
                return self.face_detector.get_face_count(self.frame)
        return 0
    
    def is_face_detected(self):
        """Kiểm tra có khuôn mặt trong frame hiện tại không"""
        return self.get_face_count() > 0
    
    def save_current_aligned_faces(self):
        """Lưu aligned faces từ frame hiện tại"""
        if not self.enable_face_detection or not self.face_detector:
            return []
        
        try:
            with self.lock:
                if self.frame is None:
                    return []
                
                # Detect và align faces từ frame hiện tại
                face_locations, aligned_faces, landmarks_list = self.face_detector.detect_and_align_faces(self.frame)
                
                if not aligned_faces:
                    return []
                
                # Lưu aligned faces
                saved_paths = self.face_detector.save_aligned_faces(aligned_faces)
                return saved_paths
                
        except Exception as e:
            logger.error(f"Lỗi khi lưu aligned faces: {e}")
            return []
    
    def get_tracking_results(self):
        """Lấy kết quả tracking hiện tại"""
        if not self.enable_face_detection or not self.face_detector:
            return {}
        return self.face_detector.get_tracking_results()
    
    def get_active_tracks(self):
        """Lấy danh sách track IDs đang hoạt động"""
        if not self.enable_face_detection or not self.face_detector:
            return []
        return self.face_detector.get_active_tracks()
    
    def get_track_info(self, track_id):
        """Lấy thông tin chi tiết của một track"""
        if not self.enable_face_detection or not self.face_detector:
            return None
        return self.face_detector.get_track_info(track_id)
    
    def force_recognize_track(self, track_id, name, confidence):
        """Buộc nhận dạng một track"""
        if not self.enable_face_detection or not self.face_detector:
            return False
        return self.face_detector.force_recognize_track(track_id, name, confidence)
    
    def get_tracking_statistics(self):
        """Lấy thống kê tracking"""
        if not self.enable_face_detection or not self.face_detector:
            return {}
        return self.face_detector.get_tracking_statistics()
    
    def reset_tracking(self):
        """Reset tracking"""
        if self.enable_face_detection and self.face_detector:
            self.face_detector.reset_tracking()