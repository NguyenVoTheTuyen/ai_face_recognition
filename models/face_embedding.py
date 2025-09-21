import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict
import pickle
import os
from datetime import datetime

logger = logging.getLogger(__name__)

class FaceEmbedding:
    """Class để trích xuất đặc trưng khuôn mặt (Face Embedding)"""
    
    def __init__(self, model_name='insightface', embedding_size=512, enable_face_recognition=True):
        """
        Khởi tạo FaceEmbedding
        
        Args:
            model_name (str): Tên mô hình ('insightface', 'facenet', 'arcface')
            embedding_size (int): Kích thước vector embedding
            enable_face_recognition (bool): Bật/tắt face recognition
        """
        self.model_name = model_name
        self.embedding_size = embedding_size
        self.enable_face_recognition = enable_face_recognition
        self.face_database = {}  # Lưu trữ face embeddings
        self.database_file = "face_database.pkl"
        
        # Khởi tạo mô hình embedding
        self.model = None
        self._init_model()
        
        logger.info(f"✅ Khởi tạo Face Embedding thành công - Model: {model_name}, Size: {embedding_size}")
    
    def _init_model(self):
        """Khởi tạo mô hình embedding"""
        try:
            if self.model_name == 'insightface':
                # KHÔNG khởi tạo InsightFace mới - sẽ sử dụng instance từ Face Detection
                # Điều này tránh conflict giữa 2 instances
                self.model = None  # Sẽ được set từ Face Detection
                logger.info("✅ Face Embedding sẽ sử dụng chung InsightFace instance với Face Detection")
                
            elif self.model_name == 'facenet':
                # Sử dụng FaceNet (cần cài đặt tensorflow)
                try:
                    import tensorflow as tf
                    from facenet import FaceNet
                    self.model = FaceNet()
                    logger.info("✅ Khởi tạo FaceNet embedding model")
                except ImportError:
                    logger.warning("FaceNet không có sẵn, sử dụng InsightFace")
                    self.model_name = 'insightface'
                    self._init_model()
                    
            elif self.model_name == 'arcface':
                # Sử dụng ArcFace
                try:
                    import arcface
                    self.model = arcface.ArcFace()
                    logger.info("✅ Khởi tạo ArcFace embedding model")
                except ImportError:
                    logger.warning("ArcFace không có sẵn, sử dụng InsightFace")
                    self.model_name = 'insightface'
                    self._init_model()
            
            # Load face database nếu có
            self._load_face_database()
            
        except Exception as e:
            logger.error(f"Lỗi khi khởi tạo embedding model: {e}")
            raise
    
    def extract_embedding(self, face_image: np.ndarray, insightface_faces=None) -> Optional[np.ndarray]:
        """
        Trích xuất embedding từ ảnh khuôn mặt - SỬ DỤNG INSIGHTFACE FACES TRỰC TIẾP
        
        Args:
            face_image: Ảnh khuôn mặt đã alignment (160x160)
            insightface_faces: Danh sách InsightFace faces đã detect (optional)
            
        Returns:
            Vector embedding hoặc None nếu lỗi
        """
        if not self.enable_face_recognition:
            return None
        
        # Debug: Kiểm tra model
        logger.info(f"🔧 Face Embedding model status: {type(self.model) if self.model else 'None'}")
        
        # GIẢI PHÁP MỚI: Sử dụng InsightFace faces trực tiếp nếu có
        if insightface_faces and len(insightface_faces) > 0:
            logger.info("✅ Sử dụng InsightFace faces trực tiếp cho embedding")
            try:
                # Lấy embedding từ face đầu tiên
                face = insightface_faces[0]
                if hasattr(face, 'embedding') and face.embedding is not None:
                    embedding = face.embedding
                    logger.info(f"✅ Embedding extracted from InsightFace face: {embedding.shape}")
                    return embedding.astype(np.float32)
                else:
                    logger.warning("⚠️ InsightFace face không có embedding attribute")
            except Exception as e:
                logger.warning(f"⚠️ Lỗi khi lấy embedding từ InsightFace face: {e}")
        
        # Nếu model chưa được set từ Face Detection, thử khởi tạo với cấu hình khác
        if self.model is None and self.model_name == 'insightface':
            logger.warning("⚠️ InsightFace model chưa được set từ Face Detection, thử khởi tạo...")
            try:
                import insightface
                self.model = insightface.app.FaceAnalysis()
                # Sử dụng cấu hình khác để tránh conflict
                self.model.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.3)
                logger.info("✅ Đã khởi tạo InsightFace model cho embedding với cấu hình riêng")
            except Exception as e:
                logger.error(f"❌ Không thể khởi tạo InsightFace model: {e}")
                return None
        
        # FORCE CHECK - Đảm bảo model có sẵn
        if self.model is None:
            logger.error("❌ CRITICAL: Model is still None after all attempts!")
            return None
        
        try:
            if self.model_name == 'insightface':
                # Thử method chính trước
                embedding = self._extract_embedding_main(face_image)
                if embedding is not None:
                    return embedding.astype(np.float32)
                
                # Nếu thất bại, thử method backup
                logger.debug("Trying backup embedding extraction method...")
                embedding = self._extract_embedding_backup(face_image)
                if embedding is not None:
                    return embedding.astype(np.float32)
                
                logger.warning("❌ Không thể trích xuất embedding từ ảnh")
                return None
                    
            elif self.model_name == 'facenet':
                # Sử dụng FaceNet
                embedding = self.model.get_embedding(face_image)
                return embedding.astype(np.float32)
                
            elif self.model_name == 'arcface':
                # Sử dụng ArcFace
                embedding = self.model.get_embedding(face_image)
                return embedding.astype(np.float32)
                
        except Exception as e:
            logger.error(f"Lỗi khi trích xuất embedding: {e}")
            return None
    
    def _extract_embedding_main(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Method chính để extract embedding - sử dụng preprocessing và multiple attempts
        """
        try:
            # Preprocessing ảnh trước khi trích xuất embedding
            processed_image = self._preprocess_for_embedding(face_image)
            if processed_image is None:
                return None
            
            # LOGIC MỚI: Chỉ thử 1 lần với ảnh đã preprocess, không dùng multiple attempts
            logger.info(f"🔧 Extracting embedding from preprocessed image: {processed_image.shape}")
            embedding = self._extract_single_embedding(processed_image)
            
            if embedding is not None:
                logger.info(f"✅ Embedding extracted successfully: {embedding.shape}")
                return embedding
            else:
                logger.warning("❌ Không thể trích xuất embedding từ ảnh đã preprocess")
                return None
                
        except Exception as e:
            logger.error(f"Lỗi trong _extract_embedding_main: {e}")
            return None
    
    def _extract_embedding_backup(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Method backup để extract embedding - sử dụng approach khác
        """
        try:
            # Đảm bảo ảnh có đúng format
            if face_image.dtype != np.uint8:
                face_image = np.uint8(face_image)
            
            # Đảm bảo ảnh có 3 channels
            if len(face_image.shape) == 2:
                face_image = cv2.cvtColor(face_image, cv2.COLOR_GRAY2BGR)
            elif len(face_image.shape) == 3 and face_image.shape[2] == 4:
                face_image = cv2.cvtColor(face_image, cv2.COLOR_BGRA2BGR)
            
            # Normalize
            face_image = np.clip(face_image, 0, 255).astype(np.uint8)
            
            # Thử với ảnh có kích thước khác nhau (ưu tiên kích thước cao)
            sizes = [(512, 512), (256, 256), (224, 224)]
            
            for size in sizes:
                try:
                    resized_image = cv2.resize(face_image, size)
                    faces = self.model.get(resized_image)
                    
                    if faces and len(faces) > 0:
                        embedding = faces[0].embedding
                        logger.debug(f"✅ Backup embedding extracted from {size}: {embedding.shape}")
                        return embedding
                except Exception as e:
                    logger.debug(f"Backup attempt with {size} failed: {e}")
                    continue
            
            return None
            
        except Exception as e:
            logger.error(f"Lỗi trong _extract_embedding_backup: {e}")
            return None
    
    def extract_multiple_embeddings(self, face_images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Trích xuất embedding từ nhiều ảnh khuôn mặt
        
        Args:
            face_images: Danh sách ảnh khuôn mặt
            
        Returns:
            Danh sách vector embedding
        """
        embeddings = []
        
        for i, face_image in enumerate(face_images):
            embedding = self.extract_embedding(face_image)
            if embedding is not None:
                embeddings.append(embedding)
                logger.debug(f"✅ Trích xuất embedding {i+1}/{len(face_images)}")
            else:
                logger.warning(f"❌ Không thể trích xuất embedding từ ảnh {i+1}")
        
        return embeddings
    
    def extract_embedding_from_insightface_faces(self, insightface_faces) -> List[np.ndarray]:
        """
        Trích xuất embedding trực tiếp từ InsightFace faces đã detect
        
        Args:
            insightface_faces: Danh sách InsightFace face objects
            
        Returns:
            Danh sách vector embedding
        """
        embeddings = []
        
        for i, face in enumerate(insightface_faces):
            try:
                if hasattr(face, 'embedding') and face.embedding is not None:
                    embedding = face.embedding
                    embeddings.append(embedding)
                    logger.debug(f"✅ Trích xuất embedding {i+1} từ InsightFace face: {embedding.shape}")
                else:
                    logger.warning(f"Face {i+1} không có embedding attribute")
                    embeddings.append(None)
            except Exception as e:
                logger.error(f"Lỗi khi trích xuất embedding từ face {i+1}: {e}")
                embeddings.append(None)
        
        return embeddings
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Tính độ tương đồng giữa 2 embedding - FIXED: Đơn giản và chính xác
        
        Args:
            embedding1: Vector embedding 1
            embedding2: Vector embedding 2
            
        Returns:
            Điểm tương đồng (0-1, càng cao càng giống)
        """
        try:
            # Đảm bảo embeddings là 1D arrays
            emb1 = np.array(embedding1).flatten()
            emb2 = np.array(embedding2).flatten()
            
            # Kiểm tra kích thước
            if len(emb1) != len(emb2):
                logger.error(f"Embeddings có kích thước khác nhau: {len(emb1)} vs {len(emb2)}")
                return 0.0
            
            # FIXED: Chỉ sử dụng cosine similarity đơn giản và chính xác
            # Chuẩn hóa vectors
            norm1 = np.linalg.norm(emb1)
            norm2 = np.linalg.norm(emb2)
            
            if norm1 == 0 or norm2 == 0:
                logger.warning("Một trong hai embedding có norm = 0")
                return 0.0
            
            emb1_norm = emb1 / norm1
            emb2_norm = emb2 / norm2
            
            # FIXED: Chỉ sử dụng cosine similarity - đơn giản và chính xác nhất
            cosine_sim = np.sum(emb1_norm * emb2_norm)
            cosine_sim = max(-1.0, min(1.0, cosine_sim))
            
            # FIXED: Chuyển đổi cosine similarity về khoảng [0, 1] đơn giản
            # Cosine similarity từ [-1, 1] -> [0, 1]
            final_similarity = (cosine_sim + 1) / 2
            
            # Đảm bảo kết quả trong khoảng [0, 1]
            final_similarity = max(0.0, min(1.0, final_similarity))
            
            logger.debug(f"✅ Cosine similarity: {cosine_sim:.3f} -> Final: {final_similarity:.3f}")
            
            return float(final_similarity)
            
        except Exception as e:
            logger.error(f"❌ Lỗi khi tính similarity: {e}")
            return 0.0
    
    def find_most_similar(self, query_embedding: np.ndarray, threshold: float = 0.70) -> Optional[Tuple[str, float]]:
        """
        Tìm khuôn mặt tương đồng nhất trong database với adaptive threshold
        
        Args:
            query_embedding: Vector embedding cần tìm
            threshold: Ngưỡng tương đồng tối thiểu
            
        Returns:
            (tên, điểm_similarity) hoặc None nếu không tìm thấy
        """
        if not self.face_database:
            return None
        
        best_match = None
        best_similarity = 0.0
        similarities = []
        
        # Tính similarity với tất cả faces trong database
        for name, stored_embedding in self.face_database.items():
            similarity = self.calculate_similarity(query_embedding, stored_embedding)
            similarities.append(similarity)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name
        
        # Sử dụng threshold cố định đơn giản
        if best_similarity >= threshold:
            return (best_match, best_similarity)
        else:
            logger.debug(f"Best similarity {best_similarity:.3f} < threshold {threshold:.3f}")
            return None
    
    def add_face_to_database(self, name: str, face_image: np.ndarray, insightface_faces=None) -> bool:
        """
        Thêm khuôn mặt vào database - SỬ DỤNG INSIGHTFACE FACES TRỰC TIẾP
        
        Args:
            name: Tên người
            face_image: Ảnh khuôn mặt đã alignment
            insightface_faces: Danh sách InsightFace faces đã detect (optional)
            
        Returns:
            True nếu thành công, False nếu lỗi
        """
        try:
            # GIẢI PHÁP MỚI: Sử dụng InsightFace faces trực tiếp
            embedding = self.extract_embedding(face_image, insightface_faces=insightface_faces)
            if embedding is None:
                logger.error(f"Không thể trích xuất embedding cho {name}")
                return False
            
            # Thêm vào database
            self.face_database[name] = embedding
            
            # Lưu database
            self._save_face_database()
            
            logger.info(f"✅ Đã thêm {name} vào face database")
            return True
            
        except Exception as e:
            logger.error(f"Lỗi khi thêm {name} vào database: {e}")
            return False
    
    def recognize_faces(self, face_images: List[np.ndarray], threshold: float = 0.70) -> List[Tuple[str, float]]:
        """
        Nhận dạng khuôn mặt từ danh sách ảnh
        
        Args:
            face_images: Danh sách ảnh khuôn mặt
            threshold: Ngưỡng tương đồng tối thiểu
            
        Returns:
            Danh sách (tên, điểm_similarity) cho mỗi khuôn mặt
        """
        results = []
        
        for face_image in face_images:
            embedding = self.extract_embedding(face_image)
            if embedding is None:
                results.append(("Unknown", 0.0))
                continue
            
            match = self.find_most_similar(embedding, threshold)
            if match:
                results.append(match)
            else:
                results.append(("Unknown", 0.0))
        
        return results
    
    def recognize_faces_with_embeddings(self, embeddings: List[np.ndarray], threshold: float = 0.70) -> List[Tuple[str, float]]:
        """
        Nhận dạng khuôn mặt từ danh sách embeddings đã có
        
        Args:
            embeddings: Danh sách embeddings
            threshold: Ngưỡng tương đồng tối thiểu
            
        Returns:
            Danh sách (tên, điểm_similarity) cho mỗi khuôn mặt
        """
        results = []
        
        for embedding in embeddings:
            if embedding is None:
                results.append(("Unknown", 0.0))
                continue
            
            match = self.find_most_similar(embedding, threshold)
            if match:
                results.append(match)
            else:
                results.append(("Unknown", 0.0))
        
        return results
    
    def _save_face_database(self):
        """Lưu face database vào file"""
        try:
            with open(self.database_file, 'wb') as f:
                pickle.dump(self.face_database, f)
            logger.debug(f"💾 Đã lưu face database vào {self.database_file}")
        except Exception as e:
            logger.error(f"Lỗi khi lưu face database: {e}")
    
    def _load_face_database(self):
        """Load face database từ file"""
        try:
            if os.path.exists(self.database_file):
                with open(self.database_file, 'rb') as f:
                    self.face_database = pickle.load(f)
                logger.info(f"📂 Đã load {len(self.face_database)} khuôn mặt từ database")
            else:
                logger.info("📂 Chưa có face database, tạo mới")
        except Exception as e:
            logger.error(f"Lỗi khi load face database: {e}")
            self.face_database = {}
    
    def get_database_info(self) -> Dict:
        """Lấy thông tin face database"""
        return {
            "total_faces": len(self.face_database),
            "face_names": list(self.face_database.keys()),
            "model_name": self.model_name,
            "embedding_size": self.embedding_size,
            "database_file": self.database_file
        }
    
    def clear_database(self):
        """Xóa toàn bộ face database"""
        self.face_database = {}
        if os.path.exists(self.database_file):
            os.remove(self.database_file)
        logger.info("🗑️ Đã xóa toàn bộ face database")
    
    def export_database(self, export_file: str = None) -> str:
        """Xuất face database ra file JSON"""
        import json
        
        if export_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            export_file = f"face_database_export_{timestamp}.json"
        
        try:
            # Chuyển đổi numpy arrays thành lists
            export_data = {}
            for name, embedding in self.face_database.items():
                export_data[name] = embedding.tolist()
            
            with open(export_file, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            logger.info(f"📤 Đã xuất face database ra {export_file}")
            return export_file
            
        except Exception as e:
            logger.error(f"Lỗi khi xuất database: {e}")
            return ""
    
    def _preprocess_for_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Preprocessing ảnh trước khi trích xuất embedding - Cải tiến cho ảnh aligned
        
        Args:
            face_image: Ảnh khuôn mặt gốc
            
        Returns:
            Ảnh đã preprocess hoặc None nếu lỗi
        """
        try:
            # Đảm bảo ảnh có kích thước tối thiểu
            if face_image.shape[0] < 32 or face_image.shape[1] < 32:
                logger.warning(f"Ảnh quá nhỏ để trích xuất embedding: {face_image.shape}")
                return None
            
            # Đảm bảo ảnh có 3 channels (BGR)
            if len(face_image.shape) == 2:
                face_image = cv2.cvtColor(face_image, cv2.COLOR_GRAY2BGR)
            elif len(face_image.shape) == 3 and face_image.shape[2] == 4:
                face_image = cv2.cvtColor(face_image, cv2.COLOR_BGRA2BGR)
            
            # Normalize pixel values về [0, 255]
            if face_image.dtype != np.uint8:
                face_image = np.uint8(face_image)
            
            # Đảm bảo ảnh có đúng format cho InsightFace
            face_image = np.clip(face_image, 0, 255).astype(np.uint8)
            
            # Tạo ảnh nền lớn hơn để tăng khả năng detection
            h, w = face_image.shape[:2]
            
            # Tạo ảnh nền 640x640 để tăng khả năng detection
            background_size = 640
            background = np.zeros((background_size, background_size, 3), dtype=np.uint8)
            
            # Resize face để lớn hơn trước khi đặt vào background
            face_resize_factor = 0.8  # Face sẽ chiếm 80% background
            new_h = int(background_size * face_resize_factor)
            new_w = int(background_size * face_resize_factor)
            
            # Resize face với aspect ratio
            face_resized = cv2.resize(face_image, (new_w, new_h))
            
            # Đặt face vào giữa background
            start_y = (background_size - new_h) // 2
            start_x = (background_size - new_w) // 2
            background[start_y:start_y+new_h, start_x:start_x+new_w] = face_resized
            
            # Thêm một chút noise để tăng khả năng detection
            noise = np.random.normal(0, 3, background.shape).astype(np.uint8)
            background = np.clip(background.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            # Thêm border để tăng context
            cv2.rectangle(background, (0, 0), (background_size-1, background_size-1), (128, 128, 128), 2)
            
            processed_image = background
            
            logger.info(f"Preprocessed image shape: {processed_image.shape}, dtype: {processed_image.dtype}")
            logger.info(f"Face resize factor: {face_resize_factor}, new size: {new_w}x{new_h}")
            logger.info(f"Face position in background: ({start_x}, {start_y}) to ({start_x+new_w}, {start_y+new_h})")
            
            return processed_image
            
        except Exception as e:
            logger.error(f"Lỗi khi preprocess ảnh cho embedding: {e}")
            return None
    
    def _extract_single_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Trích xuất embedding từ một ảnh duy nhất - Cải tiến cho ảnh aligned
        
        Args:
            face_image: Ảnh khuôn mặt đã preprocess
            
        Returns:
            Vector embedding hoặc None nếu lỗi
        """
        try:
            # Debug thông tin ảnh
            logger.info(f"Extracting embedding from image: shape={face_image.shape}, dtype={face_image.dtype}")
            logger.info(f"Image range: [{np.min(face_image)}, {np.max(face_image)}]")
            
            # Đảm bảo ảnh có đúng format cho InsightFace
            if face_image.dtype != np.uint8:
                face_image = np.uint8(face_image)
            
            # Đảm bảo ảnh có 3 channels
            if len(face_image.shape) == 2:
                face_image = cv2.cvtColor(face_image, cv2.COLOR_GRAY2BGR)
            elif len(face_image.shape) == 3 and face_image.shape[2] == 4:
                face_image = cv2.cvtColor(face_image, cv2.COLOR_BGRA2BGR)
            
            # Normalize về [0, 255]
            face_image = np.clip(face_image, 0, 255).astype(np.uint8)
            
            # LOGIC MỚI: Sử dụng InsightFace để extract embedding trực tiếp
            # Không cần detect faces nữa vì đây là ảnh face đã được crop
            try:
                # Kiểm tra model có sẵn không
                if self.model is None:
                    logger.error("❌ InsightFace model chưa được khởi tạo")
                    return None
                # Thử nhiều cách khác nhau để extract embedding
                attempts = [
                    ("Original image", face_image),
                    ("Resized to 640x640", cv2.resize(face_image, (640, 640))),
                    ("Resized to 512x512", cv2.resize(face_image, (512, 512))),
                    ("Resized to 256x256", cv2.resize(face_image, (256, 256))),
                    ("Resized to 224x224", cv2.resize(face_image, (224, 224))),
                    ("Resized to 112x112", cv2.resize(face_image, (112, 112)))
                ]
                
                for attempt_name, test_image in attempts:
                    logger.info(f"Trying {attempt_name}: {test_image.shape}")
                    faces = self.model.get(test_image)
                    
                    if faces and len(faces) > 0:
                        embedding = faces[0].embedding
                        logger.info(f"✅ Embedding extracted successfully from {attempt_name}: {embedding.shape}")
                        return embedding
                
                # Nếu tất cả đều thất bại, thử với ảnh có padding
                logger.info("Trying with padded image...")
                h, w = face_image.shape[:2]
                if h < 512 or w < 512:
                    # Tạo ảnh padding 512x512 để giữ chất lượng cao
                    padded_image = np.zeros((512, 512, 3), dtype=np.uint8)
                    start_y = (512 - h) // 2
                    start_x = (512 - w) // 2
                    padded_image[start_y:start_y+h, start_x:start_x+w] = face_image
                    
                    faces = self.model.get(padded_image)
                    if faces and len(faces) > 0:
                        embedding = faces[0].embedding
                        logger.info(f"✅ Embedding extracted from padded image: {embedding.shape}")
                        return embedding
                
                # Thử với ảnh gốc không preprocess
                logger.info("Trying with original image without preprocessing...")
                try:
                    # Lấy ảnh gốc từ aligned_faces
                    original_faces = self.model.get(face_image)
                    if original_faces and len(original_faces) > 0:
                        embedding = original_faces[0].embedding
                        logger.info(f"✅ Embedding extracted from original image: {embedding.shape}")
                        return embedding
                except Exception as e:
                    logger.info(f"Original image attempt failed: {e}")
                
                # Thử method cuối cùng: sử dụng model trực tiếp mà không cần detect
                logger.debug("Trying direct model inference...")
                try:
                    # Sử dụng model trực tiếp để extract embedding
                    if hasattr(self.model, 'get_embedding'):
                        embedding = self.model.get_embedding(face_image)
                        if embedding is not None:
                            logger.debug(f"✅ Embedding extracted via direct method: {embedding.shape}")
                            return embedding
                    
                    # Fallback: sử dụng model.get() với ảnh đã resize và padded
                    final_image = cv2.resize(face_image, (112, 112))
                    faces = self.model.get(final_image)
                    if faces and len(faces) > 0:
                        embedding = faces[0].embedding
                        logger.debug(f"✅ Embedding extracted from final attempt: {embedding.shape}")
                        return embedding
                        
                except Exception as e:
                    logger.debug(f"Direct method failed: {e}")
                
                logger.warning("No faces detected by InsightFace for embedding extraction after all attempts")
                return None
                
            except Exception as e:
                logger.error(f"Lỗi khi gọi model.get(): {e}")
                return None
                
        except Exception as e:
            logger.error(f"Lỗi khi trích xuất single embedding: {e}")
            return None
    
    def _adjust_brightness(self, image: np.ndarray, factor: float) -> np.ndarray:
        """
        Điều chỉnh độ sáng của ảnh
        
        Args:
            image: Ảnh gốc
            factor: Hệ số điều chỉnh (>1: sáng hơn, <1: tối hơn)
            
        Returns:
            Ảnh đã điều chỉnh độ sáng
        """
        try:
            # Chuyển sang float để tránh overflow
            adjusted = image.astype(np.float32)
            adjusted = adjusted * factor
            adjusted = np.clip(adjusted, 0, 255)
            return adjusted.astype(np.uint8)
        except Exception as e:
            logger.debug(f"Lỗi khi điều chỉnh độ sáng: {e}")
            return image
    
    def _adjust_contrast(self, image: np.ndarray, factor: float) -> np.ndarray:
        """
        Điều chỉnh độ tương phản của ảnh
        
        Args:
            image: Ảnh gốc
            factor: Hệ số điều chỉnh (>1: tương phản cao hơn, <1: tương phản thấp hơn)
            
        Returns:
            Ảnh đã điều chỉnh độ tương phản
        """
        try:
            # Chuyển sang float
            adjusted = image.astype(np.float32)
            
            # Điều chỉnh contrast: pixel = (pixel - 128) * factor + 128
            adjusted = (adjusted - 128) * factor + 128
            adjusted = np.clip(adjusted, 0, 255)
            
            return adjusted.astype(np.uint8)
        except Exception as e:
            logger.debug(f"Lỗi khi điều chỉnh độ tương phản: {e}")
            return image
    
    def _ensemble_embeddings(self, embeddings: List[np.ndarray]) -> np.ndarray:
        """
        Kết hợp nhiều embeddings để tạo embedding cuối cùng
        
        Args:
            embeddings: Danh sách các embeddings
            
        Returns:
            Embedding cuối cùng đã được ensemble
        """
        try:
            if not embeddings:
                return None
            
            if len(embeddings) == 1:
                return embeddings[0]
            
            # Chuyển đổi thành numpy array
            embeddings_array = np.array(embeddings)
            
            # Method 1: Weighted average (trọng số giảm dần cho các attempts sau)
            weights = np.linspace(1.0, 0.7, len(embeddings))  # Trọng số giảm dần
            weights = weights / np.sum(weights)  # Normalize
            
            weighted_avg = np.average(embeddings_array, axis=0, weights=weights)
            
            # Method 2: Median (robust hơn với outliers)
            median_embedding = np.median(embeddings_array, axis=0)
            
            # Method 3: PCA để giảm noise
            try:
                from sklearn.decomposition import PCA
                pca = PCA(n_components=min(len(embeddings), embeddings_array.shape[1]))
                pca_result = pca.fit_transform(embeddings_array)
                pca_avg = np.mean(pca_result, axis=0)
                
                # Transform back to original space
                pca_embedding = pca.inverse_transform(pca_avg)
            except ImportError:
                # Fallback nếu không có sklearn
                pca_embedding = weighted_avg
            
            # Kết hợp các methods với trọng số
            final_embedding = (
                0.5 * weighted_avg +      # 50% weighted average
                0.3 * median_embedding +  # 30% median
                0.2 * pca_embedding       # 20% PCA
            )
            
            # Normalize embedding
            norm = np.linalg.norm(final_embedding)
            if norm > 0:
                final_embedding = final_embedding / norm
            
            logger.debug(f"Ensemble {len(embeddings)} embeddings thành công")
            return final_embedding
            
        except Exception as e:
            logger.error(f"Lỗi khi ensemble embeddings: {e}")
            # Fallback: trả về embedding đầu tiên
            return embeddings[0] if embeddings else None
