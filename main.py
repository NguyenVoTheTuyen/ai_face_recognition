import cv2
import threading
import time
import os
import uuid
from flask import Flask, render_template, Response, request, jsonify
from flask_restx import Api, Resource, fields, Namespace
from flask_cors import CORS
import logging
import subprocess
import socket
from werkzeug.utils import secure_filename
from PIL import Image
import io
import numpy as np

from models.read_rtsp import RTSPCamera
from configs.index import RTSP_URL

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Cấu hình Swagger UI
api = Api(
    app,
    version='1.0',
    title='Face Recognition API',
    description='API cho hệ thống nhận dạng khuôn mặt với Face Detection, Alignment và Embedding',
    doc='/swagger/',
    prefix='/api/v1'
)

# Tạo namespace cho Face Recognition
face_ns = Namespace('faces', description='Face Recognition operations')
api.add_namespace(face_ns)

# Cấu hình upload
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Tạo thư mục upload nếu chưa có
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Tạo thư mục lưu ảnh detection
DETECTION_FOLDER = 'detected_faces'
os.makedirs(DETECTION_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def draw_face_detection_boxes(image, face_locations, recognized_faces=None):
    """
    Vẽ bounding box và thông tin nhận dạng lên ảnh
    
    Args:
        image: Ảnh gốc
        face_locations: Danh sách vị trí khuôn mặt (top, right, bottom, left)
        recognized_faces: Danh sách (tên, confidence) đã nhận dạng (optional)
    
    Returns:
        Ảnh đã vẽ bounding box
    """
    try:
        result_image = image.copy()
        
        for i, face_location in enumerate(face_locations):
            top, right, bottom, left = face_location
            
            # Màu sắc dựa trên kết quả nhận dạng
            if recognized_faces and i < len(recognized_faces):
                name, confidence = recognized_faces[i]
                if name != "Unknown" and confidence > 0.7:
                    color = (0, 255, 0)  # Xanh lá - Nhận dạng thành công
                    thickness = 3
                elif name != "Unknown" and confidence > 0.5:
                    color = (0, 255, 255)  # Vàng - Nhận dạng không chắc chắn
                    thickness = 2
                else:
                    color = (0, 0, 255)  # Đỏ - Không nhận dạng được
                    thickness = 2
            else:
                color = (0, 255, 0)  # Xanh lá - Chỉ detection
                thickness = 2
            
            # Vẽ bounding box
            cv2.rectangle(result_image, (left, top), (right, bottom), color, thickness)
            
            # Vẽ thông tin nhận dạng
            if recognized_faces and i < len(recognized_faces):
                name, confidence = recognized_faces[i]
                if name != "Unknown":
                    label = f"{name} ({confidence:.2f})"
                else:
                    label = f"Unknown ({confidence:.2f})"
            else:
                label = f"Face {i+1}"
            
            # Vẽ background cho text
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            text_thickness = 2
            (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, text_thickness)
            
            # Vẽ background rectangle
            cv2.rectangle(result_image, 
                         (left, top - text_height - 10), 
                         (left + text_width, top), 
                         color, -1)
            
            # Vẽ text
            cv2.putText(result_image, label, (left, top - 5), 
                       font, font_scale, (255, 255, 255), text_thickness)
        
        # Vẽ tổng số khuôn mặt
        total_text = f"Total Faces: {len(face_locations)}"
        cv2.putText(result_image, total_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        return result_image
        
    except Exception as e:
        logger.error(f"Lỗi khi vẽ bounding box: {e}")
        return image

def save_detection_image(image, face_locations, recognized_faces, name, timestamp):
    """
    Lưu ảnh đã detection khuôn mặt
    
    Args:
        image: Ảnh gốc
        face_locations: Danh sách vị trí khuôn mặt
        recognized_faces: Danh sách kết quả nhận dạng
        name: Tên người
        timestamp: Timestamp
    
    Returns:
        Đường dẫn file đã lưu
    """
    try:
        # Vẽ bounding box lên ảnh
        detection_image = draw_face_detection_boxes(image, face_locations, recognized_faces)
        
        # Tạo tên file
        filename = f"detected_{name}_{timestamp}.jpg"
        filepath = os.path.join(DETECTION_FOLDER, filename)
        
        # Lưu ảnh
        cv2.imwrite(filepath, detection_image)
        
        logger.info(f"✅ Đã lưu ảnh detection: {filepath}")
        return filepath
        
    except Exception as e:
        logger.error(f"Lỗi khi lưu ảnh detection: {e}")
        return None

# Swagger Models
face_info_model = api.model('FaceInfo', {
    'name': fields.String(required=True, description='Tên người'),
    'confidence': fields.Float(description='Độ tin cậy (0-1)'),
    'face_id': fields.String(description='ID khuôn mặt')
})

upload_model = api.model('UploadFace', {
    'name': fields.String(required=True, description='Tên người'),
    'description': fields.String(description='Mô tả thêm'),
    'email': fields.String(description='Email'),
    'phone': fields.String(description='Số điện thoại'),
    'department': fields.String(description='Phòng ban'),
    'position': fields.String(description='Chức vụ')
})

database_info_model = api.model('DatabaseInfo', {
    'total_faces': fields.Integer(description='Tổng số khuôn mặt'),
    'face_names': fields.List(fields.String, description='Danh sách tên'),
    'model_name': fields.String(description='Tên mô hình'),
    'embedding_size': fields.Integer(description='Kích thước embedding'),
    'database_file': fields.String(description='File database')
})

recognition_result_model = api.model('RecognitionResult', {
    'status': fields.String(description='Trạng thái'),
    'message': fields.String(description='Thông báo'),
    'recognized_faces': fields.List(fields.Nested(face_info_model), description='Danh sách khuôn mặt được nhận dạng'),
    'face_count': fields.Integer(description='Số lượng khuôn mặt')
})


# camera với insightface detection + face alignment + face embedding
# Cấu hình tối ưu cho 300 nhân viên: face_confidence=0.75, recognition_threshold=0.70 (dễ nhận ra hơn)
camera = RTSPCamera(
    rtsp_url=RTSP_URL,
    enable_face_detection=True,
    detection_method='insightface',  # Chỉ sử dụng insightface
    face_confidence=0.3,  # FIXED: Giảm threshold để detect được ảnh từ thispersondoesnotexist.com
    enable_alignment=True,  # Bật Face Alignment
    face_size=(512, 512),   # Tăng kích thước lên 512x512 để tăng chất lượng aligned faces
    enable_embedding=True,  # Bật Face Embedding
    embedding_model='insightface',  # Mô hình embedding
    enable_tracking=True    # Bật Face Tracking
)

def generate_frames():
    """Generator tối ưu để tạo frames cho video stream"""
    last_frame_time = 0
    frame_interval = 0.033  # ~30 FPS
    
    while True:
        current_time = time.time()
        
        # Chỉ gửi frame mới nếu đã đủ thời gian
        if current_time - last_frame_time >= frame_interval:
            frame = camera.get_frame()
            if frame is not None:
                # Giữ chất lượng JPEG tự nhiên
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    last_frame_time = current_time
            else:
                # Nếu không có frame, gửi frame đen
                black_frame = cv2.imencode('.jpg', np.zeros((480, 640, 3), dtype=np.uint8))[1].tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + black_frame + b'\r\n')
                last_frame_time = current_time
        
        time.sleep(0.01)  # Giảm CPU usage

@app.route('/')
def index():
    """Trang chủ hiển thị video stream"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Endpoint để stream video"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera')
def start_camera():
    """API để bắt đầu camera"""
    if camera.start_streaming():
        return {"status": "success", "message": "Camera đã được khởi động"}
    else:
        return {"status": "error", "message": "Không thể khởi động camera"}

@app.route('/stop_camera')
def stop_camera():
    """API để dừng camera"""
    camera.stop_streaming()
    return {"status": "success", "message": "Camera đã được dừng"}

@app.route('/status')
def status():
    """API để kiểm tra trạng thái camera"""
    face_count = camera.get_face_count() if camera.enable_face_detection else 0
    return {
        "status": "running" if camera.running else "stopped",
        "rtsp_url": camera.rtsp_url,
        "connected": camera.cap.isOpened() if camera.cap else False,
        "face_detection_enabled": camera.enable_face_detection,
        "face_alignment_enabled": camera.enable_alignment,
        "face_size": camera.face_size,
        "face_count": face_count,
        "detection_method": "insightface"  # Cố định là InsightFace
    }

@app.route('/toggle_face_detection')
def toggle_face_detection():
    """API để bật/tắt face detection"""
    camera.enable_face_detection = not camera.enable_face_detection
    return {
        "status": "success", 
        "message": f"Face detection {'bật' if camera.enable_face_detection else 'tắt'}",
        "face_detection_enabled": camera.enable_face_detection
    }

@app.route('/face_count')
def face_count():
    """API để lấy số lượng khuôn mặt hiện tại"""
    count = camera.get_face_count()
    return {
        "face_count": count,
        "has_faces": count > 0
    }

@app.route('/greetings')
def get_greetings():
    """API để lấy danh sách lời chào đã gửi"""
    try:
        # Lấy danh sách greeting attributes từ camera
        greetings = []
        for attr_name in dir(camera):
            if attr_name.startswith('greeting_'):
                greeting_time = getattr(camera, attr_name, 0)
                if greeting_time > 0:
                    name = attr_name.replace('greeting_', '').split('_')[0]
                    greetings.append({
                        "name": name,
                        "last_greeting_time": greeting_time,
                        "time_ago": time.time() - greeting_time,
                        "formatted_time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(greeting_time))
                    })
        
        return {
            "status": "success",
            "greetings": greetings,
            "total_greetings": len(greetings)
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi khi lấy danh sách chào: {str(e)}"}

@app.route('/detection_images')
def list_detection_images():
    """API để lấy danh sách ảnh detection đã lưu"""
    try:
        import os
        import glob
        
        # Lấy danh sách file ảnh detection
        detection_files = glob.glob(os.path.join(DETECTION_FOLDER, "detected_*.jpg"))
        detection_files.sort(key=os.path.getmtime, reverse=True)  # Sắp xếp theo thời gian mới nhất
        
        images_info = []
        for filepath in detection_files:
            filename = os.path.basename(filepath)
            stat = os.stat(filepath)
            
            # Parse thông tin từ tên file: detected_name_timestamp.jpg
            parts = filename.replace('.jpg', '').split('_')
            if len(parts) >= 3:
                name = '_'.join(parts[1:-1])  # Tên có thể có dấu gạch dưới
                timestamp = parts[-1]
            else:
                name = "Unknown"
                timestamp = "0"
            
            images_info.append({
                "filename": filename,
                "filepath": filepath,
                "name": name,
                "timestamp": int(timestamp),
                "size": stat.st_size,
                "created_time": stat.st_ctime
            })
        
        return {
            "status": "success",
            "detection_images": images_info,
            "total_images": len(images_info)
        }
        
    except Exception as e:
        return {"status": "error", "message": f"Lỗi khi lấy danh sách ảnh detection: {str(e)}"}

@app.route('/detection_images/<filename>')
def get_detection_image(filename):
    """API để lấy ảnh detection theo tên file"""
    try:
        from flask import send_file
        
        filepath = os.path.join(DETECTION_FOLDER, filename)
        if os.path.exists(filepath):
            return send_file(filepath, mimetype='image/jpeg')
        else:
            return {"status": "error", "message": "Ảnh không tồn tại"}, 404
            
    except Exception as e:
        return {"status": "error", "message": f"Lỗi khi lấy ảnh: {str(e)}"}, 500

@app.route('/test_detection')
def test_detection():
    """API để test tính năng detection với ảnh hiện tại từ camera"""
    try:
        # Lấy frame hiện tại từ camera
        current_frame = camera.get_frame()
        if current_frame is None:
            return {"status": "error", "message": "Không có frame từ camera"}
        
        # Detect khuôn mặt
        face_locations = camera.face_detector.detect_faces_in_frame(current_frame)
        aligned_faces = camera.face_detector.align_faces(current_frame, face_locations)
        embeddings = camera.face_detector.insightface_faces
        
        if not face_locations:
            return {"status": "success", "message": "Không có khuôn mặt trong frame hiện tại", "detected_faces": 0}
        
        # Thực hiện nhận dạng
        recognized_faces = []
        if embeddings and any(emb is not None for emb in embeddings):
            recognized_faces = camera.face_detector.recognize_faces(aligned_faces, threshold=0.70)
        
        # Lưu ảnh detection
        timestamp = int(time.time())
        detection_filepath = save_detection_image(current_frame, face_locations, recognized_faces, "camera_test", timestamp)
        
        return {
            "status": "success",
            "message": f"Đã detect {len(face_locations)} khuôn mặt từ camera",
            "detected_faces": len(face_locations),
            "detection_image": None,  # Không cần bounding box cho upload
            "recognized_faces": [{"name": name, "confidence": float(conf)} for name, conf in recognized_faces] if recognized_faces else []
        }
        
    except Exception as e:
        return {"status": "error", "message": f"Lỗi khi test detection: {str(e)}"}

@app.route('/toggle_face_alignment')
def toggle_face_alignment():
    """API để bật/tắt face alignment"""
    camera.enable_alignment = not camera.enable_alignment
    return {
        "status": "success", 
        "message": f"Face alignment {'bật' if camera.enable_alignment else 'tắt'}",
        "face_alignment_enabled": camera.enable_alignment
    }

@app.route('/save_aligned_faces')
def save_aligned_faces():
    """API để lưu aligned faces hiện tại"""
    if not camera.enable_face_detection or not camera.face_detector:
        return {"status": "error", "message": "Face detection chưa được bật"}
    
    try:
        # Sử dụng method mới để lưu aligned faces
        saved_paths = camera.save_current_aligned_faces()
        
        if not saved_paths:
            return {"status": "error", "message": "Không có khuôn mặt để lưu hoặc không có frame"}
        
        return {
            "status": "success",
            "message": f"Đã lưu {len(saved_paths)} ảnh khuôn mặt đã alignment",
            "saved_files": saved_paths,
            "face_count": len(saved_paths)
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi khi lưu aligned faces: {str(e)}"}

@app.route('/add_face_to_database', methods=['POST'])
def add_face_to_database():
    """API để thêm khuôn mặt vào database"""
    if not camera.enable_face_detection or not camera.face_detector:
        return {"status": "error", "message": "Face detection chưa được bật"}
    
    if not camera.enable_embedding:
        return {"status": "error", "message": "Face embedding chưa được bật"}
    
    try:
        data = request.get_json()
        name = data.get('name', 'Unknown')
        
        # Lấy frame hiện tại và detect faces
        current_frame = camera.get_frame()
        if current_frame is None:
            return {"status": "error", "message": "Không có frame để xử lý"}
        
        # Detect, align và extract embeddings
        face_locations = camera.face_detector.detect_faces_in_frame(current_frame)
        aligned_faces = camera.face_detector.align_faces(current_frame, face_locations)
        embeddings = camera.face_detector.insightface_faces
        
        if not aligned_faces:
            return {"status": "error", "message": "Không có khuôn mặt để thêm vào database"}
        
        # Thêm vào database
        success_count = camera.face_detector.add_face_to_database(name, aligned_faces)
        
        return {
            "status": "success",
            "message": f"Đã thêm {success_count} khuôn mặt của {name} vào database",
            "face_count": success_count,
            "total_faces": len(aligned_faces)
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi khi thêm khuôn mặt vào database: {str(e)}"}

@app.route('/recognize_faces')
def recognize_faces():
    """API để nhận dạng khuôn mặt hiện tại"""
    if not camera.enable_face_detection or not camera.face_detector:
        return {"status": "error", "message": "Face detection chưa được bật"}
    
    if not camera.enable_embedding:
        return {"status": "error", "message": "Face embedding chưa được bật"}
    
    try:
        # Lấy frame hiện tại và detect faces
        current_frame = camera.get_frame()
        if current_frame is None:
            return {"status": "error", "message": "Không có frame để xử lý"}
        
        # Detect, align và extract embeddings
        face_locations = camera.face_detector.detect_faces_in_frame(current_frame)
        aligned_faces = camera.face_detector.align_faces(current_frame, face_locations)
        embeddings = camera.face_detector.insightface_faces
        
        if not aligned_faces:
            return {"status": "success", "message": "Không có khuôn mặt để nhận dạng", "recognized_faces": []}
        
        # Nhận dạng khuôn mặt - FIXED: Giảm threshold để dễ nhận dạng hơn
        recognized_faces = camera.face_detector.recognize_faces(aligned_faces, threshold=0.70)
        
        return {
            "status": "success",
            "message": f"Nhận dạng {len(recognized_faces)} khuôn mặt",
            "recognized_faces": [{"name": name, "confidence": float(conf)} for name, conf in recognized_faces],
            "face_count": len(recognized_faces)
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi khi nhận dạng khuôn mặt: {str(e)}"}

@app.route('/database_info')
def database_info():
    """API để lấy thông tin face database"""
    if not camera.enable_embedding or not camera.face_detector:
        return {"status": "error", "message": "Face embedding chưa được bật"}
    
    try:
        db_info = camera.face_detector.get_database_info()
        return {
            "status": "success",
            "database_info": db_info
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi khi lấy thông tin database: {str(e)}"}

@app.route('/clear_database', methods=['POST'])
def clear_database():
    """API để xóa toàn bộ face database"""
    if not camera.enable_embedding or not camera.face_detector:
        return {"status": "error", "message": "Face embedding chưa được bật"}
    
    try:
        camera.face_detector.face_embedding.clear_database()
        return {
            "status": "success",
            "message": "Đã xóa toàn bộ face database"
        }
    except Exception as e:
        return {"status": "error", "message": f"Lỗi khi xóa database: {str(e)}"}

# ==================== BACKUP UPLOAD ENDPOINT ====================

@app.route('/upload_face', methods=['POST'])
def upload_face_backup():
    """Backup endpoint để upload ảnh khuôn mặt"""
    if not camera.enable_face_detection or not camera.face_detector:
        return {"status": "error", "message": "Face detection chưa được bật"}
    
    if not camera.enable_embedding:
        return {"status": "error", "message": "Face embedding chưa được bật"}
    
    try:
        # Debug: Log request data
        logger.info(f"Backup upload - Request method: {request.method}")
        logger.info(f"Backup upload - Request content type: {request.content_type}")
        logger.info(f"Backup upload - Request files: {list(request.files.keys())}")
        logger.info(f"Backup upload - Request form: {dict(request.form)}")
        
        # Lấy thông tin từ form data
        name = request.form.get('name', 'Unknown')
        description = request.form.get('description', '')
        email = request.form.get('email', '')
        phone = request.form.get('phone', '')
        department = request.form.get('department', '')
        position = request.form.get('position', '')
        
        logger.info(f"Backup form data - name: {name}, email: {email}")
        
        # Kiểm tra file upload
        if 'image' not in request.files:
            logger.error("Backup upload - Không có file 'image' trong request.files")
            return {"status": "error", "message": "Không có file ảnh"}
        
        file = request.files['image']
        logger.info(f"Backup file info - filename: {file.filename}, content_type: {file.content_type}")
        
        if file.filename == '' or file.filename is None:
            return {"status": "error", "message": "Chưa chọn file"}
        
        if not allowed_file(file.filename):
            return {"status": "error", "message": "Định dạng file không được hỗ trợ"}
        
        # Lưu file upload
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        logger.info(f"Backup saving file to: {filepath}")
        file.save(filepath)
        
        # Đọc và xử lý ảnh
        image = cv2.imread(filepath)
        if image is None:
            logger.error(f"Backup - Không thể đọc file ảnh: {filepath}")
            return {"status": "error", "message": "Không thể đọc file ảnh"}
        
        logger.info(f"Backup - Image loaded successfully: {image.shape}")
        
        # Detect khuôn mặt trước (không resize ảnh gốc)
        face_locations = camera.face_detector.detect_faces_in_frame(image)
        aligned_faces = camera.face_detector.align_faces(image, face_locations)
        embeddings = camera.face_detector.insightface_faces
        
        # Nếu có khuôn mặt, cắt và chuẩn hóa kích thước
        if face_locations:
            # Cắt khuôn mặt đầu tiên và resize về kích thước chuẩn
            top, right, bottom, left = face_locations[0]
            
            # Validate face coordinates
            if top >= bottom or left >= right:
                logger.error(f"Backup - Invalid face coordinates: top={top}, bottom={bottom}, left={left}, right={right}")
                return {"status": "error", "message": "Tọa độ khuôn mặt không hợp lệ"}
            
            # Ensure coordinates are within image bounds
            h, w = image.shape[:2]
            top = max(0, min(top, h-1))
            bottom = max(top+1, min(bottom, h))
            left = max(0, min(left, w-1))
            right = max(left+1, min(right, w))
            
            face_crop = image[top:bottom, left:right]
            
            # Check if face_crop is valid (not empty)
            if face_crop.size == 0 or face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
                logger.error(f"Backup - Empty face crop: shape={face_crop.shape}")
                return {"status": "error", "message": "Không thể cắt khuôn mặt từ ảnh"}
            
            logger.info(f"Backup - Face crop shape: {face_crop.shape}")
            
            # Resize khuôn mặt về kích thước chuẩn (160x160)
            target_face_size = (160, 160)
            face_crop_resized = cv2.resize(face_crop, target_face_size)
            
            # Tạo ảnh nền với kích thước chuẩn (640x480)
            target_width, target_height = 640, 480
            normalized_image = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            
            # Đặt khuôn mặt vào giữa ảnh
            face_h, face_w = face_crop_resized.shape[:2]
            start_y = (target_height - face_h) // 2
            start_x = (target_width - face_w) // 2
            normalized_image[start_y:start_y+face_h, start_x:start_x+face_w] = face_crop_resized
            
            # Cập nhật face_locations cho ảnh đã chuẩn hóa
            new_top = start_y
            new_bottom = start_y + face_h
            new_left = start_x
            new_right = start_x + face_w
            face_locations = [(new_top, new_right, new_bottom, new_left)]
            
            # Cập nhật aligned_faces
            aligned_faces = [face_crop_resized]
            
            logger.info(f"Backup - Cropped face and normalized to: {normalized_image.shape}")
            
            # Giảm chất lượng để match với camera stream
            ret, buffer = cv2.imencode('.jpg', normalized_image, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ret:
                normalized_image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
                logger.info(f"Backup - Compressed normalized image")
            
            # Cập nhật image để sử dụng ảnh đã chuẩn hóa
            image = normalized_image
        
        logger.info(f"Backup - Face detection result: {len(face_locations)} faces, {len(aligned_faces)} aligned")
        
        if not face_locations:
            # Không xóa file, chỉ báo lỗi
            logger.warning(f"Backup - Không tìm thấy khuôn mặt trong ảnh: {filepath}")
            return {"status": "error", "message": "Không tìm thấy khuôn mặt trong ảnh"}
        
        # Thực hiện nhận dạng để có thông tin cho ảnh detection
        recognized_faces = []
        if embeddings and any(emb is not None for emb in embeddings):
            recognized_faces = camera.face_detector.recognize_faces(aligned_faces, threshold=0.70)
            logger.info(f"Backup - Recognition result: {[f'{name} ({conf:.2f})' for name, conf in recognized_faces]}")
        
        # Không cần lưu ảnh detection với bounding box cho upload
        # Chỉ lưu ảnh gốc và aligned faces
        
        # Thêm vào database (sử dụng aligned_faces thật + InsightFace faces)
        success_count = 0
        if embeddings and any(emb is not None for emb in embeddings):
            # GIẢI PHÁP MỚI: Pass InsightFace faces cho embedding extraction
            success_count = camera.face_detector.add_face_to_database(name, aligned_faces)
        else:
            logger.warning("Backup - Không có embedding để thêm vào database")
        
        # Lưu thông tin metadata
        metadata = {
            "name": name,
            "description": description,
            "email": email,
            "phone": phone,
            "department": department,
            "position": position,
            "upload_time": time.time(),
            "file_path": filepath,
            "detection_file_path": None,  # Không cần bounding box cho upload
            "face_count": success_count,
            "detected_faces": len(face_locations),
            "recognized_faces": [{"name": name, "confidence": float(conf)} for name, conf in recognized_faces] if recognized_faces else []
        }
        
        # Lưu metadata vào file JSON
        import json
        # Sửa lỗi: chỉ thay thế extension cuối cùng
        metadata_file = filepath.rsplit('.', 1)[0] + '_metadata.json'
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Backup upload successful: {success_count} faces added for {name}")
        
        return {
            "status": "success",
            "message": f"Đã thêm {success_count} khuôn mặt của {name} vào database",
            "face_count": success_count,
            "total_faces": len(aligned_faces),
            "detected_faces": len(face_locations),
            "detection_image": None,  # Không cần bounding box cho upload
            "recognized_faces": [{"name": name, "confidence": float(conf)} for name, conf in recognized_faces] if recognized_faces else [],
            "metadata": metadata
        }
        
    except Exception as e:
        logger.error(f"Backup upload error: {str(e)}", exc_info=True)
        return {"status": "error", "message": f"Lỗi khi upload: {str(e)}"}

# ==================== SWAGGER API ENDPOINTS ====================

@face_ns.route('/upload')
class UploadFace(Resource):
    @face_ns.doc('upload_face_image')
    def post(self):
        """Upload ảnh khuôn mặt kèm thông tin người dùng"""
        if not camera.enable_face_detection or not camera.face_detector:
            return {"status": "error", "message": "Face detection chưa được bật"}, 400
        
        if not camera.enable_embedding:
            return {"status": "error", "message": "Face embedding chưa được bật"}, 400
        
        try:
            # Debug: Log request data
            logger.info(f"Request method: {request.method}")
            logger.info(f"Request content type: {request.content_type}")
            logger.info(f"Request files: {list(request.files.keys())}")
            logger.info(f"Request form: {dict(request.form)}")
            
            # Lấy thông tin từ form data
            name = request.form.get('name', 'Unknown')
            description = request.form.get('description', '')
            email = request.form.get('email', '')
            phone = request.form.get('phone', '')
            department = request.form.get('department', '')
            position = request.form.get('position', '')
            
            logger.info(f"Form data - name: {name}, email: {email}")
            
            # Kiểm tra file upload
            if 'image' not in request.files:
                logger.error("Không có file 'image' trong request.files")
                return {"status": "error", "message": "Không có file ảnh"}, 400
            
            file = request.files['image']
            logger.info(f"File info - filename: {file.filename}, content_type: {file.content_type}")
            
            if file.filename == '' or file.filename is None:
                return {"status": "error", "message": "Chưa chọn file"}, 400
            
            if not allowed_file(file.filename):
                return {"status": "error", "message": "Định dạng file không được hỗ trợ"}, 400
            
            # Lưu file upload
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4()}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            
            logger.info(f"Saving file to: {filepath}")
            file.save(filepath)
            
            # Đọc và xử lý ảnh
            image = cv2.imread(filepath)
            if image is None:
                logger.error(f"Không thể đọc file ảnh: {filepath}")
                return {"status": "error", "message": "Không thể đọc file ảnh"}, 400
            
            logger.info(f"Image loaded successfully: {image.shape}")
            
            # Detect khuôn mặt trước (không resize ảnh gốc)
            face_locations = camera.face_detector.detect_faces_in_frame(image)
            aligned_faces = camera.face_detector.align_faces(image, face_locations)
            embeddings = camera.face_detector.insightface_faces
            
            # FIXED: Sử dụng aligned_faces từ InsightFace thay vì tự crop
            # InsightFace đã xử lý alignment và crop tốt hơn
            if aligned_faces:
                logger.info(f"✅ Using InsightFace aligned faces: {len(aligned_faces)} faces")
                # Không cần chuẩn hóa thêm vì InsightFace đã xử lý tốt
            else:
                # Fallback: tự crop nếu không có aligned_faces
                if face_locations:
                    top, right, bottom, left = face_locations[0]
                    
                    # Validate face coordinates
                    if top >= bottom or left >= right:
                        logger.error(f"Invalid face coordinates: top={top}, bottom={bottom}, left={left}, right={right}")
                        return {"status": "error", "message": "Tọa độ khuôn mặt không hợp lệ"}
                    
                    # Ensure coordinates are within image bounds
                    h, w = image.shape[:2]
                    top = max(0, min(top, h-1))
                    bottom = max(top+1, min(bottom, h))
                    left = max(0, min(left, w-1))
                    right = max(left+1, min(right, w))
                    
                    face_crop = image[top:bottom, left:right]
                    
                    # Check if face_crop is valid (not empty)
                    if face_crop.size == 0 or face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
                        logger.error(f"Empty face crop: shape={face_crop.shape}")
                        return {"status": "error", "message": "Không thể cắt khuôn mặt từ ảnh"}
                    
                    # Resize về kích thước chuẩn (256x256) để match với camera
                    target_face_size = (256, 256)
                    face_crop_resized = cv2.resize(face_crop, target_face_size)
                    aligned_faces = [face_crop_resized]
                    
                    logger.info(f"✅ Fallback: Cropped and resized face to: {face_crop_resized.shape}")
            
            logger.info(f"Face detection result: {len(face_locations)} faces, {len(aligned_faces)} aligned")
            
            if not face_locations:
                # Không xóa file, chỉ báo lỗi
                logger.warning(f"Không tìm thấy khuôn mặt trong ảnh: {filepath}")
                return {"status": "error", "message": "Không tìm thấy khuôn mặt trong ảnh"}, 400
            
            # Thêm vào database TRƯỚC khi nhận dạng
            success_count = 0
            if embeddings and any(emb is not None for emb in embeddings):
                # GIẢI PHÁP MỚI: Pass InsightFace faces cho embedding extraction
                success_count = camera.face_detector.add_face_to_database(name, aligned_faces)
                logger.info(f"✅ Đã thêm {name} vào database trước khi nhận dạng")
            else:
                logger.warning("Không có embedding để thêm vào database")
            
            # Thực hiện nhận dạng SAU khi đã thêm vào database
            recognized_faces = []
            if embeddings and any(emb is not None for emb in embeddings):
                recognized_faces = camera.face_detector.recognize_faces(aligned_faces, threshold=0.70)
                logger.info(f"Recognition result after adding to DB: {[f'{name} ({conf:.2f})' for name, conf in recognized_faces]}")
            
            # Không cần lưu ảnh detection với bounding box cho upload
            # Chỉ lưu ảnh gốc và aligned faces
            
            # Lưu aligned faces từ upload (giống camera)
            aligned_filepaths = []
            if aligned_faces:
                aligned_filepaths = camera.face_detector.save_aligned_faces(aligned_faces, output_dir="aligned_faces")
                logger.info(f"✅ Đã lưu {len(aligned_filepaths)} aligned faces từ upload")
            
            # Lưu thông tin metadata
            metadata = {
                "name": name,
                "description": description,
                "email": email,
                "phone": phone,
                "department": department,
                "position": position,
                "upload_time": time.time(),
                "file_path": filepath,
                "detection_file_path": None,  # Không cần bounding box cho upload
                "aligned_file_paths": aligned_filepaths,
                "face_count": success_count,
                "detected_faces": len(face_locations),
                "recognized_faces": [{"name": name, "confidence": float(conf)} for name, conf in recognized_faces] if recognized_faces else []
            }
            
            # Lưu metadata vào file JSON
            import json
            # Sửa lỗi: chỉ thay thế extension cuối cùng
            metadata_file = filepath.rsplit('.', 1)[0] + '_metadata.json'
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Upload successful: {success_count} faces added for {name}")
            
            return {
                "status": "success",
                "message": f"Đã thêm {success_count} khuôn mặt của {name} vào database",
                "face_count": success_count,
                "total_faces": len(aligned_faces),
                "detected_faces": len(face_locations),
                "detection_image": None,  # Không cần bounding box cho upload
                "aligned_images": aligned_filepaths,
                "recognized_faces": [{"name": name, "confidence": float(conf)} for name, conf in recognized_faces] if recognized_faces else [],
                "metadata": metadata
            }
            
        except Exception as e:
            logger.error(f"Upload error: {str(e)}", exc_info=True)
            return {"status": "error", "message": f"Lỗi khi upload: {str(e)}"}, 500

@face_ns.route('/recognize')
class RecognizeFaces(Resource):
    @face_ns.marshal_with(recognition_result_model)
    @face_ns.doc('recognize_faces')
    def get(self):
        """Nhận dạng khuôn mặt từ camera hiện tại"""
        if not camera.enable_face_detection or not camera.face_detector:
            return {"status": "error", "message": "Face detection chưa được bật"}, 400
        
        if not camera.enable_embedding:
            return {"status": "error", "message": "Face embedding chưa được bật"}, 400
        
        try:
            # Lấy frame hiện tại và detect faces
            current_frame = camera.get_frame()
            if current_frame is None:
                return {"status": "success", "message": "Không có frame để xử lý", "recognized_faces": [], "face_count": 0}
            
            # Detect, align và extract embeddings
            face_locations = camera.face_detector.detect_faces_in_frame(current_frame)
            aligned_faces = camera.face_detector.align_faces(current_frame, face_locations)
            embeddings = camera.face_detector.insightface_faces
            
            if not aligned_faces:
                return {"status": "success", "message": "Không có khuôn mặt để nhận dạng", "recognized_faces": [], "face_count": 0}
            
            # Nhận dạng khuôn mặt
            recognized_faces = camera.face_detector.recognize_faces(aligned_faces, threshold=0.70)
            
            # Format kết quả
            result_faces = []
            for i, (name, conf) in enumerate(recognized_faces):
                result_faces.append({
                    "name": name,
                    "confidence": float(conf),
                    "face_id": f"face_{i+1}"
                })
            
            return {
                "status": "success",
                "message": f"Nhận dạng {len(recognized_faces)} khuôn mặt",
                "recognized_faces": result_faces,
                "face_count": len(recognized_faces)
            }
            
        except Exception as e:
            return {"status": "error", "message": f"Lỗi khi nhận dạng: {str(e)}"}, 500

@face_ns.route('/database')
class DatabaseInfo(Resource):
    @face_ns.marshal_with(database_info_model)
    @face_ns.doc('get_database_info')
    def get(self):
        """Lấy thông tin face database"""
        if not camera.enable_embedding or not camera.face_detector:
            return {"error": "Face embedding chưa được bật"}, 400
        
        try:
            db_info = camera.face_detector.get_database_info()
            return db_info
        except Exception as e:
            return {"error": f"Lỗi khi lấy thông tin database: {str(e)}"}, 500

@face_ns.route('/database/clear', methods=['POST'])
class ClearDatabase(Resource):
    @face_ns.doc('clear_database')
    def post(self):
        """Xóa toàn bộ face database"""
        if not camera.enable_embedding or not camera.face_detector:
            return {"status": "error", "message": "Face embedding chưa được bật"}, 400
        
        try:
            camera.face_detector.face_embedding.clear_database()
            return {"status": "success", "message": "Đã xóa toàn bộ face database"}
        except Exception as e:
            return {"status": "error", "message": f"Lỗi khi xóa database: {str(e)}"}, 500

@face_ns.route('/status')
class CameraStatus(Resource):
    @face_ns.doc('get_camera_status')
    def get(self):
        """Lấy trạng thái camera và hệ thống"""
        face_count = camera.get_face_count() if camera.enable_face_detection else 0
        return {
            "camera_status": "running" if camera.running else "stopped",
            "rtsp_url": camera.rtsp_url,
            "connected": camera.cap.isOpened() if camera.cap else False,
            "face_detection_enabled": camera.enable_face_detection,
            "face_alignment_enabled": camera.enable_alignment,
            "face_embedding_enabled": camera.enable_embedding,
            "face_size": camera.face_size,
            "embedding_model": camera.embedding_model,
            "current_face_count": face_count,
            "detection_method": "insightface"
        }

@face_ns.route('/greetings')
class Greetings(Resource):
    @face_ns.doc('get_greetings_log')
    def get(self):
        """Lấy danh sách lời chào đã gửi"""
        try:
            # Lấy danh sách greeting attributes từ camera
            greetings = []
            for attr_name in dir(camera):
                if attr_name.startswith('greeting_'):
                    greeting_time = getattr(camera, attr_name, 0)
                    if greeting_time > 0:
                        name = attr_name.replace('greeting_', '').split('_')[0]
                        greetings.append({
                            "name": name,
                            "last_greeting_time": greeting_time,
                            "time_ago": time.time() - greeting_time
                        })
            
            return {
                "status": "success",
                "greetings": greetings,
                "total_greetings": len(greetings)
            }
        except Exception as e:
            return {"status": "error", "message": f"Lỗi khi lấy danh sách chào: {str(e)}"}, 500

@face_ns.route('/tracks')
class Tracks(Resource):
    @face_ns.doc('get_active_tracks')
    def get(self):
        """Lấy danh sách tracks đang hoạt động"""
        try:
            tracking_results = camera.get_tracking_results()
            active_tracks = camera.get_active_tracks()
            
            tracks_info = []
            for track_id in active_tracks:
                track_info = camera.get_track_info(track_id)
                if track_info:
                    tracks_info.append(track_info)
            
            return {
                "status": "success",
                "active_tracks": active_tracks,
                "tracks_info": tracks_info,
                "total_tracks": len(tracks_info)
            }
        except Exception as e:
            return {"status": "error", "message": f"Lỗi khi lấy danh sách tracks: {str(e)}"}, 500

@face_ns.route('/tracks/<int:track_id>')
class TrackInfo(Resource):
    @face_ns.doc('get_track_info')
    def get(self, track_id):
        """Lấy thông tin chi tiết của một track"""
        try:
            track_info = camera.get_track_info(track_id)
            if track_info:
                return {
                    "status": "success",
                    "track_info": track_info
                }
            else:
                return {"status": "error", "message": f"Track ID {track_id} không tồn tại"}, 404
        except Exception as e:
            return {"status": "error", "message": f"Lỗi khi lấy thông tin track: {str(e)}"}, 500

@face_ns.route('/tracks/<int:track_id>/recognize', methods=['POST'])
class RecognizeTrack(Resource):
    @face_ns.doc('force_recognize_track')
    def post(self, track_id):
        """Buộc nhận dạng một track"""
        try:
            data = request.get_json()
            name = data.get('name', 'Unknown')
            confidence = data.get('confidence', 0.8)
            
            success = camera.force_recognize_track(track_id, name, confidence)
            if success:
                return {
                    "status": "success",
                    "message": f"Đã nhận dạng track {track_id} là {name}",
                    "track_id": track_id,
                    "name": name,
                    "confidence": confidence
                }
            else:
                return {"status": "error", "message": "Không thể nhận dạng track"}, 400
        except Exception as e:
            return {"status": "error", "message": f"Lỗi khi nhận dạng track: {str(e)}"}, 500

@face_ns.route('/tracks/statistics')
class TrackingStatistics(Resource):
    @face_ns.doc('get_tracking_statistics')
    def get(self):
        """Lấy thống kê tracking"""
        try:
            stats = camera.get_tracking_statistics()
            return {
                "status": "success",
                "statistics": stats
            }
        except Exception as e:
            return {"status": "error", "message": f"Lỗi khi lấy thống kê tracking: {str(e)}"}, 500

@face_ns.route('/tracks/reset', methods=['POST'])
class ResetTracking(Resource):
    @face_ns.doc('reset_tracking')
    def post(self):
        """Reset toàn bộ tracking"""
        try:
            camera.reset_tracking()
            return {
                "status": "success",
                "message": "Đã reset toàn bộ tracking"
            }
        except Exception as e:
            return {"status": "error", "message": f"Lỗi khi reset tracking: {str(e)}"}, 500

def check_camera_connectivity():
    """Kiểm tra kết nối đến camera"""
    camera_ip = "192.168.15.160"
    camera_port = 554
    
    print(f"🔍 Kiểm tra kết nối đến camera {camera_ip}:{camera_port}")
    
    # 1. Ping test
    try:
        result = subprocess.run(['ping', '-c', '1', camera_ip], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print("✅ Ping thành công - Camera có thể truy cập")
        else:
            print("❌ Ping thất bại - Camera không thể truy cập")
            return False
    except Exception as e:
        print(f"❌ Lỗi ping: {e}")
        return False
    
    # 2. Port test
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5)
        result = sock.connect_ex((camera_ip, camera_port))
        sock.close()
        
        if result == 0:
            print(f"✅ Port {camera_port} mở - Camera đang lắng nghe")
        else:
            print(f"❌ Port {camera_port} đóng - Camera không lắng nghe")
            return False
    except Exception as e:
        print(f"❌ Lỗi kiểm tra port: {e}")
        return False
    
    return True

if __name__ == '__main__':
    # Bỏ qua kiểm tra ping, thử kết nối trực tiếp đến camera
    print("⚠️ Bỏ qua kiểm tra ping, thử kết nối trực tiếp đến camera...")
    print("🔗 URL RTSP: rtsp://admin:L2568AB5@192.168.15.160:554/cam/realmonitor?channel=1&subtype=0&unicast=true&proto=Onvif")

    # Tự động khởi động camera khi chạy ứng dụng
    logger.info("Đang khởi động ứng dụng RTSP Camera Viewer...")
    
    # Tạo thư mục templates nếu chưa có
    import os
    if not os.path.exists('templates'):
        os.makedirs('templates')
    
    # Template đã được tạo trong file templates/index.html
    # Không cần tạo HTML content trong code nữa
    
    # Khởi động camera
    if camera.start_streaming():
        logger.info("Camera đã được khởi động thành công")
    else:
        logger.warning("Không thể khởi động camera, bạn có thể thử lại sau")
    
    # Chạy Flask app
    logger.info("Đang khởi động web server...")
    logger.info("Truy cập: http://localhost:8080")
    
    app.run(host='0.0.0.0', port=8080, debug=True, threaded=True)
