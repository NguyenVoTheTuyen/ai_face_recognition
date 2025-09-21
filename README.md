# 🤖 AI Face Recognition System

Hệ thống nhận diện khuôn mặt thời gian thực sử dụng InsightFace, được xây dựng bằng Python Flask và OpenCV với tối ưu hóa hiệu suất.

## ✨ Tính năng

- **Real-time Face Detection**: Phát hiện khuôn mặt thời gian thực từ RTSP camera
- **Face Recognition**: Nhận diện khuôn mặt dựa trên database đã lưu với độ chính xác cao
- **Face Alignment**: Căn chỉnh khuôn mặt để tăng độ chính xác nhận dạng
- **Face Embedding**: Trích xuất đặc trưng khuôn mặt thành vector số
- **Face Tracking**: Theo dõi khuôn mặt qua nhiều frame với SORT algorithm
- **InsightFace Integration**: Sử dụng InsightFace cho detection và recognition
- **Web Interface**: Giao diện web với Swagger UI để quản lý
- **REST API**: API endpoints đầy đủ để tích hợp với hệ thống khác
- **Database Management**: Quản lý database khuôn mặt với pickle
- **Performance Optimization**: Throttling, caching, frame skipping

## 🏗️ Kiến trúc hệ thống

```
camera/
├── main.py                    # Flask app chính với Swagger UI
├── requirements.txt           # Dependencies
├── face_database.pkl         # Database khuôn mặt
├── configs/
│   └── index.py              # Cấu hình RTSP URL
├── models/
│   ├── read_rtsp.py          # RTSP camera service
│   ├── face_detection.py     # Face detection với InsightFace
│   ├── face_alignment.py     # Face alignment và preprocessing
│   ├── face_embedding.py     # Face embedding và recognition
│   └── face_tracking.py      # Face tracking với SORT algorithm
├── templates/
│   └── index.html            # Web interface
├── uploads/                  # Ảnh đã upload
├── aligned_faces/            # Ảnh khuôn mặt đã align
└── venv/                     # Virtual environment
```

## 🚀 Cài đặt

### 1. Clone repository

```bash
git clone <repository-url>
cd camera
```

### 2. Tạo virtual environment

```bash
python3.10 -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate     # Windows
```

### 3. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

**Lưu ý**: Hệ thống yêu cầu Python 3.10 để tương thích với InsightFace và TensorFlow.

### 4. Cấu hình RTSP URL

Chỉnh sửa file `configs/index.py`:

```python
RTSP_URL = "rtsp://username:password@ip:port/path"
```

## ⚙️ Cấu hình

### 1. Cấu hình camera RTSP

Chỉnh sửa file `configs/index.py`:

```python
RTSP_URL = "rtsp://username:password@ip:port/path"
```

### 2. Cấu hình hệ thống

Trong `main.py`, bạn có thể tùy chỉnh:

```python
# Camera configuration
camera = RTSPCamera(
    rtsp_url=RTSP_URL,
    enable_face_detection=True,
    detection_method='insightface',
    face_confidence=0.5,
    enable_alignment=True,
    face_size=(160, 160),
    enable_embedding=True,
    embedding_model='insightface',
    enable_tracking=True    # Bật Face Tracking
)
```

### 3. Tối ưu hiệu suất

- **Throttling**: Face detection mỗi 0.5 giây
- **Frame skipping**: Xử lý mỗi 3 frame
- **JPEG quality**: 60% để giảm bandwidth
- **Buffer size**: Tối thiểu để giảm delay

## 🎯 Sử dụng

### 1. Khởi động hệ thống

```bash
python main.py
```

### 2. Truy cập web interface

- **Trang chủ**: `http://localhost:8080`
- **Swagger UI**: `http://localhost:8080/swagger/`

### 3. Thêm khuôn mặt vào database

#### Cách 1: Sử dụng Swagger UI

1. Truy cập `http://localhost:8080/swagger/`
2. Tìm endpoint `POST /api/v1/faces/upload`
3. Upload ảnh và nhập thông tin
4. Click "Execute"

#### Cách 2: Sử dụng API trực tiếp

```bash
curl -X POST "http://localhost:8080/upload_face" \
  -F "name=Nguyễn Văn A" \
  -F "email=nguyenvana@example.com" \
  -F "image=@/path/to/face.jpg"
```

### 4. Xem kết quả nhận diện

- Hệ thống tự động phát hiện, nhận diện và theo dõi khuôn mặt
- Kết quả hiển thị trong console: `👋 Xin chào [Tên]! (Track ID: 1, Độ tin cậy: 0.87)`
- Face Tracking tránh spam greeting (chỉ chào 1 lần mỗi track)
- Video stream hiển thị raw video (không có bounding box để tối ưu hiệu suất)

## 📡 API Endpoints

### Camera Control

- `GET /start_camera` - Khởi động camera
- `GET /stop_camera` - Dừng camera
- `GET /status` - Kiểm tra trạng thái camera
- `GET /video_feed` - Video stream

### Face Management (Swagger UI)

- `POST /api/v1/faces/upload` - Upload ảnh khuôn mặt với metadata
- `GET /api/v1/faces/recognize` - Nhận dạng khuôn mặt hiện tại
- `GET /api/v1/faces/database` - Lấy thông tin database
- `POST /api/v1/faces/database/clear` - Xóa toàn bộ database
- `GET /api/v1/faces/status` - Trạng thái hệ thống
- `GET /api/v1/faces/greetings` - Lịch sử chào hỏi

### Face Tracking (Swagger UI)

- `GET /api/v1/faces/tracks` - Lấy danh sách tracks đang hoạt động
- `GET /api/v1/faces/tracks/{id}` - Thông tin chi tiết của một track
- `POST /api/v1/faces/tracks/{id}/recognize` - Buộc nhận dạng một track
- `GET /api/v1/faces/tracks/statistics` - Thống kê tracking
- `POST /api/v1/faces/tracks/reset` - Reset toàn bộ tracking

### Backup Endpoints

- `POST /upload_face` - Upload ảnh (backup endpoint)
- `GET /face_count` - Số lượng khuôn mặt hiện tại
- `GET /toggle_face_detection` - Bật/tắt face detection
- `GET /toggle_face_alignment` - Bật/tắt face alignment
- `GET /save_aligned_faces` - Lưu aligned faces hiện tại

## 🔧 Tùy chỉnh

### Thay đổi cấu hình detection

```python
# Trong main.py
camera = RTSPCamera(
    face_confidence=0.5,        # Ngưỡng tin cậy (0.0-1.0)
    enable_alignment=True,      # Bật/tắt face alignment
    face_size=(160, 160),       # Kích thước chuẩn cho alignment
    enable_embedding=True,      # Bật/tắt face embedding
    embedding_model='insightface',  # Mô hình embedding
    enable_tracking=True        # Bật/tắt face tracking
)
```

### Tối ưu hiệu suất

```python
# Trong models/face_detection.py
self.detection_interval = 0.5  # Throttling: detect mỗi 0.5s

# Trong models/read_rtsp.py
if frame_count % 3 == 0:  # Frame skipping: xử lý mỗi 3 frame

# Trong main.py
cv2.IMWRITE_JPEG_QUALITY, 60  # JPEG quality: 60%
```

### Thay đổi ngưỡng nhận dạng

```python
# Trong models/face_embedding.py
def find_most_similar(self, query_embedding, threshold=0.6):
    # Thay đổi threshold để điều chỉnh độ nhạy nhận dạng
```

## 📊 Performance

### Với tối ưu hóa hiện tại

- **Face Detection**: ~100-200ms per frame (với throttling 0.5s)
- **Face Recognition**: ~50-100ms per face
- **Face Alignment**: ~20-50ms per face
- **Face Tracking**: ~10-20ms per frame (SORT algorithm)
- **Total FPS**: 15-30 FPS (video stream)
- **Memory Usage**: ~500-800MB RAM

### Tối ưu hóa đã áp dụng

- **Throttling**: Face detection mỗi 0.5 giây
- **Frame skipping**: Xử lý mỗi 3 frame
- **JPEG compression**: 60% quality
- **Buffer optimization**: Minimal buffer size
- **Caching**: Cache kết quả detection
- **SORT Tracking**: Theo dõi khuôn mặt hiệu quả

## 🐛 Troubleshooting

### 1. Camera không kết nối được

- Kiểm tra RTSP URL trong `configs/index.py`
- Kiểm tra username/password
- Kiểm tra network connectivity
- Thử các backend khác nhau (FFMPEG, GStreamer)

### 2. InsightFace không hoạt động

- Kiểm tra Python version (yêu cầu 3.10)
- Cài đặt lại InsightFace: `pip install insightface`
- Kiểm tra ONNX Runtime: `pip install onnxruntime`

### 3. Face detection không hoạt động

- Kiểm tra logs: `WARNING:models.face_embedding:Không tìm thấy khuôn mặt`
- Kiểm tra ảnh có khuôn mặt rõ ràng không
- Thử giảm `face_confidence` xuống 0.3
- Kiểm tra ảnh có kích thước quá nhỏ không

### 4. Performance chậm

- Tăng `detection_interval` lên 1.0 giây
- Tăng frame skipping lên 5 frames
- Giảm `face_size` xuống (112, 112)
- Kiểm tra CPU usage

### 5. Lỗi HEVC

- Lỗi `Could not find ref with POC` là bình thường
- Hệ thống tự động xử lý và tiếp tục
- Nếu quá nhiều lỗi, thử thay đổi RTSP URL

## 📝 Logs

Hệ thống sử dụng Python logging. Để xem logs chi tiết:

```python
# Trong main.py
logging.basicConfig(level=logging.DEBUG)
```

### Các log quan trọng:

- `INFO:models.read_rtsp:🎯 Nhận dạng: ['Tên (0.87)']` - Kết quả nhận dạng
- `INFO:models.face_detection:🔍 Phát hiện X khuôn mặt` - Số lượng khuôn mặt
- `WARNING:models.face_embedding:Không tìm thấy khuôn mặt` - Lỗi detection
- `ERROR:models.read_rtsp:Lỗi khi phát hiện` - Lỗi hệ thống

## 🎯 Face Tracking

### SORT Algorithm

Hệ thống sử dụng **SORT (Simple Online and Realtime Tracking)** algorithm để theo dõi khuôn mặt:

- **Track ID**: Mỗi khuôn mặt được gán ID duy nhất
- **Centroid Tracking**: Theo dõi vị trí trung tâm khuôn mặt
- **Hungarian Assignment**: Gán optimal khuôn mặt với tracks
- **Disappeared Counter**: Đếm số frame khuôn mặt biến mất
- **Recognition Cooldown**: Tránh spam greeting (30 giây)

### Cấu hình Tracking

```python
# Trong models/face_tracking.py
FaceTracker(
    max_disappeared=30,    # 30 frames trước khi xóa track
    max_distance=100,      # 100 pixels để gán track
    min_hits=3            # 3 lần phát hiện để tạo track
)
```

### API Tracking

```bash
# Lấy danh sách tracks
curl http://localhost:8080/api/v1/faces/tracks

# Lấy thông tin track cụ thể
curl http://localhost:8080/api/v1/faces/tracks/1

# Buộc nhận dạng track
curl -X POST http://localhost:8080/api/v1/faces/tracks/1/recognize \
  -H "Content-Type: application/json" \
  -d '{"name": "John Doe", "confidence": 0.9}'

# Lấy thống kê tracking
curl http://localhost:8080/api/v1/faces/tracks/statistics

# Reset tracking
curl -X POST http://localhost:8080/api/v1/faces/tracks/reset
```

### Lợi ích Tracking

- **Tránh spam greeting**: Chỉ chào 1 lần mỗi track
- **Theo dõi liên tục**: Biết người đó vẫn ở đó
- **ID duy nhất**: Mỗi người có 1 track ID
- **Performance tốt**: SORT algorithm hiệu quả
- **Robust**: Xử lý khuôn mặt biến mất/tái xuất

## 🔄 Workflow

### Quy trình nhận dạng:

1. **RTSP Stream** → Camera gửi video
2. **Face Detection** → InsightFace phát hiện khuôn mặt
3. **Face Alignment** → Căn chỉnh khuôn mặt (160x160)
4. **Face Embedding** → Trích xuất vector đặc trưng
5. **Face Recognition** → So sánh với database
6. **Face Tracking** → Gán ID và theo dõi qua frames (SORT)
7. **Greeting** → In lời chào nếu nhận dạng thành công (tránh spam)

### Quy trình upload:

1. **Upload Image** → Người dùng upload ảnh
2. **Face Detection** → Phát hiện khuôn mặt trong ảnh
3. **Face Processing** → Cắt, resize, chuẩn hóa
4. **Face Embedding** → Trích xuất vector
5. **Database Storage** → Lưu vào face_database.pkl

## 🤝 Contributing

1. Fork repository
2. Tạo feature branch
3. Commit changes
4. Push to branch
5. Tạo Pull Request

## 📄 License

MIT License - xem file LICENSE để biết thêm chi tiết.

## 🙏 Acknowledgments

- **InsightFace** team cho face recognition models
- **OpenCV** team cho computer vision library
- **Flask** team cho web framework
- **ONNX Runtime** team cho model inference
- **NumPy** team cho numerical computing
- **SORT** algorithm cho face tracking implementation
