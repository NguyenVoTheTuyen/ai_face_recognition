#!/usr/bin/env python3
"""
Script tự động upload 200 ảnh không cần xác nhận
"""

import requests
import time
import random
import os
from datetime import datetime
import json

# Danh sách tên ngẫu nhiên - 200 tên hoàn toàn khác nhau
FIRST_NAMES = [
    "Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Phan", "Vũ", "Võ", "Đặng", "Bùi",
    "Đỗ", "Hồ", "Ngô", "Dương", "Lý", "Đinh", "Đào", "Tô", "Lương", "Cao",
    "Mai", "Lâm", "Tôn", "Thái", "Đoàn", "Hà", "Phùng", "Vương", "Tăng", "Quách",
    "Bạch", "Chu", "Đinh", "Đoàn", "Đỗ", "Dương", "Hà", "Hồ", "Lê", "Lý",
    "Mai", "Ngô", "Phạm", "Phan", "Quách", "Tăng", "Tô", "Trần", "Võ", "Vũ",
    "Vương", "Bùi", "Cao", "Đặng", "Hoàng", "Lâm", "Phùng", "Thái", "Tôn", "Bạch"
]

MIDDLE_NAMES = [
    "Văn", "Thị", "Minh", "Hồng", "Thanh", "Quang", "Hải", "Tuấn", "Đức", "Nam",
    "Linh", "Anh", "Hùng", "Dũng", "Cường", "Mạnh", "Kiệt", "Bảo", "Phong", "Huy",
    "Khoa", "Tài", "Thành", "Sơn", "Bình", "Hòa", "Tâm", "Tín", "Nghĩa", "Trí",
    "Vinh", "Hạnh", "Tuyết", "Mai", "Lan", "Hương", "Thu", "Đông", "Xuân", "Hạ",
    "Tùng", "Bách", "Đào", "Lê", "Mai", "Cúc", "Hồng", "Lan", "Huệ", "Lily",
    "Hoa", "Thảo", "Trúc", "Bamboo", "Rose", "Lotus", "Orchid", "Tulip", "Sunflower", "Daisy"
]

LAST_NAMES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "AA", "BB", "CC", "DD", "EE", "FF", "GG", "HH", "II", "JJ", "KK", "LL", "MM", "NN",
    "OO", "PP", "QQ", "RR", "SS", "TT", "UU", "VV", "WW", "XX", "YY", "ZZ", "AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH",
    "III", "JJJ", "KKK", "LLL", "MMM", "NNN", "OOO", "PPP", "QQQ", "RRR", "SSS", "TTT", "UUU", "VVV", "WWW", "XXX", "YYY", "ZZZ",
    "AAAA", "BBBB", "CCCC", "DDDD", "EEEE", "FFFF", "GGGG", "HHHH", "IIII", "JJJJ", "KKKK", "LLLL", "MMMM", "NNNN", "OOOO", "PPPP",
    "QQQQ", "RRRR", "SSSS", "TTTT", "UUUU", "VVVV", "WWWW", "XXXX", "YYYY", "ZZZZ", "AAAAA", "BBBBB", "CCCCC", "DDDDD", "EEEEE",
    "FFFFF", "GGGGG", "HHHHH", "IIIII", "JJJJJ", "KKKKK", "LLLLL", "MMMMM", "NNNNN", "OOOOO", "PPPPP", "QQQQQ", "RRRRR", "SSSSS",
    "TTTTT", "UUUUU", "VVVVV", "WWWWW", "XXXXX", "YYYYY", "ZZZZZ", "AAAAAA", "BBBBBB", "CCCCCC", "DDDDDD", "EEEEEE", "FFFFFF",
    "GGGGGG", "HHHHHH", "IIIIII", "JJJJJJ", "KKKKKK", "LLLLLL", "MMMMMM", "NNNNNN", "OOOOOO", "PPPPPP", "QQQQQQ", "RRRRRR",
    "SSSSSS", "TTTTTT", "UUUUUU", "VVVVVV", "WWWWWW", "XXXXXX", "YYYYYY", "ZZZZZZ", "AAAAAAA", "BBBBBBB", "CCCCCCC", "DDDDDDD",
    "EEEEEEE", "FFFFFFF", "GGGGGGG", "HHHHHHH", "IIIIIII", "JJJJJJJ", "KKKKKKK", "LLLLLLL", "MMMMMMM", "NNNNNNN", "OOOOOOO",
    "PPPPPPP", "QQQQQQQ", "RRRRRRR", "SSSSSSS", "TTTTTTT", "UUUUUUU", "VVVVVVV", "WWWWWWW", "XXXXXXX", "YYYYYYY", "ZZZZZZZ"
]

DEPARTMENTS = [
    "Công nghệ thông tin", "Kế toán", "Nhân sự", "Marketing", "Kinh doanh",
    "Sản xuất", "Chất lượng", "An toàn lao động", "Tài chính", "Pháp chế",
    "Đào tạo", "Nghiên cứu phát triển", "Vận hành", "Bảo trì", "Logistics"
]

POSITIONS = [
    "Giám đốc", "Phó giám đốc", "Trưởng phòng", "Phó trưởng phòng", "Trưởng nhóm",
    "Chuyên viên", "Nhân viên", "Thực tập sinh", "Cố vấn", "Chuyên gia",
    "Kỹ sư", "Kỹ thuật viên", "Quản lý dự án", "Phân tích viên", "Tư vấn"
]

EMAIL_DOMAINS = [
    "gmail.com", "yahoo.com", "hotmail.com", "company.com", "test.com",
    "example.com", "demo.com", "sample.com", "fake.com", "mock.com"
]

def generate_random_person(person_id):
    """Tạo thông tin người dùng ngẫu nhiên với ID duy nhất"""
    # Sử dụng person_id để đảm bảo tên duy nhất
    first_name = FIRST_NAMES[person_id % len(FIRST_NAMES)]
    middle_name = MIDDLE_NAMES[(person_id // len(FIRST_NAMES)) % len(MIDDLE_NAMES)]
    last_name = LAST_NAMES[person_id % len(LAST_NAMES)]
    
    # Tạo tên đầy đủ duy nhất
    full_name = f"{first_name} {middle_name} {last_name}"
    
    # Tạo email duy nhất dựa trên person_id
    email_prefix = f"{first_name.lower()}.{middle_name.lower()}.{last_name.lower()}"
    email = f"{email_prefix}@{random.choice(EMAIL_DOMAINS)}"
    
    # Tạo phone duy nhất dựa trên person_id
    phone = f"0{900000000 + person_id}"
    
    department = random.choice(DEPARTMENTS)
    position = random.choice(POSITIONS)
    description = f"Nhân viên {department} - {position} (ID: {person_id})"
    
    return {
        'name': full_name,
        'email': email,
        'phone': phone,
        'department': department,
        'position': position,
        'description': description
    }

def download_image_from_thispersondoesnotexist():
    """Tải ảnh từ thispersondoesnotexist.com"""
    try:
        url = "https://thispersondoesnotexist.com/"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=30)
        if response.status_code == 200:
            return response.content
        else:
            print(f"❌ Lỗi tải ảnh: HTTP {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Lỗi khi tải ảnh: {e}")
        return None

def upload_single_person(person_data, image_data, person_id):
    """Upload thông tin một người"""
    try:
        upload_url = "http://localhost:8080/upload_face"
        
        # Tạo file ảnh tạm thời
        temp_filename = f"temp_face_{person_id}.jpg"
        with open(temp_filename, 'wb') as f:
            f.write(image_data)
        
        # Dữ liệu form
        data = {
            'name': person_data['name'],
            'email': person_data['email'],
            'phone': person_data['phone'],
            'department': person_data['department'],
            'position': person_data['position'],
            'description': person_data['description']
        }
        
        # File ảnh
        files = {
            'image': (f"person_{person_id}.jpg", open(temp_filename, 'rb'), 'image/jpeg')
        }
        
        # Upload
        response = requests.post(upload_url, data=data, files=files)
        
        # Đóng file
        files['image'][1].close()
        
        # Xóa file tạm
        os.remove(temp_filename)
        
        if response.status_code == 200:
            result = response.json()
            if result.get('status') == 'success':
                return True, result.get('message', '')
            else:
                return False, result.get('message', 'Unknown error')
        else:
            return False, f"HTTP {response.status_code}: {response.text}"
            
    except Exception as e:
        return False, str(e)

def auto_bulk_upload(total_people=200):
    """Upload tự động 200 người"""
    print("🚀 AUTO BULK UPLOAD - 200 NGƯỜI")
    print("=" * 60)
    print(f"📊 Mục tiêu: Upload {total_people} ảnh từ thispersondoesnotexist.com")
    print(f"⏰ Bắt đầu: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Tạo thư mục logs trong thư mục hiện tại
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"auto_bulk_upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    success_count = 0
    failed_count = 0
    failed_people = []
    
    start_time = time.time()
    
    for i in range(1, total_people + 1):
        print(f"👤 [{i:3d}/{total_people}] Đang xử lý...", end=" ")
        
        # Tạo thông tin người dùng
        person_data = generate_random_person(i)
        
        # Tải ảnh
        image_data = download_image_from_thispersondoesnotexist()
        if image_data is None:
            print("❌ Không tải được ảnh")
            failed_count += 1
            failed_people.append({
                'id': i,
                'name': person_data['name'],
                'error': 'Không tải được ảnh'
            })
            continue
        
        # Upload
        success, message = upload_single_person(person_data, image_data, i)
        
        if success:
            print(f"✅ {person_data['name']}")
            success_count += 1
        else:
            print(f"❌ {person_data['name']} - {message}")
            failed_count += 1
            failed_people.append({
                'id': i,
                'name': person_data['name'],
                'error': message
            })
        
        # Ghi log
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"[{i:3d}] {person_data['name']} - {'SUCCESS' if success else 'FAILED'}: {message}\n")
        
        # Delay để tránh spam server
        time.sleep(0.3)
        
        # Hiển thị progress mỗi 10 người
        if i % 10 == 0:
            elapsed = time.time() - start_time
            avg_time = elapsed / i
            remaining = (total_people - i) * avg_time
            print(f"📈 Progress: {i}/{total_people} ({i/total_people*100:.1f}%) - "
                  f"Thành công: {success_count}, Thất bại: {failed_count}")
            print(f"⏱️  Thời gian ước tính còn lại: {remaining/60:.1f} phút")
            print()
    
    # Kết quả cuối cùng
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("📊 KẾT QUẢ CUỐI CÙNG")
    print("=" * 60)
    print(f"✅ Thành công: {success_count}/{total_people} ({success_count/total_people*100:.1f}%)")
    print(f"❌ Thất bại: {failed_count}/{total_people} ({failed_count/total_people*100:.1f}%)")
    print(f"⏱️  Tổng thời gian: {total_time/60:.1f} phút")
    print(f"📁 Log file: {log_file}")
    
    if failed_people:
        print(f"\n❌ DANH SÁCH THẤT BẠI ({len(failed_people)} người):")
        for person in failed_people[:10]:  # Chỉ hiển thị 10 người đầu
            print(f"  - {person['id']:3d}. {person['name']}: {person['error']}")
        if len(failed_people) > 10:
            print(f"  ... và {len(failed_people) - 10} người khác")
    
    # Lưu kết quả chi tiết
    result_file = os.path.join(log_dir, f"auto_bulk_upload_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    result_data = {
        'total_people': total_people,
        'success_count': success_count,
        'failed_count': failed_count,
        'success_rate': success_count/total_people*100,
        'total_time_minutes': total_time/60,
        'failed_people': failed_people,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    
    print(f"💾 Kết quả chi tiết: {result_file}")
    
    return success_count, failed_count

def test_recognition_after_upload():
    """Test nhận dạng sau khi upload"""
    print(f"\n🧪 TEST NHẬN DẠNG SAU KHI UPLOAD")
    print("=" * 50)
    
    try:
        # Test database info
        print("📊 Thông tin database...")
        response = requests.get("http://localhost:8080/api/v1/faces/database")
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Database: {result}")
        else:
            print(f"❌ Lỗi database: {response.status_code}")
        
        # Test recognition
        print("\n🎯 Test recognition...")
        response = requests.get("http://localhost:8080/api/v1/faces/recognize")
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Recognition: {result}")
        else:
            print(f"❌ Lỗi recognition: {response.status_code}")
        
        # Test tracking
        print("\n👥 Test tracking...")
        response = requests.get("http://localhost:8080/api/v1/faces/tracks")
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Tracking: {result}")
        else:
            print(f"❌ Lỗi tracking: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Lỗi khi test: {e}")

def main():
    """Main function"""
    print("🎯 AUTO BULK UPLOAD TEST SCRIPT")
    print("=" * 60)
    print("📝 Mô tả: Upload 200 ảnh từ thispersondoesnotexist.com")
    print("🎲 Thông tin: Tên, email, phone, department, position ngẫu nhiên")
    print("🔗 API: http://localhost:8080/upload_face")
    print()
    
    # Kiểm tra server
    try:
        response = requests.get("http://localhost:8080/status", timeout=5)
        if response.status_code == 200:
            print("✅ Server đang chạy")
        else:
            print("❌ Server không phản hồi đúng")
            return
    except Exception as e:
        print(f"❌ Không thể kết nối server: {e}")
        print("💡 Hãy chạy: python main.py")
        return
    
    # Bắt đầu upload tự động
    success_count, failed_count = auto_bulk_upload(200)
    
    # Test nhận dạng
    test_recognition_after_upload()
    
    print(f"\n🎉 HOÀN THÀNH!")
    print(f"📊 Kết quả: {success_count} thành công, {failed_count} thất bại")

if __name__ == "__main__":
    main()
