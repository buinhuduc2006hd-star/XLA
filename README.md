# XLA — Hệ thống đọc CCCD & GPLX (YOLOv8n-Pose + EasyOCR)

Ứng dụng nhận diện, nắn phẳng và trích xuất thông tin từ **Căn cước công dân (CCCD)** và **Giấy phép lái xe (GPLX)** Việt Nam. Hệ thống gồm Backend **FastAPI** và giao diện Desktop **Flet**, chạy hoàn toàn trên **CPU Windows**.

> Tài liệu này mô tả đúng pipeline **Pose-only hiện hành**. Pipeline cũ (YOLO Detection + Canny/Contour) đã được loại bỏ khỏi đường chạy chính và không còn trong mã nguồn production.

---

## 1. Giới thiệu dự án

| Mục | Nội dung |
|---|---|
| Đề tài | Trích xuất thông tin giấy tờ tùy thân Việt Nam bằng YOLOv8n-Pose, nắn phối cảnh và EasyOCR |
| Mục tiêu | Từ một ảnh chụp CCCD/GPLX bất kỳ → JSON gồm các trường văn bản đã làm sạch và kiểm tra hợp lệ |
| Đầu vào | Ảnh `.jpg/.jpeg/.png/.webp`, tối đa 15 MB, tối thiểu 10×10 px |
| Đầu ra | JSON `DocumentV2Response`: loại giấy tờ, 4 góc, thông tin xử lý, thời gian từng công đoạn, các trường `value / valid / needs_review`, `raw_ocr` |
| CCCD (8 trường) | `id_number`, `full_name`, `date_of_birth`, `gender`, `nationality`, `place_of_origin`, `residence`, `expiry_date` |
| GPLX (7 trường) | `license_number`, `full_name`, `date_of_birth`, `nationality`, `address`, `license_class`, `expiry` |
| Chế độ | `fast` (1 lượt, nhanh) và `accurate` (thử lại/fallback, chậm hơn, ưu tiên độ chính xác) |

### Giới hạn hiện tại

- Chỉ hỗ trợ mẫu CCCD gắn chip/mẫu cũ và GPLX dạng thẻ PET đã được dùng khi huấn luyện; mẫu khác chưa được đánh giá.
- Cần thấy đủ **bốn góc** của thẻ; ảnh cắt mất góc bị từ chối (HTTP 422).
- Độ chính xác OCR chưa tuyệt đối, đặc biệt **họ tên, quê quán, nơi thường trú, địa chỉ** (xem `reports/chapter4_actual_results.md` nếu đã được sinh ra). Trường có cờ `needs_review=true` cần người dùng kiểm tra lại.
- Tốc độ trên CPU: khoảng 15–35 giây/ảnh ở `fast`, 30–85 giây/ảnh ở `accurate` (đo trên CPU Intel 12th Gen, 16 luồng).
- Backend chỉ xử lý **một yêu cầu suy luận tại một thời điểm** (`MAX_CONCURRENT_INFERENCE=1`) để tránh tràn RAM.
- Checkpoint `best.pt` **không nằm trong Git** (bị `.gitignore` chặn) — xem mục 6.

---

## 2. Kiến trúc hệ thống

```text
Ảnh đầu vào
   │
   ▼
YOLOv8n-Pose (1 lần suy luận: loại giấy tờ + bbox + 4 keypoint góc thẻ)
   │   services/document_pose_detector.py  (kiểm tra hình học 4 góc)
   ▼
Perspective Transform (OpenCV) → ảnh chuẩn 856×540
   │   services/document_rectifier.py
   ▼
Orientation Correction (0°/90°/180°/270° dựa trên dải tiêu đề)
   │   services/document_orientation.py
   ▼
Trích xuất ROI: Static ROI đã hiệu chuẩn + Dynamic Layout-Aware (neo theo nhãn/hình học dòng chữ)
   │   services/calibrated_rois.py
   ▼
EasyOCR (vi + en) với nhiều biến thể tiền xử lý
   │   services/adaptive_extractor.py  (Adaptive Extraction, chọn candidate, Fallback)
   ▼
Field Cleaner + Validator (bỏ nhãn song ngữ, kiểm tra ngày/số/địa chỉ, cờ needs_review)
   │   services/field_cleaner.py
   ▼
JSON (FastAPI, POST /api/v2/upload)  ──►  Flet Desktop hiển thị / chỉnh sửa / sao chép JSON
```

| Thành phần | Vai trò |
|---|---|
| **YOLOv8n-Pose** | Phát hiện CCCD/GPLX và dự đoán trực tiếp 4 góc (TL, TR, BR, BL); không dùng YOLO Detection riêng |
| **OpenCV Perspective Transform** | Nắn phẳng thẻ về 856×540 từ 4 keypoint |
| **Document Orientation** | Xoay về chiều đọc chuẩn |
| **Static ROI** | Vùng cắt cố định theo tỷ lệ cho từng trường trên ảnh đã nắn phẳng |
| **Dynamic Layout-Aware** | Quét khối thông tin, neo theo nhãn và gom dòng theo hình học để tách các trường liền kề |
| **EasyOCR** | Nhận dạng văn bản tiếng Việt/Anh trên CPU |
| **Adaptive Extraction & Fallback** | Chọn kết quả tốt nhất giữa Static/Dynamic, thử lại ở `accurate` |
| **Field Cleaner / Validator** | Làm sạch nhãn và nhiễu OCR, kiểm tra hợp lệ, đặt `needs_review` |
| **FastAPI** | `/health`, `/docs`, `/api/v2/upload`; kiểm tra file, `InferencePool` giới hạn đồng thời |
| **Flet** | Giao diện Windows: chọn ảnh, Auto/CCCD/GPLX, Fast/Accurate, sửa trường, sao chép JSON |

---

## 3. Cấu trúc thư mục

```text
XLA/
├── README.md                       # Tài liệu này
├── requirements.txt                # Dependency dùng chung (bản sao: requirement.txt)
├── requirement.txt                 # Bản sao requirements.txt theo tên giảng viên yêu cầu
├── verify_xla.py                   # Công cụ kiểm tra bàn giao (xem mục 10)
├── XLA_HANDOVER_TEST_REPORT.md     # Báo cáo nghiệm thu bàn giao
├── AGENTS.md / XLA_COORDINATION.md # Quy tắc và nhật ký điều phối phát triển
├── CCCD_Reader.spec                # Cấu hình PyInstaller (tùy chọn, đóng gói .exe)
├── cccd-reader-api-main/           # BACKEND FastAPI
│   ├── main.py                     # Ứng dụng FastAPI, /api/v2/upload
│   ├── schemas.py                  # Pydantic: DocumentV2Response, ErrorResponse
│   ├── services/                   # Toàn bộ logic xử lý (pose, rectify, orientation, ROI, OCR, cleaner)
│   ├── models/document_pose/       # best.pt (đặt tay, không có trong Git) và model_meta.json
│   ├── datasets/                   # card_pose.yaml, tập dữ liệu Pose, ground truth (xem lưu ý riêng tư)
│   ├── scripts/                    # Script huấn luyện/đánh giá (scripts/pose) và chẩn đoán
│   ├── tests/                      # Unit test + test tích hợp (unittest)
│   └── uploads/                    # Thư mục tạm khi chạy (bị .gitignore)
├── cccd-reader-fe-main/            # FRONTEND Flet
│   ├── main.py                     # Giao diện Desktop
│   ├── test_frontend.py            # Test giao diện và tích hợp với Backend
│   └── pyproject.toml              # Cấu hình Flet
├── scripts/                        # Script tiện ích ở gốc repo
├── notebooks/                      # Notebook huấn luyện Colab
└── reports/                        # Báo cáo thực nghiệm và bằng chứng (reports/evidence)
```

Các thư mục `.venv`, `build`, `dist`, `runs`, `debug_output` là sản phẩm sinh ra khi làm việc, không bắt buộc để chạy.

---

## 4. Yêu cầu hệ thống

| Hạng mục | Yêu cầu |
|---|---|
| Hệ điều hành | Windows 10/11 64-bit |
| Python | **3.12** (đã kiểm thử 3.12.10) |
| RAM | Tối thiểu 8 GB (đề xuất 16 GB) |
| CPU | Suy luận CPU, không cần GPU. CPU đa nhân giúp nhanh hơn |
| Ổ đĩa | ~5 GB trống (PyTorch CPU + thư viện ≈ 2.5–3 GB, mô hình EasyOCR ≈ 100 MB) |
| Mạng | Cần khi cài thư viện và khi EasyOCR tải mô hình lần đầu |
| Checkpoint | `best.pt` (YOLOv8n-Pose, 2 lớp `cccd`/`gplx`, `kpt_shape=[4,3]`, ≈ 6,1 MB) |
| EasyOCR | `craft_mlt_25k.pth` và `latin_g2.pth` trong `%USERPROFILE%\.EasyOCR\model` |

**Mô hình EasyOCR.** Ở lần chạy đầu EasyOCR tự tải mô hình vào `%USERPROFILE%\.EasyOCR`. Nếu máy không có Internet hoặc không có quyền ghi vào thư mục này, hãy sao chép sẵn hai file `.pth` ở trên vào `<thư mục>\model` rồi trỏ tới thư mục đó:

```powershell
$env:EASYOCR_MODULE_PATH = "D:\easyocr_cache"   # thư mục chứa model\craft_mlt_25k.pth và model\latin_g2.pth
```

---

## 5. Hướng dẫn cài đặt

```powershell
git clone https://github.com/buinhuduc2006hd-star/XLA.git
cd XLA

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

- `requirements.txt` đã chứa `--extra-index-url https://download.pytorch.org/whl/cpu` để cài `torch`/`torchvision` bản CPU (`+cpu`) trên Windows; không cần lệnh riêng.
- Nếu `pip check` báo `No broken requirements found.` là môi trường hợp lệ.
- Nếu `py -3.12` không tồn tại, cài Python 3.12 64-bit từ python.org (tích chọn *Add py launcher*).

---

## 6. Cấu hình checkpoint

Mã nguồn tìm `best.pt` theo thứ tự (xem `services/document_pose_detector.py` và `main.py`):

1. Biến môi trường `POSE_MODEL_PATH`.
2. `cccd-reader-api-main\models\document_pose\best.pt` (**đường dẫn mặc định**).

```powershell
# Cách 1: đặt file vào đường dẫn mặc định
Copy-Item "D:\duong\dan\best.pt" "cccd-reader-api-main\models\document_pose\best.pt"

# Cách 2: trỏ biến môi trường
$env:POSE_MODEL_PATH = "D:\duong\dan\best.pt"
```

Checkpoint mà tài liệu này được kiểm chứng: `task=pose`, lớp `{0: cccd, 1: gplx}`, `kpt_shape=[4,3]`, 6 400 600 byte, SHA256 `38682f68146e6734b0f147f2a93728dd8aea6eeb41a2f0c621358f7e6b8fc594` (tham chiếu trong `models/document_pose/model_meta.json`). Kiểm tra: `Get-FileHash cccd-reader-api-main\models\document_pose\best.pt -Algorithm SHA256`.

**Nếu chưa có checkpoint:** file này do nhóm tác giả huấn luyện (Colab, notebook trong `notebooks/`) và **không được đưa lên GitHub**. Hãy xin file từ tác giả hoặc huấn luyện lại bằng `cccd-reader-api-main/scripts/pose/train_pose.py` trên dữ liệu được phép sử dụng. **Không** thay bằng `yolov8n-pose.pt` pretrained: mô hình đó không có lớp `cccd/gplx` và không dự đoán 4 góc thẻ, hệ thống sẽ không chạy đúng. Khi thiếu checkpoint, Backend vẫn khởi động nhưng `/api/v2/upload` trả **HTTP 503 `POSE_MODEL_NOT_FOUND`**.

---

## 7. Khởi chạy Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir cccd-reader-api-main --host 127.0.0.1 --port 8000
```

Chỉ dùng **một worker** (không thêm `--workers`), vì cơ chế giới hạn suy luận nằm trong một tiến trình.

- Kiểm tra sức khỏe: <http://127.0.0.1:8000/health> → `{"status":"ok", ...}`
- Tài liệu API (Swagger): <http://127.0.0.1:8000/docs>
- Lần khởi động đầu mất vài chục giây vì nạp YOLOv8-Pose và EasyOCR.

Gọi thử bằng PowerShell:

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/api/v2/upload -F "file=@anh_cccd.jpg" -F "mode=fast" -F "document_type=auto"
```

Biến môi trường tùy chọn:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `POSE_MODEL_PATH` | `cccd-reader-api-main\models\document_pose\best.pt` | Đường dẫn checkpoint |
| `MAX_CONCURRENT_INFERENCE` | `1` | Số suy luận đồng thời |
| `DISABLE_MODEL_PRELOAD` | (không đặt) | Đặt bất kỳ giá trị nào để không nạp mô hình lúc khởi động (dùng cho test) |
| `EASYOCR_MODULE_PATH` | `%USERPROFILE%\.EasyOCR` | Thư mục cache mô hình EasyOCR |
| `CCCD_API_URL` | `http://127.0.0.1:8000/api/v2/upload` | (Frontend) địa chỉ API |
| `CCCD_API_TIMEOUT` | `180.0` | (Frontend) thời gian chờ giây |

---

## 8. Khởi chạy Frontend

Mở cửa sổ PowerShell thứ hai (Backend vẫn chạy ở cửa sổ đầu):

```powershell
.\.venv\Scripts\python.exe cccd-reader-fe-main/main.py
```

Trỏ Frontend tới Backend ở máy khác: đặt `$env:CCCD_API_URL = "http://<ip>:8000/api/v2/upload"` trước khi chạy, hoặc sửa ô **API Endpoint URL** trên giao diện.

---

## 9. Hướng dẫn sử dụng

1. Bấm **Chọn ảnh** và chọn ảnh CCCD/GPLX (có nút **Chụp ảnh** nếu thiết bị hỗ trợ camera).
2. Chọn **Loại giấy tờ**: `Auto Detect` (tự phát hiện) hoặc chỉ định `CCCD`/`GPLX`. Nếu chọn sai loại, API trả lỗi `DOCUMENT_TYPE_MISMATCH` (422).
3. Chọn **Chế độ**: `Fast` (nhanh) hoặc `Accurate` (chính xác hơn, chậm hơn).
4. Bấm gửi và chờ kết quả (CPU: từ vài chục giây).
5. Đọc kết quả ở dạng biểu mẫu: biểu tượng xanh = hợp lệ, cam = nghi ngờ/sai định dạng.
6. **Kiểm tra trường nghi ngờ** (`needs_review`) và đối chiếu với ảnh gốc.
7. **Chỉnh sửa** trực tiếp từng ô; ô đã sửa được gắn nhãn `[Đã sửa]`.
8. Bấm **Sao chép JSON** để đưa toàn bộ dữ liệu vào Clipboard.
9. Lỗi mạng/Server: dùng nút **Thử lại**; **Xoá ảnh** để làm mới.

---

## 10. Hướng dẫn kiểm thử

### 10.1. Công cụ kiểm tra tổng hợp `verify_xla.py`

```powershell
.\.venv\Scripts\python.exe verify_xla.py                 # kiểm tra tĩnh nhanh: Python, import, checkpoint, thư mục, cú pháp
.\.venv\Scripts\python.exe verify_xla.py --full          # + unit, integration, khởi động Backend tạm thời, kiểm thử API lỗi, E2E (fast)
.\.venv\Scripts\python.exe verify_xla.py --full --e2e-accurate --gui-smoke --json-out reports/evidence/verify_xla.json
```

Script in bảng `PASS/FAIL/SKIP/BLOCKED/WARN` và trạng thái `READY / PARTIAL / BLOCKED / NOT READY`. Ảnh E2E lấy từ `cccd-reader-api-main/datasets/document_pose/images/test` nếu có; thiếu ảnh hoặc checkpoint thì E2E ghi `BLOCKED`, không báo PASS giả. Script **không in nội dung trường OCR**.

### 10.2. Chạy từng bộ test

Chạy trong thư mục Backend (các test dùng import tương đối theo gốc Backend):

```powershell
Set-Location cccd-reader-api-main
..\.venv\Scripts\python.exe -m unittest tests.test_field_cleaner          # Field Cleaner / validator (offline)
..\.venv\Scripts\python.exe -m unittest tests.test_cccd_extractor         # CCCD extractor (offline)
..\.venv\Scripts\python.exe -m unittest tests.test_document_rectifier     # Perspective Transform (offline)
..\.venv\Scripts\python.exe -m unittest tests.test_document_orientation   # Orientation
..\.venv\Scripts\python.exe -m unittest tests.test_pose_pipeline          # Pose pipeline + API (mock model)
..\.venv\Scripts\python.exe -m unittest tests.test_roboflow_compatibility # Quy ước 4 keypoint
..\.venv\Scripts\python.exe -m unittest tests.test_concurrency            # Concurrency
..\.venv\Scripts\python.exe -m unittest tests.test_integration_v2         # Tích hợp mô hình thật
Set-Location ..
```

| Nhóm | Lệnh | Cần checkpoint | Cần Backend chạy | Ghi chú |
|---|---|---|---|---|
| Unit offline | `test_field_cleaner`, `test_cccd_extractor`, `test_document_rectifier`, `test_roboflow_compatibility`, `test_concurrency` | Không | Không | Chạy được ngay sau khi cài thư viện |
| Orientation / Pose pipeline | `test_document_orientation`, `test_pose_pipeline` | Không (dùng mô hình giả) | Không | Cần EasyOCR nạp được (xem mục 11) |
| Frontend | `.\.venv\Scripts\python.exe cccd-reader-fe-main/test_frontend.py` | Không (một ca tích hợp có thể bị skip) | Không (dùng TestClient) | Phủ giao diện, sao chép JSON, thông báo lỗi |
| Backend API integration | `test_integration_v2` | **Có** + ảnh mẫu | Không (TestClient) | Tự `skip` nếu thiếu ảnh mẫu |
| End-to-End HTTP | `.\.venv\Scripts\python.exe cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | **Có** + ảnh mẫu | Không (TestClient) | Gọi `/health` và `/api/v2/upload` CCCD & GPLX |
| E2E đầy đủ | `verify_xla.py --full` | **Có** + ảnh mẫu | Tự khởi động | Gồm lỗi API 400/413 |

Đánh giá mô hình Pose (cần checkpoint và dữ liệu test; có thể chạy trực tiếp từ thư mục gốc):

```powershell
.\.venv\Scripts\python.exe cccd-reader-api-main/scripts/pose/evaluate_pose.py --split test --device cpu
```

> **Quyền riêng tư:** ảnh CCCD/GPLX và `ground_truth_*.json` chứa dữ liệu cá nhân thật. Không công khai chúng; khi chia sẻ kết quả hãy che thông tin định danh.

---

## 11. Troubleshooting

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| `POSE_MODEL_NOT_FOUND` (HTTP 503) / log "checkpoint not found" | Chưa có `best.pt`. Làm theo mục 6 (đặt đúng đường dẫn hoặc `POSE_MODEL_PATH`). Chạy `verify_xla.py` để kiểm tra |
| `ModuleNotFoundError: torch/ultralytics/...` | Chưa kích hoạt đúng venv hoặc chưa cài. Dùng `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Nhớ gọi Python của `.venv` |
| `torch` cài bản CUDA/quá nặng | Cài lại: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` (đã có `--extra-index-url` CPU) |
| EasyOCR: `PermissionError ... .EasyOCR\model` hoặc không tải được model | Cấp quyền ghi vào `%USERPROFILE%\.EasyOCR`, hoặc đặt `EASYOCR_MODULE_PATH` tới thư mục có sẵn `model\craft_mlt_25k.pth`, `model\latin_g2.pth`; kiểm tra kết nối Internet lần đầu |
| Flet không khởi động / cửa sổ không hiện | Chạy bằng Python của `.venv`; đảm bảo `flet-desktop==1.1.2` đã cài (`pip check`); thử lại sau khi đóng tiến trình `flet` cũ |
| Frontend báo "mất kết nối" | Backend chưa chạy hoặc sai `CCCD_API_URL`/cổng. Mở <http://127.0.0.1:8000/health> để kiểm tra |
| Thiếu thư viện khi chạy script | `pip install -r requirements.txt`, rồi `pip check` |
| HTTP 400 | Đuôi file không hỗ trợ, file rỗng/hỏng (magic bytes sai), ảnh quá nhỏ, tham số `mode`/`document_type` sai |
| HTTP 413 | File lớn hơn 15 MB — giảm kích thước ảnh |
| HTTP 422 | Không phát hiện giấy tờ (`NO_DOCUMENT_DETECTED`), sai loại (`DOCUMENT_TYPE_MISMATCH`) hoặc bốn góc không hợp lệ (`KEYPOINT_VALIDATION_FAILED`) |
| HTTP 503 | Thiếu checkpoint hoặc Backend đang quá tải/đang tắt |
| Timeout | CPU xử lý chậm (đặc biệt `accurate` ≈ 30–85 s/ảnh). Tăng `CCCD_API_TIMEOUT`, dùng `fast`, đóng ứng dụng nặng khác |
| Ảnh không đủ bốn góc thẻ | Chụp lại, để thẻ nằm trọn trong khung, không bị che/cắt góc, nền tương phản, đủ sáng |

---

## 12. Đóng gói `.exe` (tùy chọn)

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
Set-Location cccd-reader-fe-main
..\.venv\Scripts\flet.exe pack main.py -n "CCCD_Reader" -D --distpath "..\dist" -y
```

Bản `.exe` chỉ là **Frontend**; Backend vẫn cần được chạy riêng như mục 7.
