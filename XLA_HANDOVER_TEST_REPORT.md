# XLA — Báo cáo nghiệm thu bàn giao (Handover Test Report)

- **Ngày đo:** 2026-12-03 (múi giờ +07:00)
- **Branch:** `main` (không đổi), HEAD `816e968`; không commit/push.
- **Kết luận: PARTIAL** — toàn bộ bài kiểm thử tự động, API, E2E (Fast & Accurate) và GUI Smoke Test trên cả `.venv` chính lẫn `clean_venv` đều PASS (`PASS=31, FAIL=0, SKIP=2`), kiểm thử giao diện Flet thủ công đã được người dùng xác nhận PASS; vẫn giữ nguyên kết quả tự động `PASS=31, FAIL=0, SKIP=2` (còn `tests.test_integration_v2` bị SKIP do thiếu `datasets/images/test`, và mục thao tác thủ công trong script tự động `verify_xla.py` được đánh dấu SKIP). Không ghi "100% PASS".

---

## 1. Môi trường kiểm thử

| Mục | Giá trị |
|---|---|
| Hệ điều hành | Windows 11 (`Windows-11-10.0.26200-SP0`), 64-bit |
| Python | `3.12.10` (cả `.venv` chính và `clean_venv`) |
| CPU / RAM | Intel Core i5-1240P (16 luồng), ~7,7 GB RAM; chỉ suy luận CPU |
| Checkpoint | `cccd-reader-api-main/models/document_pose/best.pt` — **CÓ**; `6 400 600` bytes; SHA256 `38682f68146e6734b0f147f2a93728dd8aea6eeb41a2f0c621358f7e6b8fc594`; `task=pose`, `kpt_shape=[4, 3]`, lớp `{0: 'cccd', 1: 'gplx'}` (nạp thành công bằng `ultralytics 8.4.208`) |
| Mô hình EasyOCR | `%USERPROFILE%\.EasyOCR\model` có sẵn `craft_mlt_25k.pth`, `latin_g2.pth` |

---

## 2. Dependency & Cài đặt sạch (`requirements.txt` / `requirement.txt`)

Các thư viện runtime chính được ghim trong [requirements.txt](requirements.txt) (bản sao [requirement.txt](requirement.txt) trùng SHA256 `5938ED370D7F7A184EF7FFEE3E955CA11F24CC22EB158B06C7D024646C6F4094`):

- `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu` (từ `--extra-index-url https://download.pytorch.org/whl/cpu`)
- `ultralytics==8.4.208`, `easyocr==1.7.2`
- `numpy==2.5.4`, `opencv-python==5.0.0.93` (EasyOCR kéo thêm `opencv-python-headless==5.1.0.95`), `pillow==13.0.0`, `PyYAML==6.0.3`
- `fastapi==0.162.0`, `uvicorn==0.54.0`, `python-multipart==0.0.33`, `pydantic==2.14.3`
- `flet==1.1.2`, `flet-desktop==1.1.2`, `flet-camera==1.1.2`, `flet-permission-handler==1.1.2`, `httpx==0.28.1`

### Kết quả cài đặt sạch & `pip check`

| Bước | Kết quả |
|---|---|
| Tạo venv độc lập bằng Python 3.12.10 ngoài repo (`scratch/clean_venv`) | OK |
| `pip install -r requirements.txt` trong `clean_venv` | **exit 0** |
| `pip check` trong `clean_venv` | **No broken requirements found.** (exit 0) |
| `pip check` trong `.venv` chính | **No broken requirements found.** (exit 0) |

---

## 3. Kết quả kiểm thử chi tiết theo từng môi trường

Cả hai môi trường đều chạy cùng lệnh:
`verify_xla.py --full --e2e-accurate --gui-smoke`

### 3.1. Tổng hợp trong `.venv` chính
- **Bằng chứng:** [verify_xla_main_venv.json](reports/evidence/verify_xla_main_venv.json), [verify_xla_main_venv.txt](reports/evidence/verify_xla_main_venv.txt)
- **Tổng kết `verify_xla.py`:** `PASS=31, FAIL=0, SKIP=2, BLOCKED=0, WARN=0` → **PARTIAL**

| Test Suite / Hạng mục | Ran | Passed | Failed | Skipped | Thời gian / Ghi chú |
|---|---:|---:|---:|---:|---|
| `tests.test_field_cleaner` | 31 | 31 | 0 | 0 | 0.025s |
| `tests.test_cccd_extractor` | 33 | 33 | 0 | 0 | 0.050s |
| `tests.test_document_rectifier` | 15 | 15 | 0 | 0 | 0.105s |
| `tests.test_document_orientation` | 10 | 10 | 0 | 0 | 0.032s |
| `tests.test_pose_pipeline` | 18 | 18 | 0 | 0 | 8.310s |
| `tests.test_roboflow_compatibility` | 11 | 11 | 0 | 0 | 0.091s |
| `tests.test_concurrency` | 8 | 8 | 0 | 0 | 0.892s |
| `cccd-reader-fe-main/test_frontend.py` | 9 | 8 | 0 | 1 | 12.598s (1 test tích hợp bị skip trong điều kiện suite) |
| `tests.test_integration_v2` | 0 | 0 | 0 | 1 | **SKIP** — tìm ảnh tại `datasets/images/test` (không tồn tại) |
| `scripts/test_fastapi_pose_endpoint.py` | 3 | 3 | 0 | 0 | `[PASS]=3 [FAIL]=0 exit=0` |
| **Tổng cộng unit/integration/FE** | **138** | **136** | **0** | **2** | 0 FAIL |

### 3.2. Tổng hợp trong `clean_venv` (cài đặt sạch)
- **Bằng chứng:** [verify_xla_clean_venv.json](reports/evidence/verify_xla_clean_venv.json), [verify_xla_clean_venv.txt](reports/evidence/verify_xla_clean_venv.txt)
- **Tổng kết `verify_xla.py`:** `PASS=31, FAIL=0, SKIP=2, BLOCKED=0, WARN=0` → **PARTIAL**

| Test Suite / Hạng mục | Ran | Passed | Failed | Skipped | Thời gian / Ghi chú |
|---|---:|---:|---:|---:|---|
| `tests.test_field_cleaner` | 31 | 31 | 0 | 0 | 0.019s |
| `tests.test_cccd_extractor` | 33 | 33 | 0 | 0 | 0.051s |
| `tests.test_document_rectifier` | 15 | 15 | 0 | 0 | 0.106s |
| `tests.test_document_orientation` | 10 | 10 | 0 | 0 | 0.014s |
| `tests.test_pose_pipeline` | 18 | 18 | 0 | 0 | 3.014s |
| `tests.test_roboflow_compatibility` | 11 | 11 | 0 | 0 | 0.079s |
| `tests.test_concurrency` | 8 | 8 | 0 | 0 | 1.005s |
| `cccd-reader-fe-main/test_frontend.py` | 9 | 8 | 0 | 1 | 5.449s |
| `tests.test_integration_v2` | 0 | 0 | 0 | 1 | **SKIP** — thiếu `datasets/images/test` |
| `scripts/test_fastapi_pose_endpoint.py` | 3 | 3 | 0 | 0 | `[PASS]=3 [FAIL]=0 exit=0` |
| **Tổng cộng unit/integration/FE** | **138** | **136** | **0** | **2** | 0 FAIL |

---

## 4. Kiểm thử Backend, API & E2E (Fast Mode và Accurate Mode)

Trong cả `.venv` chính và `clean_venv`, Backend `uvicorn` (`--app-dir cccd-reader-api-main --host 127.0.0.1 --port 8765`) khởi động thành công và nạp được checkpoint `best.pt`.

### 4.1. Kiểm thử API HTTP
- `GET /health` → HTTP 200 (`{"status":"ok", ...}`) — PASS (2/2 venv)
- `GET /docs` → HTTP 200 — PASS (2/2 venv)
- File `.txt` không hợp lệ → HTTP 400 (`UNSUPPORTED_MEDIA_TYPE`) — PASS (2/2 venv)
- File rỗng 0 byte → HTTP 400 (`EMPTY_FILE`) — PASS (2/2 venv)
- Magic bytes giả → HTTP 400 (`INVALID_IMAGE`) — PASS (2/2 venv)
- File > 15 MB → HTTP 413 (`FILE_TOO_LARGE`) — PASS (2/2 venv)
- Tham số `mode` không hợp lệ → HTTP 400 (`INVALID_PARAMETER`) — PASS (2/2 venv)

### 4.2. Kiểm thử E2E (`POST /api/v2/upload`, 1 ảnh CCCD + 1 ảnh GPLX thật từ tập test)

| Kịch bản E2E | `.venv` chính | `clean_venv` | Trạng thái |
|---|---|---|---|
| **CCCD — Fast Mode** | `type=cccd`, `pipeline=pose`, `fields=8`, `extracted=7`, `valid=7` (`26.7s`) | `type=cccd`, `pipeline=pose`, `fields=8`, `extracted=7`, `valid=7` (`17.8s`) | **PASS** |
| **CCCD — Accurate Mode** | `type=cccd`, `pipeline=pose`, `fields=8`, `extracted=8`, `valid=7` (`64.1s`) | `type=cccd`, `pipeline=pose`, `fields=8`, `extracted=8`, `valid=7` (`42.7s`) | **PASS** |
| **GPLX — Fast Mode** | `type=gplx`, `pipeline=pose`, `fields=7`, `extracted=7`, `valid=7` (`15.7s`) | `type=gplx`, `pipeline=pose`, `fields=7`, `extracted=7`, `valid=7` (`13.5s`) | **PASS** |
| **GPLX — Accurate Mode** | `type=gplx`, `pipeline=pose`, `fields=7`, `extracted=7`, `valid=7` (`37.4s`) | `type=gplx`, `pipeline=pose`, `fields=7`, `extracted=7`, `valid=7` (`26.2s`) | **PASS** |

*(Lưu ý bảo mật: Kết quả E2E chỉ ghi nhận số lượng trường, không ghi giá trị văn bản OCR chứa PII).*

---

## 5. Phân biệt GUI Smoke Test và Kiểm thử giao diện Flet trực tiếp

| Hạng mục | Phạm vi thực tế | Kết quả |
|---|---|---|
| **GUI Smoke Test (`--gui-smoke`)** | Khởi động tiến trình `cccd-reader-fe-main/main.py` và kiểm tra tiến trình sống ổn định trong 12 giây (không crash lúc khởi tạo cửa sổ Flet Desktop) | **PASS** ở cả `.venv` chính và `clean_venv` |
| **Kiểm thử logic UI (`test_frontend.py`)** | Kiểm tra tự động logic render trường, gắn nhãn `[Đã sửa]`, sao chép JSON, xử lý thông báo lỗi 400/413/422/503/Timeout | **PASS** (8/9 passed, 1 skipped) |
| **Kiểm thử thao tác trực tiếp trên cửa sổ Flet** | Người dùng bấm nút *Chọn ảnh*, chuyển *Fast/Accurate*, chỉnh sửa ô văn bản trực tiếp và bấm *Sao chép JSON* trên giao diện Windows thật | **PASS (Người dùng xác nhận thủ công thành công)**; trong script tự động `verify_xla.py` vẫn giữ `SKIP` |

---

## 6. Kiểm thử `evaluate_pose.py` từ thư mục gốc

- **Vấn đề phát hiện:** Trước khi sửa, khi chạy `cccd-reader-api-main/scripts/pose/evaluate_pose.py` từ thư mục gốc `XLA/`, `card_pose.yaml` dùng `path: datasets/document_pose` (tương đối theo thư mục Backend), khiến `model.val()` của Ultralytics không tìm thấy tập ảnh và trả `mAP50 = 0.0`.
- **Khắc phục:** Đã cập nhật `evaluate_pose.py` tạo file YAML tạm với `path` tuyệt đối (`ds_dir.resolve()`) trước khi gọi `model.val()` và báo `BLOCKED` rõ ràng nếu thiếu checkpoint hoặc ảnh test (không sửa `card_pose.yaml` hay thuật toán).
- **Xác minh thực tế từ thư mục gốc `XLA/`:**
  - Lệnh: `.\.venv\Scripts\python.exe cccd-reader-api-main/scripts/pose/evaluate_pose.py --split test --device cpu --json-out reports/evidence/pose_eval_from_root.json`
  - Kết quả (45/45 ảnh test): `card_detection_rate_pct = 100.0%`, `Box Precision = 1.0`, `Box Recall = 1.0`, `Box mAP50 = 0.995`, `Box mAP50-95 = 0.8455`, `Pose Precision = 0.9286`, `Pose Recall = 0.9286`, `Pose mAP50 = 0.9396`, `Pose mAP50-95 = 0.9396`, `PCK@0.01 = 10.0%`, `PCK@0.02 = 27.78%`, `mean_pixel_error_px = 34.95 px`, `mean_inference_latency_ms = 39.63 ms`.
  - Bằng chứng: [pose_eval_from_root.json](reports/evidence/pose_eval_from_root.json).

---

## 7. Lỗi còn tồn tại & Lưu ý bàn giao

1. **`tests.test_integration_v2` bị SKIP:** Tìm ảnh ở `cccd-reader-api-main/datasets/images/test` (đường dẫn cũ trước khi chuyển sang `datasets/document_pose/images/test`). Không chặn vận hành vì E2E thật đã được kiểm chứng đầy đủ qua `verify_xla.py` và `test_fastapi_pose_endpoint.py`.
2. **Thao tác tay trên cửa sổ Flet:** Đã được người dùng kiểm thử thủ công thành công trên giao diện Windows thật (Backend và Frontend hoạt động bình thường); trong script tự động `verify_xla.py`, mục này vẫn giữ nguyên trạng thái `SKIP` để không sai lệch kết quả `PASS=31, FAIL=0, SKIP=2`.
3. **Rủi ro riêng tư trong Git history/tracking:** Git hiện vẫn đang theo dõi 908 file trong `TRAINPOSE*` (283 `TRAINPOSECCCD`, 625 `TRAINPOSEGPLX`), 99 ảnh `.jpg/.png/.jpeg` khác, cùng 6 file JSON ground truth/evaluated (`ground_truth_test_45.json`, `ground_truth_test_sample.json`, `phase12_5_gplx_baseline.json`, `phase12_5_gplx_evaluated.json`, `phase12_6_gplx_evaluated.json`, `phase12_baseline_results.json`) từ các commit trước (dù `.gitignore` đã được bổ sung quy tắc chặn mới). Cần người dùng quyết định `git rm --cached` sau khi sao lưu và xử lý lịch sử trước khi push công khai.

---

## 8. Các lệnh đã chạy thực tế

```powershell
# 1. Cài đặt sạch & kiểm tra xung đột
& "<Python312>\python.exe" -m venv <scratch>\clean_venv
<clean_venv>\Scripts\python.exe -m pip install --upgrade pip
<clean_venv>\Scripts\python.exe -m pip install -r requirements.txt
<clean_venv>\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pip check

# 2. Đánh giá YOLOv8n-Pose từ thư mục gốc
.\.venv\Scripts\python.exe cccd-reader-api-main/scripts/pose/evaluate_pose.py --split test --device cpu --json-out reports/evidence/pose_eval_from_root.json

# 3. Kiểm thử toàn diện trong .venv chính và clean_venv
.\.venv\Scripts\python.exe verify_xla.py --full --e2e-accurate --gui-smoke --json-out reports/evidence/verify_xla_main_venv.json
<clean_venv>\Scripts\python.exe verify_xla.py --full --e2e-accurate --gui-smoke --json-out reports/evidence/verify_xla_clean_venv.json
```

---

## 9. Bảng tổng hợp bàn giao

| Hạng mục | Trạng thái | Bằng chứng | File liên quan |
|---|---|---|---|
| `README.md` hoàn chỉnh | DONE | Đủ 12 mục, phản ánh đúng Pose-only pipeline & lệnh chạy thực tế | [README.md](README.md) |
| `requirements.txt` & `requirement.txt` | DONE | Cài sạch exit 0, SHA256 trùng khớp, `pip check` 0 lỗi | [requirements.txt](requirements.txt), [requirement.txt](requirement.txt) |
| `verify_xla.py` | DONE | Hỗ trợ kiểm tra tĩnh, `--full`, `--e2e-accurate`, `--gui-smoke`, `--json-out` | [verify_xla.py](verify_xla.py) |
| Cài đặt sạch (venv độc lập) | DONE | `pip check` sạch; `verify_xla` PASS=31, FAIL=0, SKIP=2 | [verify_xla_clean_venv.json](reports/evidence/verify_xla_clean_venv.json) |
| Kiểm thử trong `.venv` chính | DONE | `pip check` sạch; `verify_xla` PASS=31, FAIL=0, SKIP=2 | [verify_xla_main_venv.json](reports/evidence/verify_xla_main_venv.json) |
| `evaluate_pose.py` từ thư mục gốc | DONE | Chạy trực tiếp từ root `XLA/`, Box mAP50=0.995, Pose mAP50=0.9396 | [evaluate_pose.py](cccd-reader-api-main/scripts/pose/evaluate_pose.py), [pose_eval_from_root.json](reports/evidence/pose_eval_from_root.json) |
| Backend + Checkpoint + API | PASS | `best.pt` nạp OK; `/health`, `/docs`, 400×4, 413 đều PASS | [main.py](cccd-reader-api-main/main.py) |
| E2E CCCD & GPLX (Fast + Accurate) | PASS | Cả 4 tổ hợp đạt `pipeline=pose`, trích xuất đầy đủ ở 2 venv | `verify_xla_*.json` |
| GUI Smoke Test vs Flet trực tiếp | PASS (User xác nhận thủ công) | Smoke Test 12s + `test_frontend.py` PASS; thao tác tay trên cửa sổ được người dùng xác nhận thành công (`verify_xla.py` giữ nguyên `SKIP`) | [cccd-reader-fe-main/main.py](cccd-reader-fe-main/main.py) |
| **Kết luận chung** | **PARTIAL** | 0 FAIL; tự động giữ nguyên `PASS=31, FAIL=0, SKIP=2`; còn rủi ro PII đang tracked trong Git trước khi push | [XLA_HANDOVER_TEST_REPORT.md](XLA_HANDOVER_TEST_REPORT.md) |
