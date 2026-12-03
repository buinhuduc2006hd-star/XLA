# XLA — Báo cáo chuẩn bị bàn giao mã nguồn an toàn (Secure Handover Report)

- **Ngày lập:** 2026-12-03 (múi giờ +07:00)
- **Repository gốc:** `C:\Users\bui nhu duc\XLA` (branch `main`, HEAD `816e968` — **không commit, không push, không force-push, không sửa dữ liệu gốc**)
- **Bản sao lưu toàn phần (trừ `.venv`, `build`, `dist`, cache):** `C:\Users\bui nhu duc\XLA_SECURE_HANDOVER\backup_xla_repo` (`robocopy` exit=1)
- **Thư mục staging sạch (64 file, không `.git`, không PII):** `C:\Users\bui nhu duc\XLA_SECURE_HANDOVER\XLA_clean_staging`

---

## 1. Kết quả kiểm kê dữ liệu nhạy cảm (PII & Tài sản riêng)

*(Tuân thủ nguyên tắc bảo mật: không in tên, số định danh, ngày sinh hay địa chỉ cá nhân thật trong báo cáo này).*

### 1.1. Trong Git đang theo dõi (`git ls-files`) và Lịch sử Git (`git rev-list --objects --all`)
Repository hiện tại (đang ở chế độ PUBLIC trên GitHub) **đã và đang chứa dữ liệu định danh cá nhân trong cả HEAD lẫn Git history**:

| Nhóm dữ liệu nhạy cảm | Số lượng đang tracked (`HEAD`) | Số lượng trong Git history | Tình trạng |
|---|---:|---:|---|
| `TRAINPOSECCCD.v1i.yolov8/` (ảnh & nhãn CCCD) | 283 | 293 | **CHỨA PII** |
| `TRAINPOSEGPLX.v1i.yolov8/` (ảnh & nhãn GPLX) | 625 | 635 | **CHỨA PII** |
| Ảnh `.jpg/.jpeg/.png` khác ngoài `TRAINPOSE*` | 99 | 100 | **CHỨA PII** |
| Ground Truth & Evaluation JSON (`ground_truth_test_45.json`, `ground_truth_test_sample.json`, `phase12_5_gplx_baseline.json`, `phase12_5_gplx_evaluated.json`, `phase12_6_gplx_evaluated.json`, `phase12_baseline_results.json`) | 6 | 14 (tính cả script liên quan) | **CHỨA PII** |
| Checkpoint `.pt` / `.pth` | 0 | 0 | An toàn (chưa từng push lên Git) |

### 1.2. Dữ liệu nhạy cảm & file cục bộ (Untracked trong workspace)
- `cccd-reader-api-main/datasets/document_pose/images/` & `labels/` (429 ảnh/nhãn).
- `cccd-reader-api-main/datasets/quarantine_pose/` (45 file).
- `cccd-reader-api-main/debug_output/` (237 file) và `debug_output/` ở gốc (100 file).
- `cccd-reader-api-main/models/document_pose/best.pt`, `yolov8n.pt`, `cccd-reader-api-main/models/easyocr/` (`craft_mlt_25k.pth`, `latin_g2.pth`).
- `uvicorn_e2e.log`, `verify_xla_backend.log`, `benchmark_stage6_results.json`, `pre_cleanup_manifest.json`.

### 1.3. Kiểm tra tài liệu, đường dẫn máy cá nhân & Test Fixtures
- **Test Fixtures (`tests/`):** Phát hiện `test_cccd_extractor.py`, `test_field_cleaner.py`, `test_stage3_2_accuracy.py` và `cccd-reader-fe-main/test_frontend.py` có dùng chuỗi mẫu trùng với thẻ thật (họ tên, số định danh, địa chỉ). Trong **bản staging sạch**, toàn bộ chuỗi này đã được **ẩn danh hóa thành dữ liệu tổng hợp giả lập** (`001200012345`, `790123456789`, `NGUYỄN VĂN AN`, `Xã An Bình, Huyện Bình Minh, Tỉnh Bình An`), vẫn giữ nguyên logic và tỷ lệ PASS 100%.
- **Đường dẫn máy cá nhân:**
  - `CCCD_Reader.spec` chứa đường dẫn cá nhân (`C:/Users/bui nhu duc/...`) → **Đã loại khỏi staging**.
  - `reports/evidence/*.json` và `*.txt` chứa đường dẫn môi trường đo (`C:\Users\bui nhu duc\...`) → Trong bản staging đã được chuẩn hóa thành `<REPO_ROOT>` và `<USER_PROFILE>`.
  - `README.md` chỉ có URL GitHub công khai; `verify_xla.py`, `requirements.txt`, `requirement.txt`, `services/*.py` không hardcode đường dẫn máy cá nhân.
- **Kết quả quét lại toàn bộ 64 file trong `XLA_clean_staging`:** **0** file `.git`, **0** ảnh/nhãn/checkpoint/log, **0** chuỗi PII hay đường dẫn máy cá nhân còn sót.

---

## 2. Phân loại tệp bàn giao

### 2.1. Danh sách được phép đưa lên GitHub (64 file trong `XLA_clean_staging`)
- **Tài liệu & cấu hình gốc:** `.gitignore`, `README.md`, `requirements.txt`, `requirement.txt`, `verify_xla.py`, `XLA_HANDOVER_TEST_REPORT.md`, `AGENTS.md`, `XLA_COORDINATION.md`.
- **Backend (`cccd-reader-api-main/`):** `main.py`, `schemas.py`, `requirements.txt`, toàn bộ `services/*.py`, toàn bộ `tests/*.py` (đã ẩn danh hóa fixture), `scripts/pose/*.py`, `scripts/test_fastapi_pose_endpoint.py`, `datasets/document_pose/{card_pose.yaml, README.md}`, các `.gitkeep` cho `images/`, `labels/`, `uploads/`, và `models/document_pose/model_meta.json`.
- **Frontend (`cccd-reader-fe-main/`):** `main.py`, `pyproject.toml`, `README.md`, `test_frontend.py` (đã ẩn danh hóa fixture).
- **Khác:** `notebooks/*.ipynb`, `reports/evidence/*.{json,txt}` (đã ẩn danh hóa đường dẫn).

### 2.2. Danh sách BẮT BUỘC giữ riêng (Không đưa lên GitHub công khai)
- Toàn bộ ảnh và nhãn: `TRAINPOSECCCD.v1i.yolov8/`, `TRAINPOSEGPLX.v1i.yolov8/`, `cccd-reader-api-main/datasets/document_pose/images/`, `labels/`, `cccd-reader-api-main/datasets/quarantine_pose/`.
- Toàn bộ Ground Truth & kết quả chi tiết: `ground_truth_*.json`, `phase12*_evaluated.json`, `phase12*_baseline*.json`, `dataset_manifest.json`, `pre_cleanup_manifest.json`.
- Toàn bộ checkpoint & model weights: `best.pt`, `yolov8n.pt`, `*.pth`.
- Toàn bộ ảnh debug, logs & thư mục build/môi trường: `debug_output/`, `cccd-reader-api-main/debug_output/`, `runs/`, `build/`, `dist/`, `.venv/`, `*.log`, `CCCD_Reader.spec`.

---

## 3. Kết quả kiểm thử bản bàn giao sạch (`XLA_clean_staging`)

Sử dụng `clean_venv` (Python 3.12.10 cài sạch từ `requirements.txt`) chạy `verify_xla.py` trực tiếp bên trong `C:\Users\bui nhu duc\XLA_SECURE_HANDOVER\XLA_clean_staging`:

### 3.1. Kịch bản 1 — Staging sạch nguyên trạng (Không checkpoint, không ảnh thật)
- **Lệnh:** `verify_xla.py --full --json-out ...\staging_verify_no_ckpt.json`
- **Tổng kết:** `PASS=15, FAIL=0, SKIP=1, BLOCKED=3, WARN=0` (`BLOCKED`, exit=2)
  - **PASS (15):** Python 3.12.10, cấu trúc thư mục (16 mục), import dependencies (16 module), cú pháp Python (18 file), không hardcode path cá nhân, EasyOCR models (`~/.EasyOCR/model`), toàn bộ 7 unit test suites (`test_field_cleaner` 31/31, `test_cccd_extractor` 33/33, `test_document_rectifier` 15/15, `test_document_orientation` 10/10, `test_pose_pipeline` 18/18, `test_roboflow_compatibility` 11/11, `test_concurrency` 8/8) và `test_frontend.py` (8/9, 1 skipped).
  - **SKIP (1):** `tests.test_integration_v2` (thiếu `datasets/images/test`).
  - **BLOCKED (3):** `A.Static :: Checkpoint best.pt`, `C.Integration :: test_fastapi_pose_endpoint.py`, `C.API :: Khởi động Backend` (đều do chưa đặt checkpoint `best.pt` vào bản staging — đúng hành vi an toàn).

### 3.2. Kịch bản 2 — Staging sạch + `POSE_MODEL_PATH` trỏ tới checkpoint ngoài repository
- **Lệnh:** `$env:POSE_MODEL_PATH = "...\best.pt"; verify_xla.py --full --gui-smoke --json-out ...\staging_verify_ext_ckpt.json`
- **Tổng kết:** `PASS=26, FAIL=0, SKIP=2, BLOCKED=2, WARN=0` (`PARTIAL`, exit=0)
  - **PASS (26):** Toàn bộ phần tĩnh (gồm nạp `best.pt` ngoài repo), toàn bộ 7 unit suites + `test_frontend.py`, **khởi động Backend `uvicorn`**, `GET /health` (200), `GET /docs` (200), 5 ca kiểm thử lỗi API (400/413), và **GUI Smoke Test Flet (12s)**.
  - **SKIP (2):** `tests.test_integration_v2`, `D.Flet :: Chỉnh sửa trường & sao chép JSON` (thao tác tay đã được người dùng xác nhận ở môi trường gốc).
  - **BLOCKED (2):** `test_fastapi_pose_endpoint.py` và `D.E2E :: Upload ảnh thật` (vì staging sạch không chứa ảnh CCCD/GPLX thật).

---

## 4. Phương án xử lý repository công khai hiện tại & Thao tác cần làm trên GitHub

Vì Git history của repository hiện tại (`https://github.com/buinhuduc2006hd-star/XLA.git`) đã chứa 908+ file `TRAINPOSE*`, ảnh giấy tờ và `ground_truth_*.json`, việc chỉ commit thêm hay xóa ở commit mới là **không đủ** (người khác vẫn xem được dữ liệu cá nhân trong lịch sử commit cũ).

### Phương án khuyến nghị (An toàn nhất)
1. **Trên GitHub Web (Repository `buinhuduc2006hd-star/XLA`):**
   - Vào **Settings → General → Danger Zone → Change repository visibility → Change to private** (chuyển ngay repo cũ sang **Private** để chấm dứt công khai PII), hoặc **Delete this repository** nếu không cần giữ lịch sử cũ (đã có bản sao lưu tại `C:\Users\bui nhu duc\XLA_SECURE_HANDOVER\backup_xla_repo`).
   - Nếu bắt buộc giữ đúng tên repo `XLA` ở trạng thái **Public**: tạo repo mới sạch (hoặc sau khi đổi tên/xóa repo cũ hoặc dùng `git filter-repo` xóa sạch `TRAINPOSE*`, `*.jpg`, `*.png`, `ground_truth_*.json`, `phase12*_*.json` khỏi toàn bộ lịch sử rồi force-push — lưu ý GitHub cache có thể giữ commit cũ một thời gian, nên **tạo repo mới sạch từ `XLA_clean_staging` và đặt repo cũ về Private/Delete** là an toàn triệt để nhất).
2. **Đẩy bản bàn giao sạch lên GitHub từ `XLA_clean_staging`:**
   ```powershell
   Set-Location "C:\Users\bui nhu duc\XLA_SECURE_HANDOVER\XLA_clean_staging"
   git init -b main
   git add .
   git commit -m "chore: clean handover release without PII or checkpoints"
   git remote add origin <URL_REPO_SACH_CUA_BAN>
   git push -u origin main
   ```
3. **Bàn giao checkpoint & dữ liệu kiểm thử riêng (ngoài GitHub):**
   - Gửi file `best.pt` qua kênh riêng tư/nội bộ cho giảng viên hoặc người nhận, hướng dẫn đặt vào `cccd-reader-api-main/models/document_pose/best.pt` hoặc đặt biến môi trường `POSE_MODEL_PATH` theo `README.md`.
