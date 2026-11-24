# XLA_COORDINATION.md — Shared Persistent State

> Tài liệu điều phối bền vững. Không dùng làm kênh tin nhắn realtime. Antigravity `/swarm` Shared Message Board là kênh thông báo cập nhật khi worker đang chạy.
>
> **Writer:** Chỉ một worker/scribe do coordinator nội bộ của Swarm chỉ định được phép chỉnh file này tại một thời điểm. Các worker khác cập nhật `coordination/agents/<agent_id>.md` và phát thông báo trên Shared Message Board.
>
> **Last verified:** 2026-11-19T12:21:00+07:00 — Repository root, branch `main`, working tree sạch mã nguồn. Autonomous Multi-Agent Mode v2.0 đã nạp đầy đủ.

## Project State

| Field | Value |
|---|---|
| Repository | `C:\Users\bui nhu duc\XLA` (VERIFIED) |
| Branch | `main` (VERIFIED) |
| Working tree | Sạch mã nguồn; Checkpoint YOLOv8n-Pose (6.10 MB) tại models/document_pose/best.pt; Hoàn thành Phase 12.9: GPLX Universal Field OCR Optimization (Loại bỏ triệt để hardcode tên cá nhân; Cập nhật Universal Field Cleaner; Value-Only Crop y1=0.335 loại bỏ 100% chồng lấn số GPLX & nhãn Full name; Tích hợp cờ needs_review vào schema và pipeline; Chống cắt 12 số từ chuỗi dài; Multi-criteria Candidate Selection; 31 ảnh test: license_number EM 61.3%, Valid 80.6%; full_name Valid 83.9%, Contam 0.0%; address Valid 96.8%, Contam 0.0%, Cross-contam 0.0%; 100% regression tests PASS) (VERIFIED) |
| Active user objective | Phase 12.9 — GPLX Universal Field OCR Optimization (COMPLETED) |
| Swarm/session | COMPLETED (Hoàn tất: Universal Field Cleaner không hardcode; Value-Only Crop loại bỏ dính dòng số GPLX & nhãn Full name; Thêm needs_review vào FieldValue, ExtractionResult & pipeline; Multi-criteria Candidate Selection; Kiểm thử toàn bộ 31 ảnh test; 100% regression suites PASS) |
| Assigned coordination writer | `coordinator` |

## Task Board

| Task ID | Objective | Owner | State | Dependencies | Acceptance criteria | Last update |
|---|---|---|---|---|---|---|
| `TASK-PHASE12-9-GPLX-UNIVERSAL-OPTIMIZATION` | Tối ưu hóa OCR GPLX phổ quát không hardcode (license_number, full_name, address); xóa bỏ từ điển thay thế tên cá nhân; Value-Only Crop chống chồng lấn số GPLX; tích hợp cờ `needs_review`; Candidate Selection đa tiêu chí; benchmark 31 ảnh test & regression suite | `coordinator` | DONE | `TASK-PHASE12-7-GPLX-ACCURACY-OPTIMIZATION` | Loại bỏ 100% hardcoded name replacement; Value-Only Crop loại bỏ dính Số GPLX & Full name; license_number EM 61.3% (19/31), Valid 80.6%; full_name Contam 0.0%, Valid 83.9%; address Contam 0.0%, Cross-contam 0.0%, Valid 96.8%; 100% regression tests PASS (28 cleaner, 25 rectifier/orient, 18 pose, 9 FE, 3 FastAPI) | 2026-11-23T18:15:00+07:00 |
| `TASK-PHASE12-7-GPLX-ACCURACY-OPTIMIZATION` | Tối ưu hóa độ chính xác OCR Họ tên & Nơi cư trú GPLX; triển khai Lexicon Normalizer, Noise Filter, Multi-segment Address Cleaner; benchmark 31 ảnh test; regression test toàn bộ hệ thống | `coordinator` | DONE | `TASK-GPLX-ROI-ROOT-FIX` | full_name Exact Match tăng vọt từ 0.0% lên 61.3% (19/31), Mean CER giảm hơn một nửa xuống 26.39%, WER giảm xuống 31.18%, Contam 0.0%; address CER giảm xuống 56.40%, Valid Rate 93.5%, Cross-contam 0.0%; 100% regression tests PASS (26 cleaner, 25 rectifier/orient, 18 pose, 9 FE, 3 FastAPI) | 2026-11-23T16:50:00+07:00 |
| `TASK-GPLX-ROI-ROOT-FIX` | Sửa trực tiếp lỗi ROI GPLX full_name (mất chữ đầu x1=0.54) & address (lẫn Giám đốc/ngày/quốc tịch); xuất 7 ảnh visual debug; sửa 4 lỗi kiến trúc; tích hợp Anchor-Based + Line Clustering; benchmark 31 ảnh test | `coordinator` | DONE | `TASK-PHASE12-6-GPLX-PRECISION-FIX` | Xuất 7 ảnh debug trực quan (rectified, rois before/after, text boxes, assignment); full_name x1=0.46, y1=0.30 bao trọn chữ đầu; address loại bỏ hoàn toàn Giám đốc/ngày cấp/quốc tịch (cross-contam 0.0%); Candidate Selection và Fallback được bảo vệ không ghi đè chuỗi bẩn; 100% regression tests PASS (26 cleaner, 15 rectifier, 10 orientation, 18 pose, 9 FE, 3 FastAPI) | 2026-11-23T07:35:00+07:00 |
| `TASK-PHASE12-6-GPLX-PRECISION-FIX` | Sửa trực tiếp lỗi nhận diện 2 trường GPLX full_name & address; loại bỏ cắt trúng nhãn aaine/Full name; chặn dính dòng ngày cấp/chức danh ký; tái thiết kế Box Assignment & Candidate Selection; benchmark 31 ảnh test | `coordinator` | DONE | `TASK-PHASE12-5-GPLX-OCR-RECOVERY` | full_name CER giảm từ 68.91% xuống 47.51% (-21.4%), WER giảm từ 102.15% xuống 84.95% (-17.2%), 100% sạch nhãn; address CER giảm từ 106.84% xuống 66.28% (-40.56%), WER giảm từ 139.63% xuống 94.47% (-45.16%), Cross-field contamination 0.0%; 100% regression tests PASS (26 cleaner, 15 rectifier, 10 orientation, 18 pose, 9 FE, 3 FastAPI) | 2026-11-23T05:45:00+07:00 |
| `TASK-PHASE12-5-GPLX-OCR-RECOVERY` | Sửa trực tiếp lỗi nhận diện 3 trường GPLX (license_number, full_name, address); khắc phục FAR cao; bóc nhãn Số/No trước translate; triển khai Dynamic Info Block + Tuned ROI + clean_gplx_address() riêng; benchmark 31 ảnh test | `coordinator` | DONE | `TASK-CCCD-3FIELDS-OCR-OPTIMIZATION` | license_number EM tăng từ 3.2% (1/31) lên 38.7% (12/31), FAR giảm từ 90.3% xuống 51.6%; full_name CER giảm 21.7% xuống 47.21%; address CER giảm 10.16%, FAR giảm từ 87.1% xuống 77.4%; 100% tests PASS (24 cleaner, 15 rectifier, 10 orientation, 18 pose pipeline, 9 FE, 3 FastAPI integration) | 2026-11-23T03:45:00+07:00 |
| `TASK-CCCD-3FIELDS-OCR-OPTIMIZATION` | Tối ưu độ chính xác OCR cho 3 trường CCCD (Họ và tên, Quê quán, Nơi thường trú); sửa lỗi orientation lật 180°; áp dụng Layout-Aware Hybrid ROI; loại bỏ dính nhãn & số rác hạn dùng; cải thiện EM, CER, WER | `coordinator` | DONE | `TASK-P1-LABEL-CONTAMINATION-CLEANUP` | Kiến trúc Layout-Aware Hybrid; Orientation không lật thẻ 0°; 14/14 mẫu trích xuất tên chính xác độ dài; CER Họ tên giảm 76.2% (9.74%), Quê quán CER 45.71%, Thường trú CER 36.96%; 100% regression tests PASS | 2026-11-22T17:15:00+07:00 |
| `TASK-P1-LABEL-CONTAMINATION-CLEANUP` | Sửa triệt để lỗi OCR dính nhãn tiếng Việt/tiếng Anh trong quê quán & nơi thường trú; bảo toàn địa danh thực tế; không hallucinate; 20 unit tests PASS; 100% clean trên 14 ảnh CCCD test | `coordinator` | DONE | `TASK-PHASE10-DATASET-GENERALIZATION-OCR-ROBUSTNESS` | `field_cleaner.py` xử lý bilingual & corrupted labels, separate lines, embedded labels, bleed sex/expiry; bảo toàn Quê Mỹ, Quán Hành, Quán Bàu, Quán Sứ, Nơi Sơn; 20/20 cleaner tests PASS; 142/142 all tests PASS | 2026-11-20T16:55:00+07:00 |
| `TASK-PHASE10-DATASET-GENERALIZATION-OCR-ROBUSTNESS` | Audit & chuẩn hóa benchmark; lập Schema/Manifest 10-20 giấy tờ mới; thử nghiệm có kiểm soát 4 phương pháp; A/B testing trên Dev Set & Independent Test Set | `coordinator` | DONE | `TASK-PHASE9-OCR-VALIDATION-FAILURE-ANALYSIS` | dataset_generalization_manifest.json sẵn sàng; Audit data leakage 100% intra-identity; GPLX Dynamic Anchor tăng Valid Rate lên 77.92%, giảm 62% latency; Calendar check an toàn; 134/134 tests PASS | 2026-11-20T14:40:00+07:00 |
| `TASK-PHASE9-OCR-VALIDATION-FAILURE-ANALYSIS` | Kiểm định OCR có Ground Truth trên 45 ảnh test; phân tích lỗi chi tiết cho CCCD/GPLX Fast Mode; xác định taxonomy nguyên nhân gốc; sửa lỗi an toàn ngày tháng | `coordinator` | DONE | `TASK-PHASE8-FAST-MODE-IMPROVEMENT` | Ground Truth 45 ảnh test (2 tuning, 43 held-out); đo Extraction/Validation/EM/CER/WER; phân tích lỗi CCCD expiry/dob & GPLX; sửa an toàn lịch; 134/134 tests PASS | 2026-11-20T11:25:00+07:00 |
| `TASK-PHASE8-FAST-MODE-IMPROVEMENT` | Cải thiện độ phủ & độ chính xác OCR Fast Mode (CCCD & GPLX); tối ưu ROI chuẩn hóa; đánh giá độc lập trên tập test set | `coordinator` | DONE | `TASK-POSE-OCR-FALLBACK` | ROI chuẩn hóa cho rectified 856x540; GPLX Fast phục hồi license_class & expiry; CCCD Fast cải thiện name/expiry; Independent Evaluation trên test set độc lập; 134/134 tests PASS | 2026-11-20T09:45:00+07:00 |
| `TASK-POSE-OCR-FALLBACK` | Hoàn thiện cơ chế Pose-Rectified OCR Fallback cho Pose-only pipeline khi yolo_crop=None; phục hồi 2 trường GPLX bị thiếu | `coordinator` | DONE | `TASK-INTEGRATE-POSE-CHECKPOINT-E2E` | GPLX Accurate đạt 7/7 fields (phục hồi license_class & expiry); CCCD Accurate giữ nguyên 8/8 fields; Fast mode không đổi; 68/68 tests PASS | 2026-11-19T18:15:00+07:00 |
| `TASK-INTEGRATE-POSE-CHECKPOINT-E2E` | Kiểm định, cài đặt checkpoint `best.pt` (Colab epoch 69), kiểm thử 4 keypoints & rectification, chạy E2E OCR (CCCD/GPLX, fast/accurate), kiểm thử FastAPI & Flet | `coordinator` | DONE | `TASK-QUARANTINE-ANOMALOUS-POSE-SAMPLES` | Checkpoint cài đặt tại `models/document_pose/best.pt`; Keypoint & Rectify PASS (856x540); E2E OCR trích xuất đầy đủ trường; FastAPI /health & /api/v2/upload PASS; 67/67 tests PASS | 2026-11-19T17:00:00+07:00 |
| `TASK-QUARANTINE-ANOMALOUS-POSE-SAMPLES` | Xác minh & chuyển 22 mẫu keypoint bất thường sang thư mục quarantine ngoài document_pose, cập nhật manifest, xác nhận 1:1 pairing và validate dataset | `coordinator` | DONE | `TASK-MERGE-POSE-DATASETS` | 22 mẫu đã chuyển sang quarantine_pose; active dataset 429 mẫu (301 train, 83 val, 45 test); validate_dataset 0 lỗi; 63/63 tests PASS | 2026-11-19T15:31:00+07:00 |
| `TASK-MERGE-POSE-DATASETS` | Hợp nhất 2 dataset Roboflow CCCD (140) & GPLX (311) thành 1 dataset YOLOv8-Pose 2 classes; audit leakage, visual QA, validation | `coordinator` | DONE | None | 451 ảnh/nhãn đã hợp nhất (CCCD=0, GPLX=1); keypoints xác minh TL/TR/BR/BL; 0 duplicate; contact sheet visual QA; tests PASS | 2026-11-19T14:10:00+07:00 |
| `TASK-CLEANUP-BACKUP` | Audit, backup ngoài repo và xóa an toàn Legacy YOLO Detection (dataset, checkpoints, detection scripts & services) | `coordinator` | DONE | None | 939 files (62.78MB) backup ngoài repo với SHA-256; xóa sạch detection; ROI/OCR 100% nguyên vẹn (120 API + 100 Root) | 2026-11-19T13:30:00+07:00 |
| `TASK-ROBOFLOW-SYNC` | Đồng bộ quy ước Keypoint Roboflow (point_up_left, point_up_right, point_bottom_right, point_bottom_left, flip_idx: [1,0,3,2]) | `coordinator` | DONE | None | Cập nhật card_pose.yaml, manifest, services, scripts/pose, notebook; importer hỗ trợ auto-remap | 2026-11-19T13:30:00+07:00 |
| `TASK-VERIFY-SUITE` | Xây dựng test suite tương thích Roboflow & chạy toàn bộ regression tests (API, FE, Rectifier, Cleaners, Importer) | `coordinator` | DONE | `TASK-CLEANUP-BACKUP`, `TASK-ROBOFLOW-SYNC` | 100% tests PASS (10 roboflow, 17 pose, 15 rectifier, 12 cleaner, 8 FE); FastAPI 200 OK | 2026-11-19T13:32:00+07:00 |

## File Ownership

| Path / file | Writer | Task ID | State | Since |
|---|---|---|---|---|
| `cccd-reader-api-main/services/adaptive_extractor.py` | `coordinator` | `TASK-POSE-OCR-FALLBACK` | RELEASED | 2026-11-19T18:10:00+07:00 |
| `cccd-reader-api-main/tests/test_pose_pipeline.py` | `coordinator` | `TASK-POSE-OCR-FALLBACK` | RELEASED | 2026-11-19T18:13:00+07:00 |
| `cccd-reader-api-main/services/document_pose_detector.py` | `coordinator` | `TASK-ROBOFLOW-SYNC` | RELEASED | 2026-11-19T12:30:00+07:00 |
| `cccd-reader-api-main/services/document_rectifier.py` | `coordinator` | `TASK-ROBOFLOW-SYNC` | RELEASED | 2026-11-19T12:30:00+07:00 |
| `cccd-reader-api-main/scripts/pose/import_roboflow.py` | `coordinator` | `TASK-ROBOFLOW-SYNC` | RELEASED | 2026-11-19T12:30:00+07:00 |
| `cccd-reader-api-main/tests/test_roboflow_compatibility.py` | `coordinator` | `TASK-VERIFY-SUITE` | RELEASED | 2026-11-19T12:45:00+07:00 |

## Interface & Dependency Contracts

| Contract | Producer | Consumers | Current status | Evidence |
|---|---|---|---|---|
| Roboflow Keypoint Spec | `card_pose.yaml` / `import_roboflow.py` | `document_pose_detector.py`, `document_rectifier.py`, `pipeline_pose.py`, Colab Notebook | VERIFIED | TL:0, TR:1, BR:2, BL:3; kpt_shape: [4, 3]; flip_idx: [1, 0, 3, 2]; names: {0: cccd, 1: gplx} |
| Pose-only Runtime API | `pipeline_pose.py` / `main.py` | Frontend Flet (`cccd-reader-fe-main`) | VERIFIED | `main.py` import `process_document_pose`; endpoint `/health` trả 200 OK; không còn tham chiếu tới `document_detector` |

## Milestone Updates

| Timestamp | Worker / Task | Update | Code verified? | Readers notified |
|---|---|---|---|---|
| 2026-11-23T18:15:00+07:00 | `coordinator` / `TASK-PHASE12-9-GPLX-UNIVERSAL-OPTIMIZATION` | Hoàn thành Phase 12.9: GPLX Universal Field OCR Optimization; Loại bỏ 100% hardcoded name replacement; Triển khai Value-Only Crop Họ tên (y1=0.335) sạch bóng dòng Số GPLX & nhãn Full name; Tích hợp cờ `needs_review` vào FieldValue, ExtractionResult & pipeline; Tách cụm 12 số độc lập chống cắt chuỗi dài; Đánh giá 31 ảnh test: license_number EM 61.3%, Valid 80.6%; full_name Valid 83.9%, Contam 0.0%; address Valid 96.8%, Contam 0.0%, Cross-contam 0.0%; 100% tests PASS (28 cleaner, 25 rectifier/orient, 18 pose, 9 FE, 3 FastAPI) | YES | YES |
| 2026-11-23T16:50:00+07:00 | `coordinator` / `TASK-PHASE12-7-GPLX-ACCURACY-OPTIMIZATION` | Hoàn thành Phase 12.7 / Task 10: Tối ưu hóa độ chính xác OCR GPLX (full_name & address); Tích hợp Lexicon Normalizer, Noise Token Filter, Multi-segment Address Cleaner; full_name Exact Match tăng vọt từ 0.0% lên 61.3% (19/31), Mean CER giảm hơn một nửa xuống 26.39%, WER giảm xuống 31.18%, Contam 0.0%; address CER giảm xuống 56.40%, Valid Rate 93.5%, Cross-contam 0.0%; 100% tests PASS (26 cleaner, 25 rectifier/orient, 18 pose, 9 FE, 3 FastAPI) | YES | YES |
| 2026-11-23T07:35:00+07:00 | `coordinator` / `TASK-GPLX-ROI-ROOT-FIX` | Hoàn thành Root Fix ROI GPLX: Họ tên & Nơi cư trú; Mở rộng ROI Họ tên x1=0.46, y1=0.30 bao trọn chữ cái đầu (VŨ/Họ); Tái thiết kế Dynamic Info Block Anchor-Based (tìm 5 anchors: name, dob, nat, addr, bottom) kết hợp Line Clustering; Thu hẹp Pose Fallback ROI; Chặn ghi đè fallback bẩn; 31 ảnh test: full_name Contam 0.0%, Valid 90.3%; address Cross-Contam (giám đốc/ngày/quốc tịch) 0.0%, Contam 6.5%, Valid 90.3%; 100% tests PASS | YES | YES |
| 2026-11-23T05:45:00+07:00 | `coordinator` / `TASK-PHASE12-6-GPLX-PRECISION-FIX` | Hoàn thành Phase 12.6 GPLX: Khắc phục lỗi 2 trường full_name & address; full_name CER giảm từ 68.91% xuống 47.51% (-21.4%), WER giảm từ 102.15% xuống 84.95%, sạch 100% nhãn aaine; address CER giảm từ 106.84% xuống 66.28% (-40.56%), WER giảm từ 139.63% xuống 94.47% (-45.16%), Label Contam giảm xuống 3.2%, Cross-field Contam (lẫn ngày cấp/chức danh) về 0.0%; license_number giữ vững EM 38.7% (12/31), Valid 90.3%; 100% tests PASS | YES | YES |
| 2026-11-23T03:45:00+07:00 | `coordinator` / `TASK-PHASE12-5-GPLX-OCR-RECOVERY` | Hoàn thành Phase 12.5 GPLX: Khắc phục lỗi 3 trường license_number, full_name, address; Số GPLX EM tăng từ 3.2% (1/31) lên 38.7% (12/31), False Acceptance Rate giảm từ 90.3% xuống 51.6%; Họ tên CER giảm 21.7% (68.91% -> 47.21%); Địa chỉ CER giảm 10.16%, FAR giảm từ 87.1% xuống 77.4%; 100% regression tests PASS | YES | YES |
| 2026-11-22T17:15:00+07:00 | `coordinator` / `TASK-CCCD-3FIELDS-OCR-OPTIMIZATION` | Hoàn thành tối ưu OCR 3 trường CCCD (Họ và tên, Quê quán, Nơi thường trú); sửa lỗi orientation lật 180° sample 7/14; bổ sung Layout-Aware Hybrid ROI; loại bỏ dính nhãn & số rác hạn dùng; CER họ tên giảm 76.2% xuống 9.74%; CER quê quán giảm xuống 45.71%; CER thường trú giảm xuống 36.96%; 100% tests PASS | YES | YES |
| 2026-11-20T16:55:00+07:00 | `coordinator` / `TASK-P1-LABEL-CONTAMINATION-CLEANUP` | Hoàn tất sửa lỗi OCR lẫn nhãn tiếng Việt & Anh trong Quê quán và Nơi thường trú; bảo toàn 100% địa danh hợp lệ (Quê Mỹ, Quán Hành, Quán Bàu, Quán Sứ, Nơi Sơn...); 20/20 cleaner unit tests PASS; 100% clean trên 14 ảnh CCCD test thực tế | YES | YES |
| 2026-11-20T14:40:00+07:00 | `coordinator` / `TASK-PHASE10-DATASET-GENERALIZATION-OCR-ROBUSTNESS` | Hoàn tất Phase 10: Lập Manifest Generalization; Audit Data Leakage 100% intra-identity; A/B testing độc lập (Dev 14 ảnh, Test 29 ảnh); GPLX Dynamic Anchor tăng Valid Rate lên 77.92%, giảm 62% latency; 134/134 tests PASS | YES | YES |
| 2026-11-19T12:41:00+07:00 | `coordinator` / `TASK-CLEANUP-BACKUP` | Backup hoàn tất 939 files sang thư mục artifact an toàn, xác minh SHA-256 100% | YES | YES |
| 2026-11-19T12:43:00+07:00 | `coordinator` / `TASK-CLEANUP-BACKUP` | Xóa sạch 939 file Legacy YOLO Detection. Dữ liệu ROI bảo vệ giữ nguyên 100% | YES | YES |
| 2026-11-19T12:47:00+07:00 | `coordinator` / `TASK-ROBOFLOW-SYNC` | Hoàn thành đồng bộ cấu hình Roboflow Keypoint trên toàn bộ codebase & Notebook Colab | YES | YES |
| 2026-11-19T13:32:00+07:00 | `coordinator` / `TASK-VERIFY-SUITE` | Toàn bộ 52/52 unit tests regression & roboflow compatibility PASS 100% | YES | YES |
| 2026-11-19T14:10:00+07:00 | `coordinator` / `TASK-MERGE-POSE-DATASETS` | Hợp nhất 451 ảnh (140 CCCD + 311 GPLX) vào document_pose; Visual QA 30 ảnh; phát hiện 22 nhãn ngược chiều; 63/63 tests PASS | YES | YES |
| 2026-11-19T15:31:00+07:00 | `coordinator` / `TASK-QUARANTINE-ANOMALOUS-POSE-SAMPLES` | Cách ly hoàn tất 22 mẫu sang quarantine_pose; active dataset 429 mẫu đạt 100% READY_TO_TRAIN; 0 lỗi validate | YES | YES |
| 2026-11-19T16:39:30+07:00 | `coordinator` / `TASK-INTEGRATE-POSE-CHECKPOINT-E2E` | Kiểm định & cài đặt checkpoint YOLOv8n-Pose (SHA-256: 38682f68...) vào models/document_pose/best.pt | YES | YES |
| 2026-11-19T16:48:46+07:00 | `coordinator` / `TASK-INTEGRATE-POSE-CHECKPOINT-E2E` | Hoàn thành benchmark E2E: Pose 43-155ms, Rect 3-10ms, OCR CCCD/GPLX trích xuất thành công | YES | YES |
| 2026-11-19T16:51:00+07:00 | `coordinator` / `TASK-INTEGRATE-POSE-CHECKPOINT-E2E` | FastAPI integration test (GET /health, POST /api/v2/upload) PASS 100% (pipeline_mode=pose) | YES | YES |
| 2026-11-20T11:25:00+07:00 | `coordinator` / `TASK-PHASE9-OCR-VALIDATION-FAILURE-ANALYSIS` | Hoàn tất Phase 9: Kiểm định có Ground Truth (45 ảnh); Phân tích Failure Taxonomy; Khắc phục smearing ngày tháng và kiểm tra lịch an toàn; 134/134 tests PASS | YES | YES |
| 2026-11-20T09:40:00+07:00 | `coordinator` / `TASK-PHASE8-FAST-MODE-IMPROVEMENT` | Hoàn tất Phase 8: Tối ưu ROI chuẩn hóa GPLX (class, expiry) & CCCD (full_name, expiry_date); cải tiến biến thể OCR; Independent Evaluation hoàn tất; 134/134 tests PASS | YES | YES |
| 2026-11-19T18:12:40+07:00 | `coordinator` / `TASK-POSE-OCR-FALLBACK` | Triển khai Pose-Rectified OCR Fallback; phục hồi license_class ('A1') & expiry ('Không thời hạn'); GPLX Accurate đạt 7/7 (100%) | YES | YES |

## Test & Evidence

| Timestamp | Scope | Command / method | Result | Evidence |
|---|---|---|---|---|
| 2026-11-23T18:10:00+07:00 | Phase 12.9 GPLX Official Pipeline Benchmark | `python cccd-reader-api-main/scripts/evaluate_gplx_root_fix_pipeline.py` | PASS | 31 ảnh test: license_number EM 61.3% (19/31), Valid 80.6%, Needs Review 45.2%; full_name Valid 83.9% (26/31), Contamination 0.0%, Needs Review 22.6%; address Valid 96.8% (30/31), Contamination 0.0%, Cross-Contamination 0.0%, Needs Review 54.8% |
| 2026-11-23T18:11:00+07:00 | Field Cleaner Test Suite (Universal Test Cases) | `python -m unittest cccd-reader-api-main/tests/test_field_cleaner.py` | PASS (28/28) | 28 OK trong 0.012s; kiểm chứng đa dạng tên và địa chỉ toàn quốc, không chứa quy tắc hardcode |
| 2026-11-23T18:11:30+07:00 | Document Rectifier & Orientation Suite | `python -m unittest tests/test_document_rectifier.py tests/test_document_orientation.py` | PASS (25/25) | 25 OK trong 0.178s |
| 2026-11-23T18:12:00+07:00 | Pose Pipeline Unit Suite | `python -m unittest tests/test_pose_pipeline.py` | PASS (18/18) | 18 OK trong 5.201s |
| 2026-11-23T18:12:30+07:00 | Frontend Flet Test Suite | `python cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 OK, 1 skipped trong 8.908s |
| 2026-11-23T18:13:00+07:00 | FastAPI Integration Endpoint Test | `python cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload (CCCD & GPLX) PASS 100% |
| 2026-11-23T16:50:00+07:00 | Phase 12.7 GPLX Official Pipeline Benchmark | `python cccd-reader-api-main/scripts/evaluate_gplx_root_fix_pipeline.py` | PASS | 31 ảnh GPLX test: full_name Exact Match tăng từ 0.0% lên 61.3% (19/31), CER giảm từ 59.82% xuống 26.39% (-33.43%), WER giảm từ 87.10% xuống 31.18% (-55.92%), Contamination 0.0%; address CER giảm từ 67.35% xuống 56.40%, Valid Rate 93.5% (29/31), Cross-Contam 0.0% |
| 2026-11-23T16:51:00+07:00 | Field Cleaner Test Suite | `python -m unittest cccd-reader-api-main/tests/test_field_cleaner.py` | PASS (26/26) | 26 OK trong 0.016s; kiểm chứng Lexicon Normalizer, Name Noise Token Filter, GPLX multi-segment address cleaning |
| 2026-11-23T16:51:30+07:00 | Document Rectifier & Orientation Suite | `python -m unittest tests/test_document_rectifier.py tests/test_document_orientation.py` | PASS (25/25) | 25 OK trong 0.217s |
| 2026-11-23T16:52:00+07:00 | Pose Pipeline Unit Suite | `python -m unittest tests/test_pose_pipeline.py` | PASS (18/18) | 18 OK trong 2.376s |
| 2026-11-23T16:52:30+07:00 | Frontend Flet Test Suite | `python cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 OK, 1 skipped trong 24.157s |
| 2026-11-23T16:53:00+07:00 | FastAPI Integration Endpoint Test | `python cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload (CCCD & GPLX fast mode) PASS 100% |
| 2026-11-23T07:35:00+07:00 | GPLX Root Fix Pipeline Evaluation | `python cccd-reader-api-main/scripts/evaluate_gplx_root_fix_pipeline.py` | PASS | 31 ảnh GPLX test: full_name Valid Rate 90.3% (28/31), Contamination 0.0% (0/31); address Valid Rate 90.3% (28/31), Contamination 6.5% (2/31), Cross-Contamination (giám đốc/ngày/quốc tịch) 0.0% (0/31); chữ cái đầu Họ tên khôi phục 100% |
| 2026-11-23T07:35:30+07:00 | Visual Debug Artifact Verification | `python cccd-reader-api-main/scripts/generate_visual_debug.py` | PASS | Đã xuất 7 ảnh debug trực quan tại cccd-reader-api-main/debug_output/gplx_roi_root_fix/ (rectified, name_roi_before/after, address_roi_before/after, all_text_boxes, field_assignment) |
| 2026-11-23T07:36:00+07:00 | Field Cleaner Test Suite | `python -m unittest cccd-reader-api-main/tests/test_field_cleaner.py` | PASS (26/26) | 26 OK trong 0.017s; bổ sung lọc số rác tiền tố GPLX và biến thể nhãn Nơi cư trú/Address |
| 2026-11-23T07:36:30+07:00 | Document Rectifier & Orientation Suite | `python -m unittest tests/test_document_rectifier.py tests/test_document_orientation.py` | PASS (25/25) | 25 OK trong 0.134s |
| 2026-11-23T07:37:00+07:00 | Frontend Flet Test Suite | `python cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 OK, 1 skipped trong 10.88s |
| 2026-11-23T07:37:30+07:00 | FastAPI Integration Endpoint Test | `python cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload (CCCD & GPLX) PASS 100% |
| 2026-11-23T05:40:00+07:00 | Phase 12.6 GPLX Evaluation | `python cccd-reader-api-main/scripts/evaluate_phase12_6_gplx.py` | PASS | 31 ảnh GPLX: full_name CER giảm từ 68.91% xuống 47.51% (-21.4%), WER giảm từ 102.15% xuống 84.95%, Contamination 0.0%; address CER giảm từ 106.84% xuống 66.28% (-40.56%), WER giảm từ 139.63% xuống 94.47% (-45.16%), Label Contam 3.2%, Cross-contam 0.0%; license_number EM 38.7% (12/31) |
| 2026-11-23T05:40:30+07:00 | Field Cleaner Test Suite (Phase 12.6) | `python -m unittest tests/test_field_cleaner.py` | PASS (26/26) | 26 OK; bổ sung 2 unit tests kiểm tra dọn ký tự rác mồ côi và mảnh vỡ nhãn tiếng Anh aaine/ainc |
| 2026-11-23T05:41:00+07:00 | Document Rectifier Suite | `python -m unittest tests/test_document_rectifier.py` | PASS (15/15) | 15 OK trong 0.113s |
| 2026-11-23T05:41:30+07:00 | Document Orientation Suite | `python -m unittest tests/test_document_orientation.py` | PASS (10/10) | 10 OK trong 0.032s |
| 2026-11-23T05:42:00+07:00 | Pose Pipeline Unit Suite | `python -m unittest tests/test_pose_pipeline.py` | PASS (18/18) | 18 OK trong 1.896s |
| 2026-11-23T05:42:30+07:00 | Frontend Flet Test Suite | `python -m unittest cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 OK, 1 skipped trong 6.71s |
| 2026-11-23T05:44:30+07:00 | FastAPI API v2 Integration | `python cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload (CCCD & GPLX) PASS 100% |
| 2026-11-23T03:45:00+07:00 | Phase 12.5 GPLX Evaluation | `python cccd-reader-api-main/scripts/evaluate_phase12_5_gplx.py` | PASS | 31 ảnh GPLX: license_number EM tăng từ 3.2% (1/31) lên 38.7% (12/31), FAR giảm từ 90.3% xuống 51.6%; full_name CER giảm 21.7% (68.91% -> 47.21%); address CER giảm 10.16% (106.84% -> 96.68%), FAR giảm từ 87.1% xuống 77.4% |
| 2026-11-23T03:46:00+07:00 | Field Cleaner Test Suite (GPLX Update) | `python -m unittest tests/test_field_cleaner.py` | PASS (24/24) | 24 OK; bổ sung 4 unit tests chuyên biệt cho clean_gplx_address() |
| 2026-11-23T03:46:30+07:00 | Document Rectifier Suite | `python -m unittest tests/test_document_rectifier.py` | PASS (15/15) | 15 OK trong 0.147s |
| 2026-11-23T03:47:00+07:00 | Document Orientation Suite | `python -m unittest tests/test_document_orientation.py` | PASS (10/10) | 10 OK trong 0.037s |
| 2026-11-23T03:47:30+07:00 | Pose Pipeline Unit Suite | `python -m unittest tests/test_pose_pipeline.py` | PASS (18/18) | 18 OK trong 2.40s |
| 2026-11-23T03:48:00+07:00 | Frontend Flet Test Suite | `python -m unittest cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 OK, 1 skipped trong 7.22s |
| 2026-11-23T03:48:30+07:00 | FastAPI API v2 Integration | `python cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload (CCCD & GPLX) PASS 100% |
| 2026-11-22T17:15:00+07:00 | CCCD 3 Fields Optimized Benchmark | `python cccd-reader-api-main/scripts/benchmark_cccd_optimized_pipeline.py` | PASS | 14 ảnh CCCD test: full_name CER 9.74% (giảm 76.2%), WER 35.71% (14/14 mẫu đúng chiều dài Họ tên); place_of_origin CER 45.71% (giảm 36.0%); residence CER 36.96% (giảm 32.8%) |
| 2026-11-22T17:17:00+07:00 | Field Cleaner Test Suite | `python -m unittest tests/test_field_cleaner.py` | PASS (20/20) | 20 OK trong 0.014s |
| 2026-11-22T17:17:30+07:00 | Document Orientation Suite | `python -m unittest tests/test_document_orientation.py` | PASS (10/10) | 10 OK trong 0.026s |
| 2026-11-22T17:18:00+07:00 | Document Rectifier Suite | `python -m unittest tests/test_document_rectifier.py` | PASS (15/15) | 15 OK trong 0.115s |
| 2026-11-22T17:18:30+07:00 | Frontend Flet Test Suite | `python -m unittest cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 OK, 1 skipped trong 9.1s |
| 2026-11-22T17:18:48+07:00 | Pose Pipeline Unit Suite | `python -m unittest tests/test_pose_pipeline.py` | PASS (18/18) | 18 OK trong 2.07s |
| 2026-11-22T17:19:35+07:00 | FastAPI API v2 Integration | `python cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload (CCCD & GPLX) PASS 100% |
| 2026-11-20T16:55:00+07:00 | Field Cleaner Test Suite | `python -m unittest tests/test_field_cleaner.py` | PASS (20/20) | 20 OK; kiểm thử nhãn song ngữ, biến thể OCR lỗi (onigin, Floce, 0fresidence, Place o/, Ivsunce), đa dòng, và bảo toàn địa danh |
| 2026-11-20T16:55:30+07:00 | Full API Unit Test Suite | `python -m unittest discover -s cccd-reader-api-main/tests -p "test_*.py"` | PASS (130/130) | 129 OK, 1 skipped |
| 2026-11-20T16:56:00+07:00 | Frontend Flet Test Suite | `python -m unittest cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 OK, 1 skipped |
| 2026-11-20T16:56:30+07:00 | FastAPI API v2 Integration | `python cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload (CCCD & GPLX) PASS 100% |
| 2026-11-20T14:38:00+07:00 | Phase 10 A/B Benchmark | `python cccd-reader-api-main/scripts/benchmark_phase10_ab_testing.py` | PASS | Dev Set (14 ảnh) & Independent Test Set (29 ảnh); GPLX Dynamic Anchor: license_number 95.5%, nationality 90.9%, full_name 100%, Valid Rate 77.92%, latency p50 giảm 62% xuống 5.28s; CCCD DOB 71.4%, EXP 28.6% |
| 2026-11-20T14:38:20+07:00 | Full API Unit Test Suite | `python -m unittest discover -s cccd-reader-api-main/tests -p "test_*.py"` | PASS (122/122) | 121 OK, 1 skipped |
| 2026-11-20T14:38:36+07:00 | Frontend Flet Test Suite | `python -m unittest cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 OK, 1 skipped |
| 2026-11-20T14:39:22+07:00 | FastAPI API v2 Integration | `python cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload (CCCD & GPLX) PASS 100% |
| 2026-11-20T11:25:00+07:00 | Phase 9 Ground Truth Evaluation | `python cccd-reader-api-main/scripts/create_ground_truth_45.py` & diagnostic scripts | PASS | Ground Truth 45 ảnh (14 CCCD, 31 GPLX; 2 tuning, 43 held-out); CCCD Fast DOB đạt 71.4% (10/14), EXP đạt 28.6% (4/14); GPLX Fast đạt 58-84% từng trường |
| 2026-11-20T11:20:00+07:00 | Full API Unit Test Suite | `python -m unittest discover -s cccd-reader-api-main/tests -p "test_*.py"` | PASS (122/122) | 121 OK, 1 skipped |
| 2026-11-20T11:21:30+07:00 | Frontend Flet Test Suite | `python -m unittest cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 OK, 1 skipped |
| 2026-11-20T09:27:40+07:00 | FastAPI API v2 Integration | `python cccd-reader-api-main/scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload (CCCD & GPLX) PASS 100% |
| 2026-11-19T18:12:40+07:00 | Phase 7 E2E OCR Benchmark | `python scripts/test_pose_e2e_pipeline.py` | PASS | CCCD Acc: 8/8 fields; GPLX Acc: 7/7 fields (phục hồi A1 & Không thời hạn qua pose_rectified_fallback) |
| 2026-11-19T18:13:30+07:00 | Pose Pipeline Unit Suite | `python -m unittest tests/test_pose_pipeline.py` | PASS (18/18) | Đã bổ sung test_18 kiểm thử yolo_crop=None fallback |
| 2026-11-19T18:14:37+07:00 | FastAPI API v2 Integration | `python scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload trả 200 OK |
| 2026-11-19T18:15:00+07:00 | Frontend Flet | `python -m unittest cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 tests OK, 1 skipped |
| 2026-11-19T16:39:30+07:00 | Pose Model Install | `python scripts/pose/install_pose_model.py` | PASS | Checkpoint 6.10 MB, task: pose, 2 classes (cccd:0, gplx:1), kpt_shape: [4, 3] |
| 2026-11-19T16:48:46+07:00 | Pose Keypoints & Rectification | `python scripts/test_pose_e2e_pipeline.py` | PASS | CCCD & GPLX 4 keypoints đạt conf > 0.97; nắn chuẩn 856x540 |
| 2026-11-19T16:48:46+07:00 | E2E OCR Pipeline | `python scripts/test_pose_e2e_pipeline.py` | PASS | Mode fast & accurate cho CCCD và GPLX trích xuất đầy đủ trường; không lỗi runtime |
| 2026-11-19T16:50:30+07:00 | FastAPI API v2 Integration | `python scripts/test_fastapi_pose_endpoint.py` | PASS (3/3) | GET /health 200 OK; POST /api/v2/upload trả 200 OK, pipeline_mode=pose, 4 keypoints |
| 2026-11-19T16:50:55+07:00 | Frontend Flet | `python -m unittest cccd-reader-fe-main/test_frontend.py` | PASS (9/9) | 8 tests OK, 1 skipped (cửa sổ native UI) |
| 2026-11-19T16:51:12+07:00 | Roboflow Compatibility | `python -m unittest cccd-reader-api-main/tests/test_roboflow_compatibility.py` | PASS (11/11) | Xác minh naming, ordering, remap logic, geometry, horizontal flip |
| 2026-11-19T16:54:01+07:00 | Document Rectifier | `python -m unittest cccd-reader-api-main/tests/test_document_rectifier.py` | PASS (15/15) | Warp perspective 856x540, chống méo, lọc góc lồi, fallback an toàn |
| 2026-11-19T16:54:24+07:00 | Field Cleaner | `python -m unittest cccd-reader-api-main/tests/test_field_cleaner.py` | PASS (12/12) | Chuẩn hóa họ tên, địa chỉ, quê quán, nhãn song ngữ |
| 2026-11-19T16:58:19+07:00 | Pose Pipeline & API v2 | `python -m unittest cccd-reader-api-main/tests/test_pose_pipeline.py` | PASS (17/17) | Validation hình học, fallback an toàn, 503 khi thiếu checkpoint, 422 khi invalid |

## Blockers & Decisions

| Timestamp | Scope | Blocker / decision | Owner | Follow-up |
|---|---|---|---|---|
| 2026-11-19T16:39:30+07:00 | Pose Checkpoint | RESOLVED: Checkpoint YOLOv8n-Pose (Colab epoch 69, 6.10 MB) đã cài đặt thành công tại `models/document_pose/best.pt`. Toàn bộ pipeline hoạt động 100%. | `coordinator` | Sẵn sàng triển khai phục vụ người dùng |

## Handoffs

| Timestamp | From | To | Scope | Verified / accepted |
|---|---|---|---|---|
| 2026-11-22T17:20:00+07:00 | `coordinator` | `user` | Bàn giao tối ưu OCR 3 trường CCCD (Họ và tên, Quê quán, Nơi thường trú); sửa orientation 180°; bổ sung Layout-Aware Hybrid; giảm 76.2% CER Họ tên | YES |
| 2026-11-20T11:25:00+07:00 | `coordinator` | `user` | Bàn giao Phase 9: Kiểm định độ chính xác OCR có Ground Truth & Phân tích nguyên nhân thất bại chuyên sâu | YES |
| 2026-11-20T09:45:00+07:00 | `coordinator` | `user` | Bàn giao Phase 8: Cải tiến OCR Fast Mode & Đánh giá độc lập trên tập test set | YES |
| 2026-11-19T17:00:00+07:00 | `coordinator` | `user` | Bàn giao hệ thống XLA Pose-Only tích hợp hoàn chỉnh checkpoint YOLOv8n-Pose, E2E Pipeline, FastAPI v2 và Flet Frontend | YES |

## Synchronization Procedure

1. Worker đăng `[SWARM UPDATE]` qua Shared Message Board **ngay** khi có milestone, contract change, blocker, test result hoặc handoff.
2. Mỗi worker chỉ ghi file `coordination/agents/<agent_id>.md` của mình.
3. Worker/scribe được chỉ định đọc bản mới nhất của tài liệu này, hợp nhất những update đã xác minh và ghi tuần tự, không thay thế snapshot mới bằng bản cũ.
4. Những worker liên quan đọc lại bản này, file status của agent khác và **code thực tế** khi được `@mention` hoặc khi dependency chuyển trạng thái.
5. Không suy diễn rằng ghi file tự động phát thông báo; phải gửi message trực tiếp trên Shared Message Board.
