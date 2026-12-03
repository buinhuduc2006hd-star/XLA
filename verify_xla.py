#!/usr/bin/env python
"""verify_xla.py — Công cụ kiểm tra bàn giao dự án XLA (CCCD & GPLX Reader).

Chỉ dùng thư viện chuẩn của Python để có thể chạy ngay cả khi môi trường thiếu dependency
(khi đó script báo lỗi môi trường thay vì bị crash).

Ví dụ:
    .\\.venv\\Scripts\\python.exe verify_xla.py                 # kiểm tra tĩnh nhanh (không chạy test)
    .\\.venv\\Scripts\\python.exe verify_xla.py --full          # tĩnh + unit + integration + API + E2E
    .\\.venv\\Scripts\\python.exe verify_xla.py --full --gui-smoke   # thêm khởi động thử Flet
    .\\.venv\\Scripts\\python.exe verify_xla.py --api-url http://127.0.0.1:8000   # dùng Backend đang chạy

Tham số:
    --full              Chạy thêm unit tests, integration tests, kiểm thử API lỗi và E2E.
    --no-e2e            Với --full: bỏ qua E2E (upload ảnh thật).
    --e2e-accurate      Với --full: chạy cả mode=accurate (chậm: ~1 phút/ảnh trên CPU).
    --gui-smoke         Khởi động thử Frontend Flet ~12 giây rồi đóng.
    --api-url URL       Dùng Backend đã chạy sẵn. Mặc định script tự khởi động uvicorn tạm thời.
    --port N            Cổng cho Backend tạm thời (mặc định 8765).
    --suite-timeout S   Thời gian tối đa mỗi test suite (mặc định 900 giây).
    --json-out FILE     Ghi kết quả dạng JSON (không chứa dữ liệu cá nhân).

Mã thoát: 0 = READY/PARTIAL không có FAIL; 1 = có FAIL; 2 = BLOCKED nghiêm trọng (thiếu checkpoint/dependency).
Script KHÔNG ghi nội dung trường OCR (họ tên, số giấy tờ, ...) ra màn hình hay file.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import os
import platform
import py_compile
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API_DIR = ROOT / "cccd-reader-api-main"
FE_DIR = ROOT / "cccd-reader-fe-main"

PASS, FAIL, SKIP, BLOCKED, WARN = "PASS", "FAIL", "SKIP", "BLOCKED", "WARN"
RESULTS: list[dict] = []
SKIPPED_TESTS: list[int] = []  # số test bị skip trong từng suite


def record(group: str, name: str, status: str, detail: str = "") -> None:
    RESULTS.append({"group": group, "name": name, "status": status, "detail": detail})
    icon = {PASS: "[ OK ]", FAIL: "[FAIL]", SKIP: "[SKIP]", BLOCKED: "[BLCK]", WARN: "[WARN]"}[status]
    line = f"{icon} {group} :: {name}"
    if detail:
        line += f" — {detail}"
    print(line, flush=True)


# ----------------------------------------------------------------------------
# A. Kiểm tra tĩnh
# ----------------------------------------------------------------------------
REQUIRED_PATHS = [
    "requirements.txt",
    "README.md",
    "cccd-reader-api-main/main.py",
    "cccd-reader-api-main/schemas.py",
    "cccd-reader-api-main/services/pipeline_pose.py",
    "cccd-reader-api-main/services/document_pose_detector.py",
    "cccd-reader-api-main/services/document_rectifier.py",
    "cccd-reader-api-main/services/document_orientation.py",
    "cccd-reader-api-main/services/calibrated_rois.py",
    "cccd-reader-api-main/services/adaptive_extractor.py",
    "cccd-reader-api-main/services/field_cleaner.py",
    "cccd-reader-api-main/tests",
    "cccd-reader-api-main/scripts/pose/evaluate_pose.py",
    "cccd-reader-api-main/datasets/document_pose/card_pose.yaml",
    "cccd-reader-fe-main/main.py",
    "cccd-reader-fe-main/test_frontend.py",
]

IMPORTS = [
    ("torch", "torch"), ("torchvision", "torchvision"), ("ultralytics", "ultralytics"),
    ("easyocr", "easyocr"), ("cv2", "opencv-python"), ("numpy", "numpy"), ("PIL", "pillow"),
    ("yaml", "PyYAML"), ("fastapi", "fastapi"), ("uvicorn", "uvicorn"),
    ("multipart", "python-multipart"), ("pydantic", "pydantic"), ("httpx", "httpx"),
    ("flet", "flet"), ("flet_camera", "flet-camera"),
    ("flet_permission_handler", "flet-permission-handler"),
]


def resolve_checkpoint() -> Path:
    env = os.environ.get("POSE_MODEL_PATH")
    if env:
        return Path(env)
    return API_DIR / "models" / "document_pose" / "best.pt"


def check_static() -> None:
    g = "A.Static"
    v = sys.version_info
    if (v.major, v.minor) == (3, 12):
        record(g, "Python version", PASS, platform.python_version())
    elif v >= (3, 10):
        record(g, "Python version", WARN, f"{platform.python_version()} (khuyến nghị 3.12)")
    else:
        record(g, "Python version", FAIL, f"{platform.python_version()} < 3.10")
    record(g, "Hệ điều hành", PASS if os.name == "nt" else WARN, platform.platform())

    missing = [p for p in REQUIRED_PATHS if not (ROOT / p).exists()]
    record(g, "Cấu trúc thư mục bắt buộc", FAIL if missing else PASS,
           f"thiếu: {missing}" if missing else f"{len(REQUIRED_PATHS)} mục đủ")

    bad_imports = []
    for mod, pkg in IMPORTS:
        try:
            importlib.import_module(mod)
        except Exception as exc:  # noqa: BLE001
            bad_imports.append(f"{pkg} ({type(exc).__name__})")
    record(g, "Import dependencies", FAIL if bad_imports else PASS,
           "lỗi: " + ", ".join(bad_imports) if bad_imports else f"{len(IMPORTS)} module import được")

    # Cú pháp Python của Backend/Frontend (không sinh .pyc vào repo)
    errors = []
    files = [*API_DIR.glob("*.py"), *(API_DIR / "services").glob("*.py"), *FE_DIR.glob("*.py"), ROOT / "verify_xla.py"]
    for f in files:
        try:
            compile(f.read_text(encoding="utf-8"), str(f), "exec")
        except SyntaxError as exc:
            errors.append(f"{f.name}:{exc.lineno}: {exc.msg}")
    record(g, "Cú pháp Python", FAIL if errors else PASS, f"{len(files)} file" if not errors else "; ".join(errors))

    # Đường dẫn cứng của máy cá nhân trong mã chạy
    pat = re.compile(r"[A-Za-z]:\\\\Users\\\\|[A-Za-z]:/Users/")
    hits = []
    for f in [*API_DIR.glob("*.py"), *(API_DIR / "services").glob("*.py"), *FE_DIR.glob("main.py")]:
        if pat.search(f.read_text(encoding="utf-8", errors="ignore")):
            hits.append(f.name)
    record(g, "Không hardcode đường dẫn cá nhân", FAIL if hits else PASS, ", ".join(hits))

    # Checkpoint
    ckpt = resolve_checkpoint()
    if not ckpt.exists():
        record(g, "Checkpoint best.pt", BLOCKED,
               f"không thấy {ckpt}. Đặt file tại cccd-reader-api-main/models/document_pose/best.pt hoặc đặt POSE_MODEL_PATH")
    else:
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        record(g, "Checkpoint best.pt tồn tại", PASS, f"{ckpt.stat().st_size} bytes, sha256={sha[:16]}…")
        try:
            from ultralytics import YOLO  # type: ignore
            m = YOLO(str(ckpt))
            kpt = getattr(m.model, "kpt_shape", None)
            ok = m.task == "pose" and list(kpt or []) == [4, 3] and set(m.names.values()) == {"cccd", "gplx"}
            record(g, "Checkpoint là Pose 4 keypoints, lớp cccd/gplx", PASS if ok else FAIL,
                   f"task={m.task}, kpt_shape={kpt}, names={m.names}")
        except Exception as exc:  # noqa: BLE001
            record(g, "Checkpoint nạp được bằng ultralytics", FAIL, f"{type(exc).__name__}: {exc}")

    # EasyOCR models
    eo_dir = Path(os.environ.get("EASYOCR_MODULE_PATH", Path.home() / ".EasyOCR")) / "model"
    need = ["craft_mlt_25k.pth", "latin_g2.pth"]
    have = [n for n in need if (eo_dir / n).exists()]
    if len(have) == len(need):
        record(g, "Mô hình EasyOCR (craft, latin_g2)", PASS, str(eo_dir))
    else:
        record(g, "Mô hình EasyOCR (craft, latin_g2)", WARN,
               f"thiếu {sorted(set(need) - set(have))} trong {eo_dir}; EasyOCR sẽ tự tải ở lần chạy đầu (cần Internet và quyền ghi)")


# ----------------------------------------------------------------------------
# B. Unit tests / integration tests
# ----------------------------------------------------------------------------
UNIT_SUITES = [
    ("test_field_cleaner", "OCR Field Cleaner"),
    ("test_cccd_extractor", "CCCD extractor"),
    ("test_document_rectifier", "Rectifier"),
    ("test_document_orientation", "Orientation"),
    ("test_pose_pipeline", "Pose pipeline"),
    ("test_roboflow_compatibility", "Roboflow keypoint compat"),
    ("test_concurrency", "Concurrency / InferencePool"),
]
INTEGRATION_SUITES = [("test_integration_v2", "Backend API v2 (ảnh thật)")]


def run_unittest(module: str, cwd: Path, timeout: int) -> tuple[str, str]:
    cmd = [sys.executable, "-m", "unittest", module]
    return _run_and_parse(cmd, cwd, timeout)


def _run_and_parse(cmd: list[str], cwd: Path, timeout: int) -> tuple[str, str]:
    try:
        p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return FAIL, f"timeout >{timeout}s"
    out = (p.stdout or "") + "\n" + (p.stderr or "")
    m = re.search(r"Ran (\d+) tests? in ([\d.]+)s", out)
    if not m:
        tail = " | ".join([ln for ln in out.splitlines() if ln.strip()][-2:])
        return FAIL, f"không chạy được: {tail[:200]}"
    ran = int(m.group(1))
    fails = int((re.search(r"failures=(\d+)", out) or [0, 0])[1])
    errs = int((re.search(r"errors=(\d+)", out) or [0, 0])[1])
    skipped = int((re.search(r"skipped=(\d+)", out) or [0, 0])[1])
    passed = max(0, ran - fails - errs - skipped)
    SKIPPED_TESTS.append(skipped)
    detail = f"ran={ran} passed={passed} failed={fails} errors={errs} skipped={skipped} ({m.group(2)}s)"
    if p.returncode != 0:
        return FAIL, detail
    return (SKIP if ran == 0 or passed == 0 else PASS), detail


def _run_script_pass_fail(cmd: list[str], timeout: int) -> tuple[str, str]:
    try:
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return FAIL, f"timeout >{timeout}s"
    out = (p.stdout or "") + "\n" + (p.stderr or "")
    n_ok, n_bad = len(re.findall(r"\[PASS\]", out)), len(re.findall(r"\[FAIL\]", out))
    st = PASS if p.returncode == 0 and n_bad == 0 and n_ok > 0 else FAIL
    return st, f"[PASS]={n_ok} [FAIL]={n_bad} exit={p.returncode}"


def check_tests(timeout: int) -> None:
    for mod, label in UNIT_SUITES:
        st, d = run_unittest(f"tests.{mod}", API_DIR, timeout)
        record("B.Unit", f"{mod} ({label})", st, d)
    for mod, label in INTEGRATION_SUITES:
        st, d = run_unittest(f"tests.{mod}", API_DIR, timeout)
        record("C.Integration", f"{mod} ({label})", st, d)
    # Script E2E bằng TestClient (cần checkpoint + ảnh mẫu)
    if not resolve_checkpoint().exists() or not sample_images():
        record("C.Integration", "test_fastapi_pose_endpoint.py (/health + /api/v2/upload)", BLOCKED,
               "thiếu checkpoint best.pt hoặc ảnh mẫu test")
    else:
        st, d = _run_script_pass_fail([sys.executable, str(API_DIR / "scripts" / "test_fastapi_pose_endpoint.py")], timeout)
        record("C.Integration", "test_fastapi_pose_endpoint.py (/health + /api/v2/upload)", st, d)
    # Frontend (có phần tích hợp với Backend qua TestClient)
    st, d = _run_and_parse([sys.executable, str(FE_DIR / "test_frontend.py")], ROOT, timeout)
    record("B.Unit", "test_frontend (Flet UI + tích hợp)", st, d)


# ----------------------------------------------------------------------------
# C/D. API + E2E
# ----------------------------------------------------------------------------
def http(method: str, url: str, data: bytes | None = None, headers: dict | None = None, timeout: int = 400):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as exc:  # noqa: BLE001
        return -1, str(exc).encode()


def multipart(filename: str, content: bytes, fields: dict[str, str], ctype: str = "image/jpeg"):
    b = uuid.uuid4().hex
    buf = io.BytesIO()
    for k, v in fields.items():
        buf.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    buf.write(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
              f"Content-Type: {ctype}\r\n\r\n".encode())
    buf.write(content)
    buf.write(f"\r\n--{b}--\r\n".encode())
    return buf.getvalue(), {"Content-Type": f"multipart/form-data; boundary={b}"}


def upload(base: str, name: str, content: bytes, mode="fast", doc="auto", timeout=400):
    body, hdr = multipart(name, content, {"mode": mode, "document_type": doc})
    st, raw = http("POST", base + "/api/v2/upload", body, hdr, timeout)
    try:
        return st, json.loads(raw.decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        return st, {}


def start_backend(port: int):
    env = dict(os.environ)
    log = open(ROOT / "verify_xla_backend.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--app-dir", str(API_DIR),
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 240
    while time.time() < deadline:
        if proc.poll() is not None:
            return proc, base, False
        st, _ = http("GET", base + "/health", timeout=3)
        if st == 200:
            return proc, base, True
        time.sleep(2)
    return proc, base, False


def sample_images() -> dict[str, Path]:
    found: dict[str, Path] = {}
    d = API_DIR / "datasets" / "document_pose" / "images" / "test"
    if d.exists():
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png") and f.name.startswith("cccd") and "cccd" not in found:
                found["cccd"] = f
            if f.suffix.lower() in (".jpg", ".jpeg", ".png") and f.name.startswith("gplx") and "gplx" not in found:
                found["gplx"] = f
    return found


def check_api(base: str, e2e: bool, accurate: bool) -> None:
    g = "C.API"
    st, raw = http("GET", base + "/health")
    ok = st == 200 and b'"ok"' in raw
    record(g, "GET /health", PASS if ok else FAIL, f"HTTP {st}")
    st, _ = http("GET", base + "/docs")
    record(g, "GET /docs", PASS if st == 200 else FAIL, f"HTTP {st}")

    cases = [
        ("Đuôi file không hỗ trợ (.txt) → 400", "a.txt", b"hello", "text/plain", 400),
        ("File rỗng → 400", "e.jpg", b"", "image/jpeg", 400),
        ("Magic bytes giả → 400", "f.jpg", b"NOT_A_JPEG_CONTENT_1234567890", "image/jpeg", 400),
    ]
    for label, fn, content, ct, expect in cases:
        body, hdr = multipart(fn, content, {"mode": "fast", "document_type": "auto"}, ct)
        s, _ = http("POST", base + "/api/v2/upload", body, hdr)
        record(g, label, PASS if s == expect else FAIL, f"HTTP {s}")
    big = b"\xff\xd8\xff\xe0" + b"\x00" * (15 * 1024 * 1024 + 4096)
    body, hdr = multipart("big.jpg", big, {"mode": "fast", "document_type": "auto"})
    s, _ = http("POST", base + "/api/v2/upload", body, hdr)
    record(g, "File >15MB → 413", PASS if s == 413 else FAIL, f"HTTP {s}")
    body, hdr = multipart("x.jpg", b"\xff\xd8\xff" + b"0" * 64, {"mode": "bad", "document_type": "auto"})
    s, _ = http("POST", base + "/api/v2/upload", body, hdr)
    record(g, "Tham số mode không hợp lệ → 400/422", PASS if s in (400, 422) else FAIL, f"HTTP {s}")

    g = "D.E2E"
    if not e2e:
        record(g, "Upload ảnh thật", SKIP, "bị tắt (--no-e2e)")
        return
    if not resolve_checkpoint().exists():
        record(g, "Upload ảnh thật", BLOCKED, "thiếu checkpoint best.pt")
        return
    imgs = sample_images()
    if not imgs:
        record(g, "Upload ảnh thật", BLOCKED,
               "không có ảnh trong cccd-reader-api-main/datasets/document_pose/images/test (ảnh giấy tờ không phân phối công khai)")
        return
    modes = ["fast"] + (["accurate"] if accurate else [])
    for doc, path in imgs.items():
        for mode in modes:
            t0 = time.time()
            s, js = upload(base, path.name, path.read_bytes(), mode, doc)
            if s != 200 or not js.get("success"):
                record(g, f"{doc.upper()} {mode}", FAIL, f"HTTP {s}, error_code={js.get('error_code')}")
                continue
            fields = js.get("fields") or {}
            filled = sum(1 for v in fields.values() if isinstance(v, dict) and v.get("value"))
            valid = sum(1 for v in fields.values() if isinstance(v, dict) and v.get("valid"))
            good = js.get("document_type") == doc and js.get("pipeline_mode") == "pose" and filled >= 4
            record(g, f"{doc.upper()} {mode}", PASS if good else FAIL,
                   f"type={js.get('document_type')} pipeline={js.get('pipeline_mode')} "
                   f"fields={len(fields)} extracted={filled} valid={valid} ({time.time() - t0:.1f}s)")
    if not accurate:
        record(g, "Mode accurate", SKIP, "dùng --e2e-accurate để chạy (chậm)")


def check_gui_smoke() -> None:
    g = "D.Flet"
    try:
        p = subprocess.Popen([sys.executable, str(FE_DIR / "main.py")], cwd=str(ROOT),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except Exception as exc:  # noqa: BLE001
        record(g, "Khởi động Frontend", FAIL, str(exc))
        return
    time.sleep(12)
    alive = p.poll() is None
    if alive:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
    record(g, "Khởi động Frontend Flet (12s)", PASS if alive else FAIL,
           "tiến trình chạy ổn định" if alive else f"thoát sớm, exit={p.returncode}")
    record(g, "Chỉnh sửa trường & sao chép JSON", SKIP, "cần thao tác thủ công trên cửa sổ; logic được phủ bởi test_frontend")


# ----------------------------------------------------------------------------
def summarize(json_out: str | None) -> int:
    counts = {k: sum(1 for r in RESULTS if r["status"] == k) for k in (PASS, FAIL, SKIP, BLOCKED, WARN)}
    print("\n" + "=" * 72)
    print(f"TỔNG KẾT: PASS={counts[PASS]}  FAIL={counts[FAIL]}  SKIP={counts[SKIP]}  "
          f"BLOCKED={counts[BLOCKED]}  WARN={counts[WARN]}")
    critical_blocked = any(r["status"] == BLOCKED and "Checkpoint" in r["name"] for r in RESULTS) or any(
        r["status"] == FAIL and r["name"] == "Import dependencies" for r in RESULTS)
    if counts[FAIL]:
        verdict, code = "NOT READY (có FAIL)", 1
    elif critical_blocked:
        verdict, code = "BLOCKED (thiếu checkpoint/dependency)", 2
    elif counts[BLOCKED] or counts[SKIP] or sum(SKIPPED_TESTS):
        verdict, code = "PARTIAL (một số hạng mục BLOCKED/SKIP)", 0
    else:
        verdict, code = "READY", 0
    print(f"TRẠNG THÁI SẴN SÀNG: {verdict}")
    print("=" * 72)
    if json_out:
        Path(json_out).write_text(json.dumps(
            {"python": platform.python_version(), "os": platform.platform(),
             "verdict": verdict, "counts": counts, "results": RESULTS}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"Đã ghi {json_out}")
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--e2e-accurate", action="store_true")
    ap.add_argument("--gui-smoke", action="store_true")
    ap.add_argument("--api-url", default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--suite-timeout", type=int, default=900)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    print(f"XLA verify — Python {platform.python_version()} — {platform.platform()}")
    check_static()

    if a.full:
        check_tests(a.suite_timeout)
        proc = None
        base = a.api_url.rstrip("/") if a.api_url else None
        if base is None:
            if any(r["status"] in (FAIL, BLOCKED) and r["group"] == "A.Static" and
                   ("Import" in r["name"] or "Checkpoint" in r["name"]) for r in RESULTS):
                record("C.API", "Khởi động Backend", BLOCKED, "thiếu dependency hoặc checkpoint")
            else:
                proc, base, up = start_backend(a.port)
                record("C.API", "Khởi động Backend (uvicorn tạm thời)", PASS if up else FAIL,
                       base if up else "xem verify_xla_backend.log")
                if not up:
                    base = None
        else:
            st, _ = http("GET", base + "/health", timeout=5)
            record("C.API", "Backend đang chạy", PASS if st == 200 else FAIL, f"{base} HTTP {st}")
            if st != 200:
                base = None
        try:
            if base:
                check_api(base, e2e=not a.no_e2e, accurate=a.e2e_accurate)
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if a.gui_smoke:
            check_gui_smoke()
    else:
        st, _ = http("GET", (a.api_url or "http://127.0.0.1:8000").rstrip("/") + "/health", timeout=3)
        record("C.API", "GET /health (Backend đang chạy?)", PASS if st == 200 else SKIP,
               "Backend phản hồi" if st == 200 else "Backend không chạy — dùng --full để tự khởi động")
        if a.gui_smoke:
            check_gui_smoke()
    return summarize(a.json_out)


if __name__ == "__main__":
    sys.exit(main())
