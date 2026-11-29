"""Regression Tests cho Field Cleaner & Validation Semantics (Nhiệm vụ 6 - P1 Fix).

Bao gồm 12 kịch bản thử nghiệm sử dụng dữ liệu tổng hợp (Synthetic Data):
1. Tên có nhãn tiếng Anh đứng trước.
2. Tên có dấu tiếng Việt.
3. Tên dài nhiều từ.
4. Chuỗi 'LEN / NAMNE ...'.
5. Quê quán chứa 'Place oÍ origin'.
6. Thường trú chứa 'Placo of residence'.
7. Nhãn và giá trị nằm cùng một dòng.
8. Nhãn và giá trị nằm trên hai dòng.
9. Địa chỉ nhiều dòng.
10. Trường rỗng.
11. Chuỗi sạch không bị thay đổi.
12. Tránh xóa nhầm các từ hợp lệ trong tên/địa chỉ.

Tuân thủ nghiêm ngặt: Tuyệt đối không chứa PII thật của công dân trong code test.
"""

from __future__ import annotations

import sys
from pathlib import Path

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

import unittest
from dataclasses import dataclass

from services.field_cleaner import (
    clean_full_name,
    clean_place_of_origin,
    clean_residence,
    clean_gplx_address,
    has_label_contamination,
)
from services.adaptive_extractor import (
    validate_full_name,
    validate_place_of_origin,
    validate_residence,
    validate_address,
    validate_id_number,
    validate_license_number,
    validate_date,
)
from services.calibrated_rois import (
    _extract_gplx_license_from_text,
    _parse_date_with_calendar_check,
)


@dataclass
class MockOcrLine:
    text: str
    y_min: float = 0.0
    y_max: float = 0.0
    confidence: float = 0.95


class TestFieldCleanerSynthetic(unittest.TestCase):
    """Bộ kiểm thử hồi quy 12 kịch bản tổng hợp theo yêu cầu Nhiệm vụ 6."""

    # -----------------------------------------------------------------------
    # 1. Tên có nhãn tiếng Anh đứng trước
    # -----------------------------------------------------------------------
    def test_01_name_with_english_label_prefix(self):
        raw = "Full name NGUYỄN VĂN AN"
        cleaned, raw_out, is_clean = clean_full_name(raw)
        self.assertEqual(cleaned, "NGUYỄN VĂN AN")
        self.assertEqual(raw_out, raw)
        self.assertTrue(is_clean)
        self.assertTrue(validate_full_name(cleaned))

    # -----------------------------------------------------------------------
    # 2. Tên có dấu tiếng Việt
    # -----------------------------------------------------------------------
    def test_02_name_with_vietnamese_diacritics(self):
        raw = "VŨ NGỌC BẢO"
        cleaned, raw_out, is_clean = clean_full_name(raw)
        self.assertEqual(cleaned, "VŨ NGỌC BẢO")
        self.assertTrue(is_clean)
        self.assertTrue(validate_full_name(cleaned))

        raw_female = "ĐẶNG THỊ KIM NGÂN"
        cleaned_f, _, is_clean_f = clean_full_name(raw_female)
        self.assertEqual(cleaned_f, "ĐẶNG THỊ KIM NGÂN")
        self.assertTrue(is_clean_f)
        self.assertTrue(validate_full_name(cleaned_f))

    # -----------------------------------------------------------------------
    # 3. Tên dài nhiều từ
    # -----------------------------------------------------------------------
    def test_03_name_long_multi_word(self):
        raw = "NGUYỄN HOÀNG GIA BẢO PHÚC THỊNH"
        cleaned, _, is_clean = clean_full_name(raw)
        self.assertEqual(cleaned, "NGUYỄN HOÀNG GIA BẢO PHÚC THỊNH")
        self.assertTrue(is_clean)
        self.assertTrue(validate_full_name(cleaned))

    # -----------------------------------------------------------------------
    # 4. Chuỗi 'LEN / NAMNE ...'
    # -----------------------------------------------------------------------
    def test_04_name_with_len_namne_corruption(self):
        raw = "LEN / NAMNE VŨ NGOC BẢO"
        # Trước khi làm sạch, validator PHẢI trả về False
        self.assertFalse(validate_full_name(raw))
        self.assertTrue(has_label_contamination("full_name", raw))

        cleaned, raw_out, is_clean = clean_full_name(raw)
        self.assertEqual(cleaned, "VŨ NGOC BẢO")
        self.assertEqual(raw_out, raw)
        self.assertTrue(is_clean)
        # Sau khi làm sạch, validator PHẢI trả về True
        self.assertTrue(validate_full_name(cleaned))
        self.assertFalse(has_label_contamination("full_name", cleaned))

    # -----------------------------------------------------------------------
    # 5. Quê quán chứa 'Place oÍ origin'
    # -----------------------------------------------------------------------
    def test_05_origin_with_place_oi_origin(self):
        raw = "Que 1 Place oÍ origin Nam Chinh, Nam Sách Hải Dương quan"
        # Trước khi làm sạch, validator PHẢI trả về False
        self.assertFalse(validate_place_of_origin(raw))
        self.assertTrue(has_label_contamination("place_of_origin", raw))

        cleaned, raw_out, is_clean = clean_place_of_origin(raw)
        self.assertEqual(cleaned, "Nam Chinh, Nam Sách Hải Dương")
        self.assertEqual(raw_out, raw)
        self.assertTrue(is_clean)
        self.assertTrue(validate_place_of_origin(cleaned))

    # -----------------------------------------------------------------------
    # 6. Thường trú chứa 'Placo of residence'
    # -----------------------------------------------------------------------
    def test_06_residence_with_placo_of_residence(self):
        raw = "J trú / Placo of residence Thôn Bi Đông, L Nam Chinh Nam Sách, Hải Dương"
        # Trước khi làm sạch, validator PHẢI trả về False
        self.assertFalse(validate_residence(raw))
        self.assertTrue(has_label_contamination("residence", raw))

        cleaned, raw_out, is_clean = clean_residence(raw)
        self.assertEqual(cleaned, "Thôn Bi Đông, Nam Chinh Nam Sách, Hải Dương")
        self.assertEqual(raw_out, raw)
        self.assertTrue(is_clean)
        self.assertTrue(validate_residence(cleaned))

    # -----------------------------------------------------------------------
    # 7. Nhãn và giá trị nằm cùng một dòng
    # -----------------------------------------------------------------------
    def test_07_label_and_value_on_same_line(self):
        raw_name = "Họ và tên: TRẦN VĂN MINH"
        cleaned_name, _, is_clean_name = clean_full_name(raw_name)
        self.assertEqual(cleaned_name, "TRẦN VĂN MINH")
        self.assertTrue(is_clean_name)
        self.assertTrue(validate_full_name(cleaned_name))

        raw_orig = "Quê quán: Xã Tân Bình, Huyện Vĩnh Cửu, Đồng Nai"
        cleaned_orig, _, is_clean_orig = clean_place_of_origin(raw_orig)
        self.assertEqual(cleaned_orig, "Xã Tân Bình, Huyện Vĩnh Cửu, Đồng Nai")
        self.assertTrue(is_clean_orig)
        self.assertTrue(validate_place_of_origin(cleaned_orig))

    # -----------------------------------------------------------------------
    # 8. Nhãn và giá trị nằm trên hai dòng
    # -----------------------------------------------------------------------
    def test_08_label_and_value_on_two_lines(self):
        lines = [
            MockOcrLine(text="Họ và tên / Full name", y_min=0.45, y_max=0.50),
            MockOcrLine(text="TRẦN THỊ HỒNG", y_min=0.52, y_max=0.58),
        ]
        raw_combined = "Họ và tên / Full name TRẦN THỊ HỒNG"
        cleaned, raw_out, is_clean = clean_full_name(raw_combined, lines=lines)
        self.assertEqual(cleaned, "TRẦN THỊ HỒNG")
        self.assertTrue(is_clean)
        self.assertTrue(validate_full_name(cleaned))

    # -----------------------------------------------------------------------
    # 9. Địa chỉ nhiều dòng
    # -----------------------------------------------------------------------
    def test_09_multi_line_address(self):
        lines = [
            MockOcrLine(text="Số 123 Đường Nguyễn Trãi", y_min=0.81, y_max=0.86),
            MockOcrLine(text="Phường 2, Quận 5, TP. Hồ Chí Minh", y_min=0.88, y_max=0.94),
        ]
        raw_combined = "Số 123 Đường Nguyễn Trãi, Phường 2, Quận 5, TP. Hồ Chí Minh"
        cleaned, raw_out, is_clean = clean_residence(raw_combined, lines=lines)
        self.assertEqual(cleaned, "Số 123 Đường Nguyễn Trãi, Phường 2, Quận 5, TP. Hồ Chí Minh")
        self.assertTrue(is_clean)
        self.assertTrue(validate_residence(cleaned))

    # -----------------------------------------------------------------------
    # 10. Trường rỗng
    # -----------------------------------------------------------------------
    def test_10_empty_fields(self):
        for empty_val in [None, "", "   "]:
            c_name, r_name, ok_name = clean_full_name(empty_val)
            self.assertIsNone(c_name)
            self.assertFalse(validate_full_name(c_name))

            c_orig, r_orig, ok_orig = clean_place_of_origin(empty_val)
            self.assertIsNone(c_orig)
            self.assertFalse(validate_place_of_origin(c_orig))

            c_res, r_res, ok_res = clean_residence(empty_val)
            self.assertIsNone(c_res)
            self.assertFalse(validate_residence(c_res))

    # -----------------------------------------------------------------------
    # 11. Chuỗi sạch không bị thay đổi
    # -----------------------------------------------------------------------
    def test_11_clean_strings_unaltered(self):
        clean_name = "PHẠM QUANG HUY"
        c_name, _, ok_name = clean_full_name(clean_name)
        self.assertEqual(c_name, clean_name)
        self.assertTrue(ok_name)

        clean_orig = "Xã Đông Kết, Huyện Khoái Châu, Hưng Yên"
        c_orig, _, ok_orig = clean_place_of_origin(clean_orig)
        self.assertEqual(c_orig, clean_orig)
        self.assertTrue(ok_orig)

        clean_res = "Thôn 3, Xã Quảng Tâm, Huyện Tuy Đức, Đắk Nông"
        c_res, _, ok_res = clean_residence(clean_res)
        self.assertEqual(c_res, clean_res)
        self.assertTrue(ok_res)

    # -----------------------------------------------------------------------
    # 12. Tránh xóa nhầm các từ hợp lệ trong tên / địa chỉ
    # -----------------------------------------------------------------------
    def test_12_preserve_legitimate_tokens(self):
        # Tên người chứa các từ 'HỒ' (họ Hồ) hoặc 'NAM' (tên Nam)
        name_with_ho_nam = "HỒ VĂN NAM"
        c1, _, ok1 = clean_full_name(name_with_ho_nam)
        self.assertEqual(c1, "HỒ VĂN NAM")
        self.assertTrue(ok1)
        self.assertTrue(validate_full_name(c1))

        # Tên người chứa từ 'QUÊ'
        name_with_que = "ĐỖ VĂN QUÊ"
        c2, _, ok2 = clean_full_name(name_with_que)
        self.assertEqual(c2, "ĐỖ VĂN QUÊ")
        self.assertTrue(ok2)
        self.assertTrue(validate_full_name(c2))

        # Địa danh chứa chữ 'Quê' hoặc 'Quán' hợp lệ
        place_with_que = "Xã Quê Mỹ, Huyện Thăng Bình, Quảng Nam"
        c3, _, ok3 = clean_place_of_origin(place_with_que)
        self.assertEqual(c3, "Xã Quê Mỹ, Huyện Thăng Bình, Quảng Nam")
        self.assertTrue(ok3)
        self.assertTrue(validate_place_of_origin(c3))

        # Địa danh chứa chữ 'Quán'
        place_with_quan = "Thị trấn Quán Hành, Huyện Nghi Lộc, Nghệ An"
        c4, _, ok4 = clean_place_of_origin(place_with_quan)
        self.assertEqual(c4, "Thị trấn Quán Hành, Huyện Nghi Lộc, Nghệ An")
        self.assertTrue(ok4)
        self.assertTrue(validate_place_of_origin(c4))

    # -----------------------------------------------------------------------
    # 13. Quê quán: nhãn tiếng Việt và tiếng Anh cùng một dòng
    # -----------------------------------------------------------------------
    def test_13_origin_bilingual_same_line(self):
        raw = "Quê quán / Place of origin: Xã Tân Bình, Huyện Vĩnh Cửu, Đồng Nai"
        self.assertTrue(has_label_contamination("place_of_origin", raw))
        self.assertFalse(validate_place_of_origin(raw))

        cleaned, raw_out, is_clean = clean_place_of_origin(raw)
        self.assertEqual(cleaned, "Xã Tân Bình, Huyện Vĩnh Cửu, Đồng Nai")
        self.assertEqual(raw_out, raw)
        self.assertTrue(is_clean)
        self.assertFalse(has_label_contamination("place_of_origin", cleaned))
        self.assertTrue(validate_place_of_origin(cleaned))

    # -----------------------------------------------------------------------
    # 14. Thường trú: nhãn tiếng Việt và tiếng Anh cùng một dòng
    # -----------------------------------------------------------------------
    def test_14_residence_bilingual_same_line(self):
        raw = "Nơi thường trú / Place of residence: Số 123 Đường Nguyễn Trãi, Phường 2, Quận 5, TP. Hồ Chí Minh"
        self.assertTrue(has_label_contamination("residence", raw))
        self.assertFalse(validate_residence(raw))

        cleaned, raw_out, is_clean = clean_residence(raw)
        self.assertEqual(cleaned, "Số 123 Đường Nguyễn Trãi, Phường 2, Quận 5, TP. Hồ Chí Minh")
        self.assertEqual(raw_out, raw)
        self.assertTrue(is_clean)
        self.assertFalse(has_label_contamination("residence", cleaned))
        self.assertTrue(validate_residence(cleaned))

    # -----------------------------------------------------------------------
    # 15. Biến thể OCR lỗi của nhãn Quê quán
    # -----------------------------------------------------------------------
    def test_15_origin_noisy_ocr_variants(self):
        cases = [
            ("Qué quan / Place %f Nam Chính, Nam Sách, Hải Dương", "Nam Chính, Nam Sách, Hải Dương"),
            ("Que 1 Place oÍ ongin Nam Chinh, Nam Sách Hải Dương quán", "Nam Chinh, Nam Sách Hải Dương"),
            ("Place of origin: Xã Gia Tân, Huyện Gia Lộc, Hải Dương", "Xã Gia Tân, Huyện Gia Lộc, Hải Dương"),
            ("Floce of origin Xã An Bình, Nam Sách, Hải Dương", "Xã An Bình, Nam Sách, Hải Dương"),
        ]
        for raw, expected in cases:
            self.assertTrue(has_label_contamination("place_of_origin", raw), f"Failed to detect contam: {raw}")
            cleaned, raw_out, is_clean = clean_place_of_origin(raw)
            self.assertEqual(cleaned, expected)
            self.assertEqual(raw_out, raw)
            self.assertTrue(is_clean)
            self.assertFalse(has_label_contamination("place_of_origin", cleaned))
            self.assertTrue(validate_place_of_origin(cleaned))

    # -----------------------------------------------------------------------
    # 16. Biến thể OCR lỗi của nhãn Nơi thường trú
    # -----------------------------------------------------------------------
    def test_16_residence_noisy_ocr_variants(self):
        cases = [
            ("Place o/ residence: Thôn Bich Đông Sach Hải Dưong", "Thôn Bich Đông Sach Hải Dưong"),
            ("Piace of residence: Thôn Bịch Đông", "Thôn Bịch Đông"),
            ("ù/ Placo 0/ Ivsunce  Thôn Bich Đông", "Thôn Bich Đông"),
            ("0fresidence Thôn Bich Đông", "Thôn Bich Đông"),
            ("Place of residence Thón Bjch Đ", "Thón Bjch Đ"),
        ]
        for raw, expected in cases:
            self.assertTrue(has_label_contamination("residence", raw), f"Failed to detect contam: {raw}")
            cleaned, raw_out, is_clean = clean_residence(raw)
            self.assertEqual(cleaned, expected)
            self.assertEqual(raw_out, raw)
            self.assertTrue(is_clean)
            self.assertFalse(has_label_contamination("residence", cleaned))
            self.assertTrue(validate_residence(cleaned))

    # -----------------------------------------------------------------------
    # 17. Nhãn và giá trị nằm trên các dòng OCR riêng (Mock lines)
    # -----------------------------------------------------------------------
    def test_17_labels_on_separate_lines_with_mock_lines(self):
        # Quê quán với bleed Giới tính/Quốc tịch ở các dòng trước
        lines_orig = [
            MockOcrLine("Gloi unh / Sex"),
            MockOcrLine("Nam"),
            MockOcrLine("viel Nam"),
            MockOcrLine("Qué quan / Place %f"),
            MockOcrLine("Nam Chinh Nam"),
            MockOcrLine("Hải Dương"),
        ]
        raw_orig = " ".join(l.text for l in lines_orig)
        cleaned_orig, raw_out_orig, is_clean_orig = clean_place_of_origin(raw_orig, lines=lines_orig)
        self.assertEqual(cleaned_orig, "Nam Chinh Nam Hải Dương")
        self.assertEqual(raw_out_orig, raw_orig)
        self.assertTrue(is_clean_orig)
        self.assertFalse(has_label_contamination("place_of_origin", cleaned_orig))
        self.assertTrue(validate_place_of_origin(cleaned_orig))

        # Thường trú với nhãn dòng đầu và số bleed hạn dùng ở giữa/cuối
        lines_res = [
            MockOcrLine("Place o/ residence: Thôn Bich Đông"),
            MockOcrLine("Sach"),
            MockOcrLine("Hải Dưong"),
            MockOcrLine("031"),
            MockOcrLine("Chinh"),
            MockOcrLine("Nam Sách, Hải Dương"),
        ]
        raw_res = ", ".join(l.text for l in lines_res)
        cleaned_res, raw_out_res, is_clean_res = clean_residence(raw_res, lines=lines_res)
        self.assertEqual(cleaned_res, "Thôn Bich Đông, Sach, Hải Dưong, Chinh, Nam Sách, Hải Dương")
        self.assertEqual(raw_out_res, raw_res)
        self.assertTrue(is_clean_res)
        self.assertFalse(has_label_contamination("residence", cleaned_res))
        self.assertTrue(validate_residence(cleaned_res))

    # -----------------------------------------------------------------------
    # 18. Bảo vệ toàn vẹn các địa danh thực tế có từ Quê, Quán, Nơi
    # -----------------------------------------------------------------------
    def test_18_preserve_all_legitimate_place_names(self):
        legitimate_places = [
            ("place_of_origin", "Xã Quê Mỹ, Huyện Thăng Bình, Quảng Nam"),
            ("place_of_origin", "Thị trấn Quán Hành, Huyện Nghi Lộc, Nghệ An"),
            ("place_of_origin", "Phường Quán Bàu, Thành phố Vinh, Nghệ An"),
            ("place_of_origin", "Phố Quán Sứ, Quận Hoàn Kiếm, Hà Nội"),
            ("place_of_origin", "Xã Nơi Sơn, Huyện Lục Nam, Bắc Giang"),
            ("residence", "Thôn Nơi, Xã Đức Hòa, Huyện Sóc Sơn, Hà Nội"),
            ("residence", "Số 15 Phố Quán Thánh, Phường Quán Thánh, Quận Ba Đình, Hà Nội"),
        ]
        for fld, addr in legitimate_places:
            self.assertFalse(has_label_contamination(fld, addr), f"False contamination on: {addr}")
            if fld == "place_of_origin":
                c, r, ok = clean_place_of_origin(addr)
                self.assertEqual(c, addr)
                self.assertTrue(ok)
                self.assertTrue(validate_place_of_origin(c))
            else:
                c, r, ok = clean_residence(addr)
                self.assertEqual(c, addr)
                self.assertTrue(ok)
                self.assertTrue(validate_residence(c))

    # -----------------------------------------------------------------------
    # 19. Kiểm tra tính nghiêm ngặt của has_label_contamination
    # -----------------------------------------------------------------------
    def test_19_strict_label_contamination_rejection(self):
        contaminated_origins = [
            "PLACE OF ORIGIN",
            "Quê quán",
            "Que 1",
            "Place oÍ origin",
            "Place %f Nam Chính",
            "origin Nam Chính",
        ]
        for val in contaminated_origins:
            self.assertTrue(has_label_contamination("place_of_origin", val), f"Missed: {val}")
            self.assertFalse(validate_place_of_origin(val), f"Should not validate: {val}")

        contaminated_residences = [
            "PLACE OF RESIDENCE",
            "Nơi thường trú",
            "0fresidence Thôn Bich",
            "Place o/ residence",
            "J trú / Placo of residence",
            "residence Hà Nội",
        ]
        for val in contaminated_residences:
            self.assertTrue(has_label_contamination("residence", val), f"Missed: {val}")
            self.assertFalse(validate_residence(val), f"Should not validate: {val}")

    # -----------------------------------------------------------------------
    # 20. Không được trả về valid=True nếu value còn nhiễm bẩn
    # -----------------------------------------------------------------------
    def test_20_validation_never_true_if_contaminated(self):
        dirty_val = "Place of origin: Nam Chính, Nam Sách, Hải Dương"
        self.assertFalse(validate_place_of_origin(dirty_val))
        cleaned, _, is_clean = clean_place_of_origin(dirty_val)
        self.assertTrue(is_clean)
        self.assertTrue(validate_place_of_origin(cleaned))

    # -----------------------------------------------------------------------
    # 21. GPLX: Làm sạch nhãn Nơi cư trú / Address
    # -----------------------------------------------------------------------
    def test_21_gplx_address_with_label_prefix(self):
        raw = "Nơi cư trú / Address: X. Nam Chính, H. Nam Sách, T. Hải Dương"
        cleaned, _, is_clean = clean_gplx_address(raw)
        self.assertEqual(cleaned, "X. Nam Chính, H. Nam Sách, T. Hải Dương")
        self.assertTrue(is_clean)
        self.assertTrue(validate_address(cleaned))

    # -----------------------------------------------------------------------
    # 22. GPLX: Loại bỏ bleed dòng ngày cấp phía đuôi
    # -----------------------------------------------------------------------
    def test_22_gplx_address_strip_date_suffix(self):
        raw = "X. Nam Chính, Nam Sách, Hải Dương ngày 20 tháng 08 năm 2024"
        cleaned, _, is_clean = clean_gplx_address(raw)
        self.assertEqual(cleaned, "X. Nam Chính, Nam Sách, Hải Dương")
        self.assertTrue(is_clean)
        self.assertTrue(validate_address(cleaned))

    # -----------------------------------------------------------------------
    # 23. GPLX: Loại bỏ chức danh người ký KT. GIÁM ĐỐC
    # -----------------------------------------------------------------------
    def test_23_gplx_address_strip_signature_title(self):
        raw = "X. Nam Chính, Nam Sách, Hải Dương KT. GIÁM ĐỐC"
        cleaned, _, is_clean = clean_gplx_address(raw)
        self.assertEqual(cleaned, "X. Nam Chính, Nam Sách, Hải Dương")
        self.assertTrue(is_clean)
        self.assertTrue(validate_address(cleaned))

    # -----------------------------------------------------------------------
    # 24. GPLX: Bảo tồn tuyệt đối địa danh có chứa từ 'Nam'
    # -----------------------------------------------------------------------
    def test_24_gplx_address_preserve_nam_placenames(self):
        raw = "Nơi cư trú: Xã Nam Chính, Huyện Nam Sách, Tỉnh Hải Dương"
        cleaned, _, is_clean = clean_gplx_address(raw)
        self.assertIn("Nam Chính", cleaned)
        self.assertIn("Nam Sách", cleaned)
        self.assertTrue(is_clean)
        self.assertTrue(validate_address(cleaned))

    # -----------------------------------------------------------------------
    # 25. GPLX: Dọn dẹp ký tự rác và dấu phân cách lửng lơ giữa các phân đoạn
    # -----------------------------------------------------------------------
    def test_25_gplx_address_strip_stray_punctuation_and_mid_noise(self):
        raw = "X Nem Chínb , '/ Nem Sách, T. Hải Duong"
        cleaned, _, is_clean = clean_gplx_address(raw)
        self.assertEqual(cleaned, "X Nem Chínb, Nem Sách, T. Hải Duong")
        self.assertTrue(is_clean)
        self.assertTrue(validate_address(cleaned))

    # -----------------------------------------------------------------------
    # 26. GPLX: Loại bỏ mảnh vỡ nhãn tiếng Anh bị cắt lửng (aaine, jaine, ainc)
    # -----------------------------------------------------------------------
    def test_26_gplx_name_strip_truncated_english_label(self):
        raw = "aaine VŨ NGỌC BẢO"
        cleaned, _, is_clean = clean_full_name(raw)
        self.assertEqual(cleaned, "VŨ NGỌC BẢO")
        self.assertTrue(is_clean)
        self.assertTrue(validate_full_name(cleaned))

    # -----------------------------------------------------------------------
    # 27. Universal Names: Đa dạng cấu trúc họ tên không phụ thuộc cá nhân
    # -----------------------------------------------------------------------
    def test_27_universal_names_diversity(self):
        cases = [
            ("LÊ AN", "LÊ AN"),
            ("Họ và tên: TRẦN VĂN BÌNH", "TRẦN VĂN BÌNH"),
            ("Full name: NGUYỄN THỊ KIM NGÂN", "NGUYỄN THỊ KIM NGÂN"),
            ("Họ và tên / Full name: HOÀNG MINH TRỌNG ĐẠT", "HOÀNG MINH TRỌNG ĐẠT"),
            ("ĐẶNG ĐỨC DŨNG", "ĐẶNG ĐỨC DŨNG"),
            ("VÕ HOÀNG YẾN", "VÕ HOÀNG YẾN"),
            ("PHẠM QUANG HUY", "PHẠM QUANG HUY"),
            ("BÙI NHƯ ĐỨC", "BÙI NHƯ ĐỨC"),
            ("aaine ĐỖ THÀNH TRUNG", "ĐỖ THÀNH TRUNG"),
        ]
        for raw, expected in cases:
            cleaned, _, is_clean = clean_full_name(raw)
            self.assertEqual(cleaned, expected)
            self.assertTrue(is_clean, f"Failed clean flag for {raw}")
            self.assertTrue(validate_full_name(cleaned), f"Failed validation for {cleaned}")

    # -----------------------------------------------------------------------
    # 28. Universal Addresses: Đa dạng địa danh, tỉnh thành cả nước
    # -----------------------------------------------------------------------
    def test_28_universal_addresses_diversity(self):
        cases = [
            (
                "Nơi cư trú / Address: Phường 1, Quận 3, TP. Hồ Chí Minh",
                "Phường 1, Quận 3, TP. Hồ Chí Minh",
            ),
            (
                "Thôn 5, Xã Ea Kao, Thành phố Buôn Ma Thuột, Đắk Lắk",
                "Thôn 5, Xã Ea Kao, Thành phố Buôn Ma Thuột, Đắk Lắk",
            ),
            (
                "Address: Số 123 Đường Trần Hưng Đạo, Phường Cầu Ông Lãnh, Quận 1, TP. Hồ Chí Minh",
                "Số 123 Đường Trần Hưng Đạo, Phường Cầu Ông Lãnh, Quận 1, TP. Hồ Chí Minh",
            ),
            (
                "Bản Mường Lống, Xã Chiềng Lao, Huyện Mường La, Sơn La",
                "Bản Mường Lống, Xã Chiềng Lao, Huyện Mường La, Sơn La",
            ),
            (
                "Nơi cư trú: Tổ dân phố 4, Thị trấn Hương Canh, Huyện Bình Xuyên, Tỉnh Vĩnh Phúc",
                "Tổ dân phố 4, Thị trấn Hương Canh, Huyện Bình Xuyên, Tỉnh Vĩnh Phúc",
            ),
            (
                "Xã Phước Kiển, Huyện Nhà Bè, TP. Hồ Chí Minh ngày 15 tháng 10 năm 2023",
                "Xã Phước Kiển, Huyện Nhà Bè, TP. Hồ Chí Minh",
            ),
        ]
        for raw, expected in cases:
            cleaned, _, is_clean = clean_gplx_address(raw)
            self.assertEqual(cleaned, expected)
            self.assertTrue(is_clean, f"Failed clean flag for {raw}")
            self.assertTrue(validate_address(cleaned), f"Failed validation for {cleaned}")

    # -----------------------------------------------------------------------
    # 29. GPLX License Extraction Boundary-Aware (Tách nhãn 50/No, 52...)
    # -----------------------------------------------------------------------
    def test_29_gplx_license_extraction_boundary(self):
        cases = [
            ("Số / No: 300248016796", "300248016796"),
            ("So / No: 790145678912", "790145678912"),
            ("50300248016796", "300248016796"),
            ("52300248016796", "300248016796"),
            ("500300248016796", "300248016796"),
            ("So: 010198000123", "010198000123"),
            ("123456789", "123456789"),
            ("50: 300248016796", "300248016796"),
        ]
        for raw, expected in cases:
            lic = _extract_gplx_license_from_text(raw)
            self.assertEqual(lic, expected, f"Failed for {raw}")
            self.assertTrue(validate_license_number(lic), f"Validation failed for {lic}")

    # -----------------------------------------------------------------------
    # 30. GPLX Calendar Date of Birth Check (Chặn năm 7000, chặn VIETNAM)
    # -----------------------------------------------------------------------
    def test_30_gplx_calendar_dob_check(self):
        # Hợp lệ
        valid_cases = [
            ("27/03/2006", "27/03/2006"),
            ("27/03/2006 VIETNAM", "27/03/2006"),
            ("15.08.1995", "15/08/1995"),
            ("01-01-2000", "01/01/2000"),
            ("19/11/1988", "19/11/1988"),
        ]
        for raw, expected in valid_cases:
            dob = _parse_date_with_calendar_check(raw)
            self.assertEqual(dob, expected, f"Failed for {raw}")
            self.assertTrue(validate_date(dob), f"Validation failed for {dob}")

        # Không hợp lệ (năm viễn tưởng, rác nhãn không ngày tháng)
        invalid_cases = [
            "17/08/7000",
            "VIETNAM",
            "VIỆT NAM",
            "Nationality",
            "31/02/2005",
            "12/13/2000",
            "17/iu/zuuo VIỆT NAM",
        ]
        for raw in invalid_cases:
            dob = _parse_date_with_calendar_check(raw)
            self.assertTrue(dob is None or not validate_date(dob), f"Should fail for {raw}, got {dob}")

    # -----------------------------------------------------------------------
    # 31. GPLX Address Footer Isolation (Lọc triệt để ngày cấp, chữ ký giám đốc)
    # -----------------------------------------------------------------------
    def test_31_gplx_address_footer_isolation(self):
        cases = [
            (
                "X. Nam Chính, Nam Sách, Hải Dương, 08 nằr ; <ar",
                "X. Nam Chính, Nam Sách, Hải Dương",
            ),
            (
                "Xã Phước Kiển, Huyện Nhà Bè, TP. Hồ Chí Minh ruo ouMiDoc",
                "Xã Phước Kiển, Huyện Nhà Bè, TP. Hồ Chí Minh",
            ),
            (
                "Thị trấn Nam Sách, Hải Dương sontk 06 ndm )vor8024",
                "Thị trấn Nam Sách, Hải Dương",
            ),
            (
                "Số 45 Lê Lợi, Phường Bến Nghé, Quận 1, TP. Hồ Chí Minh Fo ciM DoC",
                "Số 45 Lê Lợi, Phường Bến Nghé, Quận 1, TP. Hồ Chí Minh",
            ),
            (
                "Phường Tân Định, Quận 1, TP. Hồ Chí Minh TEO GLM",
                "Phường Tân Định, Quận 1, TP. Hồ Chí Minh",
            ),
        ]
        for raw, expected in cases:
            cleaned, _, is_clean = clean_gplx_address(raw)
            self.assertEqual(cleaned, expected, f"Failed for {raw}")
            self.assertTrue(is_clean, f"Failed clean flag for {raw}")
            self.assertTrue(validate_address(cleaned), f"Failed validation for {cleaned}")


if __name__ == "__main__":
    unittest.main()
