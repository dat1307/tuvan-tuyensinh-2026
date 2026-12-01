import unicodedata
import pandas as pd
import numpy as np


class CandidateAdvisorModuleA:
    """
    Mô-đun A: Phân tích vị trí năng lực thí sinh và khuyến nghị tổ hợp xét tuyển tối ưu.
    Tích hợp chuẩn hóa tên môn, kiểm tra ràng buộc dữ liệu đầu vào và cảnh báo ngoài phạm vi.
    """
    VALID_SUBJECTS = {
        'Toan': 'Toán',
        'VatLy': 'Vật lý',
        'HoaHoc': 'Hóa học',
        'SinhHoc': 'Sinh học',
        'NguVan': 'Ngữ văn',
        'LichSu': 'Lịch sử',
        'DiaLy': 'Địa lý',
        'NgoaiNgu': 'Ngoại ngữ'
    }

    SUBJECT_ALIASES = {
        'toan': 'Toan', 'toanhoc': 'Toan',
        'ly': 'VatLy', 'vatly': 'VatLy',
        'hoa': 'HoaHoc', 'hoahoc': 'HoaHoc',
        'sinh': 'SinhHoc', 'sinhhoc': 'SinhHoc',
        'van': 'NguVan', 'nguvan': 'NguVan',
        'su': 'LichSu', 'lichsu': 'LichSu',
        'dia': 'DiaLy', 'dialy': 'DiaLy',
        'ngoaingu': 'NgoaiNgu', 'tienganh': 'NgoaiNgu', 'anh': 'NgoaiNgu'
    }

    def __init__(self, lookup_path='percentile_lookup_table.csv'):
        self.lookup = pd.read_csv(lookup_path)
        self.combos = {
            'A00': ['Toan', 'VatLy', 'HoaHoc'],
            'A01': ['Toan', 'VatLy', 'NgoaiNgu'],
            'B00': ['Toan', 'HoaHoc', 'SinhHoc'],
            'C00': ['NguVan', 'LichSu', 'DiaLy'],
            'D01': ['Toan', 'NguVan', 'NgoaiNgu'],
            'D07': ['Toan', 'HoaHoc', 'NgoaiNgu']
        }

    @staticmethod
    def _strip_accents(text):
        text = str(text).strip().lower().replace('đ', 'd')
        text = unicodedata.normalize('NFD', text)
        text = ''.join(ch for ch in text if unicodedata.category(ch) != 'Mn')
        return ''.join(ch for ch in text if ch.isalnum())

    def _validate_and_normalize_scores(self, scores_dict):
        if not isinstance(scores_dict, dict) or len(scores_dict) == 0:
            raise ValueError("Đầu vào 'scores_dict' phải là một dictionary chứa điểm các môn thi.")

        normalized = {}
        invalid_keys = []

        for raw_key, val in scores_dict.items():
            norm_token = self._strip_accents(raw_key)
            canonical_sub = self.SUBJECT_ALIASES.get(norm_token)

            if canonical_sub is None:
                invalid_keys.append(str(raw_key))
                continue

            if canonical_sub in normalized:
                raise ValueError(f"Môn '{canonical_sub}' bị truyền trùng lặp nhiều lần dưới các tên khác nhau.")

            # Xử lý an toàn None và NaN (coi như môn chưa nhập điểm / không dự thi)
            if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
                normalized[canonical_sub] = None
                continue

            # Chặn kiểu dữ liệu không phải số thực (bool, chuỗi, list...)
            if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
                raise ValueError(f"Điểm môn '{raw_key}' phải là số thực (nhận được: {val!r}).")

            val_float = float(val)
            if np.isinf(val_float):
                raise ValueError(f"Điểm môn '{raw_key}' không được là giá trị vô cực ({val}).")

            # Ràng buộc thang điểm chuẩn [0, 10]
            if val_float < 0.0 or val_float > 10.0:
                raise ValueError(
                    f"Điểm môn '{raw_key}' ({val_float}) nằm ngoài thang điểm hợp lệ [0, 10]."
                )

            normalized[canonical_sub] = val_float

        if invalid_keys:
            valid_list = ", ".join(self.VALID_SUBJECTS.keys())
            raise ValueError(
                f"Tên môn không hợp lệ: {invalid_keys}. "
                f"Các tên môn hợp lệ gồm: [{valid_list}] (hoặc tên tiếng Việt có dấu tương ứng)."
            )

        return normalized

    def _match_score(self, df_sub, raw_score):
        df_sorted = df_sub.sort_values('diem').reset_index(drop=True)
        min_score = float(df_sorted['diem'].iloc[0])
        max_score = float(df_sorted['diem'].iloc[-1])

        if raw_score < min_score - 1e-5:
            return df_sorted.iloc[0], 'BELOW_MIN', min_score, max_score
        if raw_score > max_score + 1e-5:
            return df_sorted.iloc[-1], 'ABOVE_MAX', min_score, max_score

        # 1. Khớp chính xác có dung sai dấu phẩy động
        exact = df_sorted[np.isclose(df_sorted['diem'], raw_score, atol=1e-5)]
        if not exact.empty:
            return exact.iloc[0], 'EXACT', min_score, max_score

        # 2. Lấy hàng liền trên (mức điểm nhỏ nhất trong bảng lớn hơn raw_score)
        higher = df_sorted[df_sorted['diem'] > raw_score]
        if not higher.empty:
            return higher.iloc[0], 'CEILING', min_score, max_score

        return df_sorted.iloc[-1], 'ABOVE_MAX', min_score, max_score

    def evaluate(self, scores_dict, target_year=2026):
        clean_scores = self._validate_and_normalize_scores(scores_dict)

        year_lookup = self.lookup[self.lookup['nam'] == target_year]
        if year_lookup.empty:
            raise ValueError(f"Không tìm thấy dữ liệu phổ điểm cho năm {target_year}.")

        results = []
        range_warnings = []

        for combo, subjects in self.combos.items():
            has_all_subjects = all(
                sub in clean_scores and clean_scores[sub] is not None for sub in subjects
            )
            if not has_all_subjects:
                continue

            raw_score = round(sum(clean_scores[sub] for sub in subjects), 2)
            combo_df = year_lookup[year_lookup['to_hop'] == combo]
            if combo_df.empty:
                continue

            matched, status, min_s, max_s = self._match_score(combo_df, raw_score)

            if status == 'BELOW_MIN':
                status_label = f'Ngoài phạm vi (< {min_s})'
                range_warnings.append(
                    f"- CẢNH BÁO NGOÀI PHẠM VI ({combo}): Tổng điểm {raw_score} thấp hơn mức tối thiểu "
                    f"trong bảng phổ điểm ({min_s} điểm), hệ thống đang gán về biên dưới (Top {matched['top_phan_tram']:.2f}%)."
                )
            elif status == 'ABOVE_MAX':
                status_label = f'Ngoài phạm vi (> {max_s})'
                range_warnings.append(
                    f"- CẢNH BÁO NGOÀI PHẠM VI ({combo}): Tổng điểm {raw_score} vượt mức điểm cao nhất "
                    f"thực tế của phổ điểm ({max_s} điểm), hệ thống đang gán về biên trên (Hạng 1)."
                )
            elif status == 'EXACT':
                status_label = 'Khớp chính xác'
            else:
                status_label = 'Nội suy bậc trên'

            results.append({
                'to_hop': combo,
                'mon_thi': " + ".join(subjects),
                'diem_tong': raw_score,
                'top_phan_tram': float(matched['top_phan_tram']),
                'thu_hang_uoc_tinh': int(matched['thu_hang_tuyet_doi']),
                'tong_ts_khoi': int(matched['tong_thi_sinh_khoi']),
                'bsp_midpoint': float(matched['bsp_midpoint']),
                'trang_thai_tra_cuu': status_label
            })

        if not results:
            entered = [k for k, v in clean_scores.items() if v is not None]
            return pd.DataFrame(), (
                f"Thí sinh chưa nhập đủ 3 môn cho bất kỳ tổ hợp chuẩn nào "
                f"(các môn hợp lệ đã nhập: {entered})."
            )

        df_res = pd.DataFrame(results)
        df_res = df_res.sort_values(by='top_phan_tram', ascending=True).reset_index(drop=True)
        df_res['xep_hang_loi_the'] = range(1, len(df_res) + 1)

        best_combo = df_res.iloc[0]
        max_score_combo = df_res.loc[df_res['diem_tong'].idxmax()]

        insights = []
        insights.append(f"TỔ HỢP CÓ LỢI THẾ CẠNH TRANH NHẤT: {best_combo['to_hop']} ({best_combo['diem_tong']} điểm)")
        insights.append(f"- Vị trí: Đứng trong Top {best_combo['top_phan_tram']:.2f}% toàn quốc.")
        insights.append(f"- Thứ hạng: Ước tính đứng thứ {best_combo['thu_hang_uoc_tinh']:,} trên tổng số {best_combo['tong_ts_khoi']:,} thí sinh thi khối này.")

        if best_combo['to_hop'] != max_score_combo['to_hop']:
            insights.append(
                f"- CẢNH BÁO BẪY ĐIỂM SỐ: Điểm thô cao nhất của bạn nằm ở khối {max_score_combo['to_hop']} "
                f"({max_score_combo['diem_tong']} điểm, Top {max_score_combo['top_phan_tram']:.2f}%). Tuy nhiên, do phổ điểm "
                f"khối {best_combo['to_hop']} có độ phân hóa cao hơn, mức {best_combo['diem_tong']} điểm của {best_combo['to_hop']} "
                f"lại giúp bạn đạt vị trí xếp hạng cao hơn trên toàn quốc. Bạn nên ưu tiên dùng {best_combo['to_hop']} để nộp nguyện vọng."
            )
        else:
            insights.append(f"- Khối {best_combo['to_hop']} đồng thời là khối có tổng điểm thô cao nhất của bạn.")

        if range_warnings:
            insights.extend(range_warnings)

        return df_res, "\n".join(insights)
