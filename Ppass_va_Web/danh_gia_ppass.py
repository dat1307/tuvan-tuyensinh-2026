import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

def _tim_diem_thi_2026():
    ung_vien = [
        os.path.join(BASE_DIR, "du_lieu_diem_thi_2026.csv"),
        os.path.join(BASE_DIR, "Dữ liệu điểm thi các năm", "du_lieu_diem_thi_2026.csv"),
        os.path.join(BASE_DIR, "Dữ liệu điểm thi các năm", "du_lieu_diem_thi_2026 (1).csv"),
        os.path.join(PARENT_DIR, "du_lieu_diem_thi_2026.csv"),
        os.path.join(PARENT_DIR, "Dữ liệu điểm thi các năm", "du_lieu_diem_thi_2026.csv"),
        os.path.join(PARENT_DIR, "Dữ liệu điểm thi các năm", "du_lieu_diem_thi_2026 (1).csv"),
    ]
    for p in ung_vien:
        if os.path.exists(p):
            return p
    return ung_vien[0]


FILE_DU_BAO = os.path.join(BASE_DIR, "du_bao_diem_chuan_2026.csv")
FILE_DIEM_THI = _tim_diem_thi_2026()

SIGMA = 1.0931  # Test RMSE của mô hình Ridge ở Bước 4

TO_HOP = {
    "A00": ["Toan", "VatLy", "HoaHoc"],
    "A01": ["Toan", "VatLy", "NgoaiNgu"],
    "B00": ["Toan", "HoaHoc", "SinhHoc"],
    "C00": ["NguVan", "LichSu", "DiaLy"],
    "D01": ["Toan", "NguVan", "NgoaiNgu"],
    "D07": ["Toan", "HoaHoc", "NgoaiNgu"],
}


def doc_diem_to_hop(path_diem_thi):
    cac_mon = sorted({m for ds in TO_HOP.values() for m in ds})
    df = pd.read_csv(path_diem_thi, usecols=cac_mon)
    for ma_khoi, ds_mon in TO_HOP.items():
        df[ma_khoi] = df[ds_mon].sum(axis=1, skipna=False)
    return df[list(TO_HOP.keys())]


def tao_tap_danh_gia(bang_nganh, df_thi_sinh, ban_kinh=3.0, so_mau_moi_nganh=300):
    rng = np.random.default_rng(42)
    ds_dong = []

    for _, row in bang_nganh.iterrows():
        combos = [c.strip() for c in str(row["valid_combos"]).split(",") if c.strip() in TO_HOP]
        if not combos:
            continue

        diem_ts = df_thi_sinh[combos].max(axis=1).dropna()
        vung_can_nhac = diem_ts[(diem_ts - row["du_bao_cv"]).abs() <= ban_kinh]
        if vung_can_nhac.empty:
            continue

        n = min(so_mau_moi_nganh, len(vung_can_nhac))
        mau = vung_can_nhac.sample(n=n, random_state=int(rng.integers(1_000_000)))
        for d in mau.values:
            ds_dong.append({
                "school_code": row["school_code"],
                "major_code": row["major_code"],
                "diem_thi_sinh": float(d),
                "du_bao_2026": float(row["du_bao_cv"]),
                "chuan_2025": float(row["cutoff_2025"]),
                "chuan_2026": float(row["cutoff_2026"]),
            })

    return pd.DataFrame(ds_dong)


def ve_bieu_do_calibration(y_true, y_prob, out_path):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot([0, 1], [0, 1], "k--", label="Đường lý tưởng (y = x)")
    axes[0].plot(prob_pred, prob_true, "o-", color="#2b5c8f", label="Mô hình P_pass")
    axes[0].set_xlabel("Xác suất P_pass dự báo trung bình")
    axes[0].set_ylabel("Tỷ lệ trúng tuyển thực tế")
    axes[0].set_title("Biểu đồ Calibration của P_pass")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(y_prob, bins=10, range=(0, 1), color="#d95f02", edgecolor="white")
    axes[1].set_xlabel("Giá trị P_pass")
    axes[1].set_ylabel("Số lượng mẫu")
    axes[1].set_title("Phân bố xác suất P_pass trên tập đánh giá")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


if __name__ == "__main__":
    bang = pd.read_csv(FILE_DU_BAO)
    bang = bang[
        bang["is_standard_scale"] & bang["cutoff_2026"].notna() & bang["du_bao_cv"].notna()
    ].copy()

    df_ts = doc_diem_to_hop(FILE_DIEM_THI)
    tap_dg = tao_tap_danh_gia(bang, df_ts)

    tap_dg["ket_qua_thuc"] = (tap_dg["diem_thi_sinh"] >= tap_dg["chuan_2026"]).astype(int)
    tap_dg["p_pass"] = norm.cdf((tap_dg["diem_thi_sinh"] - tap_dg["du_bao_2026"]) / SIGMA)

    sigma_2025 = (bang["cutoff_2026"] - bang["cutoff_2025"]).std()
    p_theo_2025 = norm.cdf((tap_dg["diem_thi_sinh"] - tap_dg["chuan_2025"]) / sigma_2025)
    p_nguong_cung = (tap_dg["diem_thi_sinh"] >= tap_dg["du_bao_2026"]).astype(float)

    brier_model = brier_score_loss(tap_dg["ket_qua_thuc"], tap_dg["p_pass"])
    brier_2025 = brier_score_loss(tap_dg["ket_qua_thuc"], p_theo_2025)
    brier_cung = brier_score_loss(tap_dg["ket_qua_thuc"], p_nguong_cung)

    print(f"So mau danh gia: {len(tap_dg)} | So nganh: {len(bang)} | Sigma: {SIGMA}")
    print(f"- Brier Score (Mo hinh Ridge + P_pass): {brier_model:.4f}")
    print(f"- Brier Score (Dung diem chuan 2025):   {brier_2025:.4f}")
    print(f"- Brier Score (So sanh nguong cung):    {brier_cung:.4f}")

    img_path = os.path.join(BASE_DIR, "calibration_ppass.png")
    ve_bieu_do_calibration(tap_dg["ket_qua_thuc"], tap_dg["p_pass"], img_path)
