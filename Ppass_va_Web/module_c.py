import os
import sys
import pandas as pd
from scipy.stats import norm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

CAC_THU_MUC = [
    BASE_DIR,
    os.path.join(BASE_DIR, "percentile và module"),
    PARENT_DIR,
    os.path.join(PARENT_DIR, "percentile và module"),
]

for d in CAC_THU_MUC:
    if os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)

from module_a import CandidateAdvisorModuleA


def _tim_file(ten_file):
    for thu_muc in CAC_THU_MUC:
        p = os.path.join(thu_muc, ten_file)
        if os.path.exists(p):
            return p
    return os.path.join(BASE_DIR, ten_file)


LOOKUP_PATH = _tim_file("percentile_lookup_table.csv")
DU_BAO_PATH = _tim_file("du_bao_diem_chuan_2026.csv")

TEST_MAE = 0.7747
SIGMA = 1.0931
BRIER_SCORE = 0.0995

NGUONG_AN_TOAN = 0.75
NGUONG_VUA_SUC = 0.40
NGUONG_THACH_THUC = 0.10

DIEM_KHU_VUC = {
    "KV3 (0 điểm)": 0.0,
    "KV2 (+0.25)": 0.25,
    "KV2-NT (+0.50)": 0.5,
    "KV1 (+0.75)": 0.75,
}

DIEM_DOI_TUONG = {
    "Không ưu tiên (0 điểm)": 0.0,
    "Nhóm ƯT2 (+1.0)": 1.0,
    "Nhóm ƯT1 (+2.0)": 2.0,
}

_modun_a = CandidateAdvisorModuleA(lookup_path=LOOKUP_PATH)
_bang_nganh = pd.read_csv(DU_BAO_PATH)


def lay_bang_nganh():
    return _bang_nganh.copy()


def lay_bang_phan_vi(nam=2026):
    df = _modun_a.lookup
    return df[df["nam"] == nam].copy()


def tinh_diem_uu_tien(tong_diem_tho, muc_uu_tien_goc):
    if muc_uu_tien_goc <= 0 or tong_diem_tho >= 30.0:
        return 0.0
    if tong_diem_tho < 22.5:
        return round(float(muc_uu_tien_goc), 2)
    # Quy chế Bộ GD&ĐT: từ 22.5 điểm trở lên mức ưu tiên giảm tuyến tính
    ut = ((30.0 - tong_diem_tho) / 7.5) * muc_uu_tien_goc
    return round(float(ut), 2)


def tinh_p_pass(diem_xet, diem_du_bao, sigma=SIGMA):
    z = (diem_xet - diem_du_bao) / sigma
    return float(norm.cdf(z))


def phan_tang(p):
    if p >= NGUONG_AN_TOAN:
        return "An toàn"
    if p >= NGUONG_VUA_SUC:
        return "Vừa sức"
    if p >= NGUONG_THACH_THUC:
        return "Thách thức"
    return "Rất khó"


def advise(diem_cac_mon, nam=2026, truong=None, to_hop_loc=None, muc_uu_tien=0.0):
    bang_khoi, nhan_xet = _modun_a.evaluate(diem_cac_mon, target_year=nam)

    if bang_khoi.empty:
        return {
            "khoi": bang_khoi,
            "nhan_xet": nhan_xet,
            "nguyen_vong": pd.DataFrame(),
        }

    bang_khoi = bang_khoi.copy()
    bang_khoi["diem_uu_tien"] = bang_khoi["diem_tong"].apply(
        lambda d: tinh_diem_uu_tien(d, muc_uu_tien)
    )
    bang_khoi["diem_xet_tuyen"] = (bang_khoi["diem_tong"] + bang_khoi["diem_uu_tien"]).round(2)

    diem_tho_khoi = dict(zip(bang_khoi["to_hop"], bang_khoi["diem_tong"]))
    diem_xet_khoi = dict(zip(bang_khoi["to_hop"], bang_khoi["diem_xet_tuyen"]))
    top_theo_khoi = dict(zip(bang_khoi["to_hop"], bang_khoi["top_phan_tram"]))
    khoi_loi_the = bang_khoi.iloc[0]["to_hop"]

    ds_nganh = _bang_nganh.copy()
    if truong:
        if isinstance(truong, str):
            truong = [truong]
        ds_nganh = ds_nganh[ds_nganh["school_code"].isin(truong)]

    ket_qua = []
    for _, r in ds_nganh.iterrows():
        if not r["is_standard_scale"] or pd.isna(r["valid_combos"]) or pd.isna(r["Diem_Chuan_2026_Du_Bao"]):
            continue

        cac_khoi_nganh = [c.strip() for c in str(r["valid_combos"]).split(",")]
        khoi_hop_le = [c for c in cac_khoi_nganh if c in diem_xet_khoi]

        if to_hop_loc:
            khoi_hop_le = [c for c in khoi_hop_le if c == to_hop_loc]

        if not khoi_hop_le:
            continue

        khoi_chon = max(khoi_hop_le, key=lambda c: (diem_xet_khoi[c], -top_theo_khoi[c]))
        diem_tho = diem_tho_khoi[khoi_chon]
        diem_xet = diem_xet_khoi[khoi_chon]
        du_bao = float(r["Diem_Chuan_2026_Du_Bao"])
        p = tinh_p_pass(diem_xet, du_bao)

        ket_qua.append({
            "truong": r["school_code"],
            "ten_truong": r["school_name"],
            "ma_nganh": r["major_code"],
            "nganh": r["major_name"],
            "to_hop": khoi_chon,
            "to_hop_nganh": r["combos_raw"],
            "dung_khoi_loi_the": khoi_chon == khoi_loi_the,
            "diem_tho": diem_tho,
            "diem_cua_ban": diem_xet,
            "top_phan_tram": round(top_theo_khoi[khoi_chon], 2),
            "diem_chuan_2024": r["cutoff_2024"],
            "diem_chuan_2025": r["cutoff_2025"],
            "diem_chuan_du_bao_2026": du_bao,
            "chenh_lech": round(diem_xet - du_bao, 2),
            "p_pass": round(p, 3),
            "tang": phan_tang(p),
        })

    nv = pd.DataFrame(ket_qua)
    if not nv.empty:
        nv = nv.sort_values(by=["p_pass", "diem_chuan_du_bao_2026"], ascending=[False, False]).reset_index(drop=True)

    return {
        "khoi": bang_khoi,
        "nhan_xet": nhan_xet,
        "nguyen_vong": nv,
    }


def goi_y_nguyen_vong(nv, so_luong=(3, 4, 3)):
    if nv.empty:
        return nv.copy()

    ds = []
    for tang, n in zip(["Thách thức", "Vừa sức", "An toàn"], so_luong):
        sub = nv[nv["tang"] == tang]
        if tang == "An toàn":
            sub = sub.sort_values("diem_chuan_du_bao_2026", ascending=False)
        else:
            sub = sub.sort_values("p_pass", ascending=False)
        ds.append(sub.head(n))

    return pd.concat(ds, ignore_index=True)
