import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from module_c import (
    advise,
    goi_y_nguyen_vong,
    lay_bang_nganh,
    lay_bang_phan_vi,
    DIEM_KHU_VUC,
    DIEM_DOI_TUONG,
    TEST_MAE,
    SIGMA,
    BRIER_SCORE,
)

st.set_page_config(
    page_title="Cổng tư vấn tuyển sinh Khối Kỹ thuật 2026",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Hình ảnh công khai từ Wikimedia Commons cho banner và logo 5 trường
BANNER_IMG = "https://commons.wikimedia.org/wiki/Special:FilePath/C1_bachkhoa.jpg?width=1200"

THONG_TIN_TRUONG = {
    "HUST": {
        "ten": "Đại học Bách khoa Hà Nội",
        "logo": "https://commons.wikimedia.org/wiki/Special:FilePath/Logo_of_HUST_(English).svg?width=300",
        "web": "https://hust.edu.vn",
        "mau": "#b91c1c",
    },
    "HaUI": {
        "ten": "ĐH Công nghiệp Hà Nội",
        "logo": "https://commons.wikimedia.org/wiki/Special:FilePath/Logo_DHCNHN.png?width=300",
        "web": "https://www.haui.edu.vn",
        "mau": "#0369a1",
    },
    "UTC": {
        "ten": "ĐH Giao thông Vận tải",
        "logo": "https://commons.wikimedia.org/wiki/Special:FilePath/LogoUTC.jpg?width=300",
        "web": "https://www.utc.edu.vn",
        "mau": "#1d4ed8",
    },
    "HUCE": {
        "ten": "ĐH Xây dựng Hà Nội",
        "logo": "https://commons.wikimedia.org/wiki/Special:FilePath/HUCE_DHXD_Logo.png?width=300",
        "web": "https://huce.edu.vn",
        "mau": "#0f766e",
    },
    "HUMG": {
        "ten": "ĐH Mỏ - Địa chất",
        "logo": "https://commons.wikimedia.org/wiki/Special:FilePath/Logo_Truong_Dai_hoc_Mo_-_Dia_chat.jpg?width=300",
        "web": "https://humg.edu.vn",
        "mau": "#1e40af",
    },
}

DS_MON = [
    ("Toan", "Toán"),
    ("NguVan", "Ngữ văn"),
    ("NgoaiNgu", "Ngoại ngữ"),
    ("VatLy", "Vật lý"),
    ("HoaHoc", "Hóa học"),
    ("SinhHoc", "Sinh học"),
    ("LichSu", "Lịch sử"),
    ("DiaLy", "Địa lý"),
]

BO_DIEM_MAU = {
    "Tự nhập điểm": {},
    "Mẫu Khá - Giỏi (~24.6đ, bẫy điểm số)": {
        "Toan": 8.2, "VatLy": 8.0, "HoaHoc": 7.5, "NgoaiNgu": 8.4, "NguVan": 7.5
    },
    "Mẫu Xuất sắc (~28.0đ, Top HUST)": {
        "Toan": 9.4, "VatLy": 9.25, "HoaHoc": 9.0, "NgoaiNgu": 9.0, "NguVan": 7.75
    },
    "Mẫu Trung bình - Khá (~21.0đ)": {
        "Toan": 7.2, "VatLy": 6.75, "HoaHoc": 6.75, "NgoaiNgu": 7.0, "NguVan": 6.5
    },
}

# CSS cơ bản giúp bố cục sáng, rõ ràng giống cổng thông tin giáo dục
st.markdown(
    f"""
    <style>
    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }}
    .hero-banner {{
        background: linear-gradient(120deg, rgba(16, 42, 67, 0.90), rgba(29, 78, 120, 0.86)),
                    url("{BANNER_IMG}") center/cover no-repeat;
        border-radius: 12px;
        padding: 1.8rem 2rem;
        color: #ffffff;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
    }}
    .hero-banner h1 {{
        margin: 0 0 0.4rem 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
    }}
    .hero-banner p {{
        margin: 0 0 0.9rem 0;
        font-size: 0.98rem;
        color: #e2e8f0;
        max-width: 820px;
    }}
    .hero-tags span {{
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        margin-right: 0.45rem;
        margin-bottom: 0.3rem;
        color: #f8fafc;
    }}
    .school-card {{
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 0.8rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        height: 100%;
    }}
    .school-card img {{
        height: 58px;
        max-width: 110px;
        object-fit: contain;
        margin-bottom: 0.55rem;
    }}
    .school-code {{
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-bottom: 0.2rem;
    }}
    .school-name {{
        font-size: 0.9rem;
        font-weight: 600;
        color: #1e293b;
        min-height: 2.5rem;
        line-height: 1.3;
    }}
    .school-meta {{
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.4rem;
    }}
    .kpi-card {{
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1f4e79;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{
        font-size: 0.8rem;
        color: #64748b;
        margin-bottom: 0.2rem;
    }}
    .kpi-value {{
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f172a;
    }}
    .kpi-sub {{
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.15rem;
    }}
    .step-box {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        height: 100%;
    }}
    .step-box h4 {{
        margin: 0 0 0.35rem 0;
        font-size: 0.98rem;
        color: #1f4e79;
    }}
    .step-box p {{
        margin: 0;
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.45;
    }}
    .footer-note {{
        text-align: center;
        color: #64748b;
        font-size: 0.82rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def ap_dung_diem_mau():
    ten_mau = st.session_state.get("chon_mau", "Tự nhập điểm")
    mau = BO_DIEM_MAU.get(ten_mau, {})
    for ma_mon, _ in DS_MON:
        st.session_state[f"mon_{ma_mon}"] = mau.get(ma_mon, None)
    if mau:
        st.session_state["da_chay"] = True


def xoa_diem():
    st.session_state["chon_mau"] = "Tự nhập điểm"
    for ma_mon, _ in DS_MON:
        st.session_state[f"mon_{ma_mon}"] = None
    st.session_state["da_chay"] = False


def hien_thi_the_kpi(nhan, gia_tri, ghi_chu, mau_vien="#1f4e79"):
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color: {mau_vien};">
            <div class="kpi-label">{nhan}</div>
            <div class="kpi-value">{gia_tri}</div>
            <div class="kpi-sub">{ghi_chu}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hien_thi_5_truong(df_nganh):
    cols = st.columns(5)
    for col, (ma, info) in zip(cols, THONG_TIN_TRUONG.items()):
        sub = df_nganh[df_nganh["school_code"] == ma]
        so_nganh = len(sub)
        tb_2025 = sub["cutoff_2025"].mean()
        tb_2026 = sub["Diem_Chuan_2026_Du_Bao"].mean()
        with col:
            st.markdown(
                f"""
                <div class="school-card" style="border-top: 3px solid {info['mau']};">
                    <img src="{info['logo']}" alt="{ma}" onerror="this.style.display='none'"/>
                    <div class="school-code" style="color: {info['mau']};">{ma}</div>
                    <div class="school-name">{info['ten']}</div>
                    <div class="school-meta">
                        {so_nganh} ngành · TB 2025: <b>{tb_2025:.1f}</b><br/>
                        Dự báo 2026: <b>{tb_2026:.1f}</b><br/>
                        <a href="{info['web']}" target="_blank" style="color:{info['mau']}; text-decoration:none;">Website trường ↗</a>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def to_mau_tang(gia_tri):
    bang_mau = {
        "An toàn": "background-color: #e6f4ea; color: #137333; font-weight: 600;",
        "Vừa sức": "background-color: #fef7e0; color: #b06000; font-weight: 600;",
        "Thách thức": "background-color: #fce8e6; color: #c5221f; font-weight: 600;",
        "Rất khó": "background-color: #f1f5f9; color: #475569;",
    }
    return bang_mau.get(gia_tri, "")


def lam_gon_truc(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linestyle="--")


def ve_vi_tri_pho_diem(df_phan_vi, ma_khoi, diem_tho):
    sub = df_phan_vi[df_phan_vi["to_hop"] == ma_khoi].sort_values("diem")
    fig, ax = plt.subplots(figsize=(5.8, 3.4))

    ax.plot(sub["diem"], sub["top_phan_tram"], color="#1f4e79", lw=2.2, label=f"Đường phân vị {ma_khoi}")
    gan_nhat = sub.iloc[(sub["diem"] - diem_tho).abs().argsort()[:1]]
    top_ts = float(gan_nhat["top_phan_tram"].iloc[0])

    # Tô sáng phần đỉnh phổ điểm nằm trên mức điểm của thí sinh
    vung_top = sub[sub["diem"] >= diem_tho]
    ax.fill_between(vung_top["diem"], 0, vung_top["top_phan_tram"], color="#2a9d8f", alpha=0.18)

    ax.scatter([diem_tho], [top_ts], color="#e76f51", s=75, zorder=5,
               label=f"Bạn: {diem_tho}đ (Top {top_ts:.2f}%)")
    ax.axvline(diem_tho, color="#e76f51", ls="--", alpha=0.65, lw=1.2)
    ax.axhline(top_ts, color="#e76f51", ls="--", alpha=0.65, lw=1.2)

    ax.invert_yaxis()
    ax.set_xlabel("Tổng điểm thi thô (thang 30)")
    ax.set_ylabel("Thứ hạng Top (%) toàn quốc")
    ax.set_title(f"Vị trí trên phổ điểm khối {ma_khoi} năm 2026", fontweight="bold", fontsize=10.5)
    lam_gon_truc(ax)
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)
    plt.tight_layout()
    return fig


def ve_co_hoi_theo_truong(nv_all):
    ds_tr = list(THONG_TIN_TRUONG.keys())
    an_toan, vua_suc, thach_thuc = [], [], []
    for ma in ds_tr:
        sub = nv_all[nv_all["truong"] == ma]
        an_toan.append(int((sub["tang"] == "An toàn").sum()))
        vua_suc.append(int((sub["tang"] == "Vừa sức").sum()))
        thach_thuc.append(int((sub["tang"] == "Thách thức").sum()))

    y = np.arange(len(ds_tr))
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    ax.barh(y, an_toan, color="#2a9d8f", label="An toàn (≥ 75%)")
    ax.barh(y, vua_suc, left=an_toan, color="#e9c46a", label="Vừa sức (40–75%)")
    trai_tt = [a + v for a, v in zip(an_toan, vua_suc)]
    ax.barh(y, thach_thuc, left=trai_tt, color="#e76f51", label="Thách thức (10–40%)")

    ax.set_yticks(y)
    ax.set_yticklabels(ds_tr, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Số lượng ngành phù hợp")
    ax.set_title("Phân bố cơ hội trúng tuyển tại 5 trường", fontweight="bold", fontsize=10.5)
    lam_gon_truc(ax)
    ax.legend(fontsize=8, loc="lower right", frameon=True)
    plt.tight_layout()
    return fig


def ve_so_sanh_xu_huong(df_chon, diem_xet_map=None):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    cac_nam = [2024, 2025, 2026]
    mau_sac = ["#1f4e79", "#e76f51", "#2a9d8f", "#6d28d9"]

    # Biểu đồ trái: Xu hướng điểm chuẩn qua 3 năm
    for idx, (_, r) in enumerate(df_chon.iterrows()):
        mau = mau_sac[idx % len(mau_sac)]
        nhan = f"{r['school_code']} - {r['major_code']}"
        y_vals = [r["cutoff_2024"], r["cutoff_2025"], r["Diem_Chuan_2026_Du_Bao"]]
        axes[0].plot(cac_nam, y_vals, "o-", lw=2.2, color=mau, label=nhan)
        for nam, val in zip(cac_nam, y_vals):
            if pd.notna(val):
                axes[0].annotate(f"{val:.2f}", (nam, val), textcoords="offset points",
                                 xytext=(0, 7), ha="center", fontsize=8, color=mau)

    diem_max = max(diem_xet_map.values()) if diem_xet_map else None
    if diem_max is not None:
        axes[0].axhline(diem_max, color="#dc2626", ls="--", lw=1.6, label=f"Điểm của bạn ({diem_max:.2f})")

    axes[0].set_xticks(cac_nam)
    axes[0].set_xticklabels(["2024", "2025", "Dự báo 2026"])
    axes[0].set_ylabel("Điểm chuẩn (thang 30)")
    axes[0].set_title("Xu hướng điểm chuẩn 2024 – 2026", fontweight="bold", fontsize=10.5)
    lam_gon_truc(axes[0])
    axes[0].legend(fontsize=8.5, frameon=True)

    # Biểu đồ phải: Phân phối xác suất chuẩn N(Ŷ, σ²) và vùng diện tích P_pass
    y_min = float(df_chon["Diem_Chuan_2026_Du_Bao"].min()) - 3.5
    y_max = float(df_chon["Diem_Chuan_2026_Du_Bao"].max()) + 3.5
    x_grid = np.linspace(max(12.0, y_min), min(30.5, y_max), 280)

    for idx, (_, r) in enumerate(df_chon.iterrows()):
        mau = mau_sac[idx % len(mau_sac)]
        mu = float(r["Diem_Chuan_2026_Du_Bao"])
        pdf = norm.pdf(x_grid, loc=mu, scale=SIGMA)
        nhan = f"{r['school_code']}-{r['major_code']} (Ŷ={mu:.2f})"
        axes[1].plot(x_grid, pdf, lw=2.2, color=mau, label=nhan)
        if diem_max is not None:
            vung_do = x_grid <= diem_max
            axes[1].fill_between(x_grid[vung_do], 0, pdf[vung_do], color=mau, alpha=0.14)

    if diem_max is not None:
        axes[1].axvline(diem_max, color="#dc2626", ls="--", lw=1.8, label=f"Điểm của bạn ({diem_max:.2f})")

    axes[1].set_xlabel("Mức điểm chuẩn dự kiến năm 2026")
    axes[1].set_ylabel("Mật độ xác suất")
    axes[1].set_title(f"Phân phối điểm chuẩn dự báo (σ = {SIGMA}) — Vùng tô = P_pass", fontweight="bold", fontsize=10)
    lam_gon_truc(axes[1])
    axes[1].legend(fontsize=8.2, frameon=True)

    plt.tight_layout()
    return fig


# --- THANH BÊN TRÁI: HỒ SƠ ĐIỂM THI ---
with st.sidebar:
    st.markdown("### Hồ sơ điểm thi THPT")
    st.selectbox(
        "Chọn nhanh bộ điểm mẫu",
        options=list(BO_DIEM_MAU.keys()),
        key="chon_mau",
        on_change=ap_dung_diem_mau,
    )
    st.caption("Nhập điểm các môn bạn dự thi (thang 10). Môn không thi bỏ trống.")

    diem_nhap = {}
    col_trai, col_phai = st.columns(2)
    for i, (ma_mon, ten_mon) in enumerate(DS_MON):
        st.session_state.setdefault(f"mon_{ma_mon}", None)
        cot = col_trai if i % 2 == 0 else col_phai
        with cot:
            val = st.number_input(
                ten_mon,
                min_value=0.0,
                max_value=10.0,
                step=0.25,
                key=f"mon_{ma_mon}",
            )
            if val is not None:
                diem_nhap[ma_mon] = val

    st.divider()
    st.markdown("#### Chính sách ưu tiên")
    kv_chon = st.selectbox("Khu vực tuyển sinh", options=list(DIEM_KHU_VUC.keys()), index=0)
    dt_chon = st.selectbox("Đối tượng ưu tiên", options=list(DIEM_DOI_TUONG.keys()), index=0)
    muc_ut_goc = DIEM_KHU_VUC[kv_chon] + DIEM_DOI_TUONG[dt_chon]
    if muc_ut_goc > 0:
        st.caption(f"Mức ưu tiên gốc: +{muc_ut_goc:.2f}đ (tự giảm tuyến tính nếu tổng điểm ≥ 22.5).")

    b1, b2 = st.columns([3, 2])
    with b1:
        if st.button("Phân tích", type="primary", width="stretch"):
            st.session_state["da_chay"] = True
    with b2:
        st.button("Làm mới", on_click=xoa_diem, width="stretch")


# --- BANNER ĐẦU TRANG ---
st.markdown(
    """
    <div class="hero-banner">
        <h1>Cổng tư vấn chọn khối thi & ngành học Đại học 2026</h1>
        <p>
            Công cụ phân tích thứ hạng bách phân vị toàn quốc, phát hiện bẫy điểm số và ước lượng xác suất trúng tuyển
            cho nhóm 5 trường đại học kỹ thuật trọng điểm tại Hà Nội.
        </p>
        <div class="hero-tags">
            <span>Phổ điểm 2024 – 2026 (3,4 triệu thí sinh)</span>
            <span>5 Trường ĐH Kỹ thuật Hà Nội · 104 ngành</span>
            <span>Dự báo Ridge Regression (R² = 0.893)</span>
            <span>Ước lượng P_pass & Phân tầng nguyện vọng</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

bang_nganh_full = lay_bang_nganh()
kq_tu_van = None
if st.session_state.get("da_chay") and diem_nhap:
    kq_tu_van = advise(diem_nhap, muc_uu_tien=muc_ut_goc)

tab_tuvan, tab_sosanh, tab_tracuu, tab_mohinh = st.tabs([
    "Tư vấn & Gợi ý nguyện vọng",
    "So sánh trực tiếp các ngành",
    "Tra cứu điểm chuẩn 5 trường",
    "Phương pháp & Độ tin cậy",
])

# =========================================================
# TAB 1: TƯ VẤN & GỢI Ý NGUYỆN VỌNG
# =========================================================
with tab_tuvan:
    if not st.session_state.get("da_chay") or not diem_nhap:
        st.markdown("#### 5 trường đại học khối kỹ thuật trong hệ thống")
        hien_thi_5_truong(bang_nganh_full)

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Cách sử dụng hệ thống trong 3 bước")
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(
                """
                <div class="step-box">
                    <h4>Bước 1 · Nhập điểm thi</h4>
                    <p>Điền điểm từng môn (thang 10) cùng khu vực/đối tượng ưu tiên ở thanh bên trái, hoặc chọn nhanh một <b>Bộ điểm mẫu</b> để trải nghiệm ngay.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                """
                <div class="step-box">
                    <h4>Bước 2 · Định vị & Tránh bẫy điểm số</h4>
                    <p>Hệ thống quy đổi điểm về thứ hạng <b>Top% toàn quốc</b> trên 6 khối chuẩn để chỉ ra tổ hợp có lợi thế cạnh tranh cao nhất.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                """
                <div class="step-box">
                    <h4>Bước 3 · Phân tầng & Xuất nguyện vọng</h4>
                    <p>Tính xác suất <b>P_pass</b> từng ngành, chia nhóm <b>An toàn – Vừa sức – Thách thức</b> và xuất danh sách nguyện vọng ra file Excel/CSV.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        bang_khoi = kq_tu_van["khoi"]
        if bang_khoi.empty:
            st.error(kq_tu_van["nhan_xet"])
        else:
            nv_all = kq_tu_van["nguyen_vong"]
            khoi_tot_nhat = bang_khoi.iloc[0]
            diem_xet_max = float(bang_khoi["diem_xet_tuyen"].max())
            so_an_toan = int((nv_all["tang"] == "An toàn").sum()) if not nv_all.empty else 0
            so_vua_suc = int((nv_all["tang"] == "Vừa sức").sum()) if not nv_all.empty else 0
            so_thach_thuc = int((nv_all["tang"] == "Thách thức").sum()) if not nv_all.empty else 0

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                hien_thi_the_kpi(
                    "Tổ hợp lợi thế nhất (Mô-đun A)",
                    f"{khoi_tot_nhat['to_hop']} · {khoi_tot_nhat['diem_tong']}đ",
                    f"Top {khoi_tot_nhat['top_phan_tram']:.2f}% toàn quốc",
                    "#1f4e79",
                )
            with k2:
                hien_thi_the_kpi(
                    "Điểm xét tuyển cao nhất",
                    f"{diem_xet_max:.2f} điểm",
                    "Đã cộng ưu tiên quy đổi" if muc_ut_goc > 0 else "Điểm thi thô (không ưu tiên)",
                    "#0369a1",
                )
            with k3:
                hien_thi_the_kpi(
                    "Nhóm ngành An toàn",
                    f"{so_an_toan} ngành",
                    "Xác suất P_pass ≥ 75%",
                    "#15803d",
                )
            with k4:
                hien_thi_the_kpi(
                    "Vừa sức & Thách thức",
                    f"{so_vua_suc} vừa sức · {so_thach_thuc} thách thức",
                    "Xác suất P_pass từ 10% đến 75%",
                    "#d97706",
                )

            st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
            st.subheader("1. Định vị năng lực & Phân bố cơ hội theo trường")
            col_trai_1, col_phai_1 = st.columns([6, 5])

            with col_trai_1:
                df_ht_khoi = bang_khoi[[
                    "xep_hang_loi_the", "to_hop", "mon_thi",
                    "diem_tong", "diem_uu_tien", "diem_xet_tuyen",
                    "top_phan_tram", "thu_hang_uoc_tinh"
                ]].copy()
                df_ht_khoi.columns = [
                    "Hạng", "Tổ hợp", "Môn thi",
                    "Điểm thô", "Điểm ƯT", "Điểm xét",
                    "Top (%)", "Hạng ước tính"
                ]
                st.dataframe(df_ht_khoi, hide_index=True, width="stretch")

                if "CẢNH BÁO BẪY ĐIỂM SỐ" in kq_tu_van["nhan_xet"]:
                    st.warning(kq_tu_van["nhan_xet"])
                else:
                    st.success(kq_tu_van["nhan_xet"])

                if not nv_all.empty:
                    fig_truong = ve_co_hoi_theo_truong(nv_all)
                    st.pyplot(fig_truong)
                    plt.close(fig_truong)

            with col_phai_1:
                df_pv = lay_bang_phan_vi(2026)
                fig_pv = ve_vi_tri_pho_diem(df_pv, khoi_tot_nhat["to_hop"], float(khoi_tot_nhat["diem_tong"]))
                st.pyplot(fig_pv)
                plt.close(fig_pv)

            st.divider()
            st.subheader("2. Danh sách ngành học phù hợp & Xác suất trúng tuyển")

            f1, f2, f3, f4 = st.columns([3, 3, 2, 2])
            with f1:
                tu_khoa = st.text_input("Tìm tên hoặc mã ngành", placeholder="VD: Công nghệ thông tin, Cơ khí, IT1...")
            with f2:
                ds_tr_loc = st.multiselect(
                    "Trường đại học",
                    options=list(THONG_TIN_TRUONG.keys()),
                    default=list(THONG_TIN_TRUONG.keys()),
                )
            with f3:
                lua_chon_khoi = ["Tất cả tổ hợp hợp lệ"] + list(bang_khoi["to_hop"])
                khoi_loc_ui = st.selectbox("Tổ hợp xét tuyển", options=lua_chon_khoi)
            with f4:
                tang_loc_ui = st.selectbox(
                    "Nhóm phân tầng",
                    options=[
                        "Khả thi (P ≥ 10%)",
                        "An toàn (P ≥ 75%)",
                        "Vừa sức (40% – 75%)",
                        "Thách thức (10% – 40%)",
                        "Tất cả (kể cả Rất khó)",
                    ],
                )

            to_hop_tham_so = None if khoi_loc_ui == "Tất cả tổ hợp hợp lệ" else khoi_loc_ui
            kq_loc = advise(diem_nhap, truong=ds_tr_loc, to_hop_loc=to_hop_tham_so, muc_uu_tien=muc_ut_goc)
            nv = kq_loc["nguyen_vong"]

            if not nv.empty and tu_khoa.strip():
                kw = tu_khoa.strip().lower()
                nv = nv[
                    nv["nganh"].str.lower().str.contains(kw, na=False)
                    | nv["ma_nganh"].astype(str).str.lower().str.contains(kw, na=False)
                ]

            nv_truoc_tang = nv.copy()
            if not nv.empty:
                if tang_loc_ui.startswith("Khả thi"):
                    nv = nv[nv["p_pass"] >= 0.10]
                elif tang_loc_ui.startswith("An toàn"):
                    nv = nv[nv["tang"] == "An toàn"]
                elif tang_loc_ui.startswith("Vừa sức"):
                    nv = nv[nv["tang"] == "Vừa sức"]
                elif tang_loc_ui.startswith("Thách thức"):
                    nv = nv[nv["tang"] == "Thách thức"]

            if nv.empty:
                st.warning("Không có ngành nào khớp với điều kiện lọc hiện tại. Bạn có thể nới rộng bộ lọc trường hoặc nhóm phân tầng.")
            else:
                df_bang = nv[[
                    "truong", "ma_nganh", "nganh", "to_hop",
                    "diem_cua_ban", "diem_chuan_2025", "diem_chuan_du_bao_2026",
                    "chenh_lech", "p_pass", "tang"
                ]].copy()
                df_bang["p_pass_pct"] = (df_bang["p_pass"] * 100).round(1)
                df_bang = df_bang.drop(columns=["p_pass"])

                bang_style = df_bang.style.map(to_mau_tang, subset=["tang"])
                st.dataframe(
                    bang_style,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "truong": st.column_config.TextColumn("Trường"),
                        "ma_nganh": st.column_config.TextColumn("Mã ngành"),
                        "nganh": st.column_config.TextColumn("Tên ngành / Chương trình đào tạo", width="large"),
                        "to_hop": st.column_config.TextColumn("Tổ hợp"),
                        "diem_cua_ban": st.column_config.NumberColumn("Điểm xét", format="%.2f"),
                        "diem_chuan_2025": st.column_config.NumberColumn("Chuẩn 2025", format="%.2f"),
                        "diem_chuan_du_bao_2026": st.column_config.NumberColumn("Dự báo 2026", format="%.2f"),
                        "chenh_lech": st.column_config.NumberColumn("Chênh lệch", format="%+.2f"),
                        "tang": st.column_config.TextColumn("Phân tầng"),
                        "p_pass_pct": st.column_config.ProgressColumn(
                            "Xác suất P_pass",
                            format="%.1f%%",
                            min_value=0,
                            max_value=100,
                        ),
                    },
                )

            st.divider()
            st.subheader("3. Gợi ý thứ tự đăng ký nguyện vọng & Xuất file")
            st.caption(
                "Nguyên tắc lọc ảo Bộ GD&ĐT: đặt nguyện vọng Thách thức lên đầu để tối ưu cơ hội vào ngành mơ ước, "
                "ở giữa là các ngành Vừa sức, và chốt cuối bằng các ngành An toàn."
            )

            s1, s2, s3 = st.columns(3)
            n_thach_thuc = s1.number_input("Số NV Thách thức", 0, 10, 3)
            n_vua_suc = s2.number_input("Số NV Vừa sức", 0, 10, 4)
            n_an_toan = s3.number_input("Số NV An toàn", 0, 10, 3)

            ds_gy = goi_y_nguyen_vong(nv_truoc_tang, so_luong=(int(n_thach_thuc), int(n_vua_suc), int(n_an_toan)))
            if ds_gy.empty:
                st.info("Chưa có đủ ngành phù hợp để lập danh sách gợi ý.")
            else:
                ds_gy_ht = ds_gy[[
                    "truong", "ten_truong", "ma_nganh", "nganh", "to_hop",
                    "diem_cua_ban", "diem_chuan_2025", "diem_chuan_du_bao_2026", "p_pass", "tang"
                ]].copy()
                ds_gy_ht.insert(0, "Thứ tự NV", [f"NV{i}" for i in range(1, len(ds_gy_ht) + 1)])
                ds_gy_ht["Xác suất (%)"] = (ds_gy_ht["p_pass"] * 100).round(1)

                df_gy_view = ds_gy_ht[[
                    "Thứ tự NV", "truong", "ma_nganh", "nganh", "to_hop",
                    "diem_cua_ban", "diem_chuan_du_bao_2026", "Xác suất (%)", "tang"
                ]].rename(columns={
                    "truong": "Trường",
                    "ma_nganh": "Mã ngành",
                    "nganh": "Tên ngành",
                    "to_hop": "Tổ hợp",
                    "diem_cua_ban": "Điểm xét",
                    "diem_chuan_du_bao_2026": "Dự báo 2026",
                    "tang": "Nhóm",
                })
                st.dataframe(
                    df_gy_view.style.map(to_mau_tang, subset=["Nhóm"]),
                    hide_index=True,
                    width="stretch",
                )

                csv_bytes = ds_gy_ht.drop(columns=["p_pass"]).to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                st.download_button(
                    label="Tải danh sách nguyện vọng (.csv mở bằng Excel)",
                    data=csv_bytes,
                    file_name="danh_sach_nguyen_vong_2026.csv",
                    mime="text/csv",
                )

# =========================================================
# TAB 2: SO SÁNH TRỰC TIẾP CÁC NGÀNH
# =========================================================
with tab_sosanh:
    st.subheader("So sánh xu hướng điểm chuẩn & xác suất trúng tuyển giữa các ngành")
    df_chuan_std = bang_nganh_full[
        bang_nganh_full["is_standard_scale"] & bang_nganh_full["Diem_Chuan_2026_Du_Bao"].notna()
    ].copy()
    df_chuan_std["nhan_nganh"] = (
        df_chuan_std["school_code"] + " | " + df_chuan_std["major_code"].astype(str) + " - " + df_chuan_std["major_name"]
    )

    mac_dinh = df_chuan_std[
        df_chuan_std["major_name"].str.contains("Công nghệ thông tin", case=False, na=False)
    ]["nhan_nganh"].head(3).tolist()

    chon_ss = st.multiselect(
        "Chọn từ 1 đến 4 ngành muốn đặt lên bàn cân:",
        options=df_chuan_std["nhan_nganh"].tolist(),
        default=mac_dinh,
        max_selections=4,
    )

    if not chon_ss:
        st.info("Chọn ít nhất 1 ngành để xem biểu đồ xu hướng và phân phối điểm chuẩn dự báo.")
    else:
        sub_ss = df_chuan_std[df_chuan_std["nhan_nganh"].isin(chon_ss)].copy()
        diem_map = None
        if kq_tu_van and not kq_tu_van["khoi"].empty:
            diem_map = dict(zip(kq_tu_van["khoi"]["to_hop"], kq_tu_van["khoi"]["diem_xet_tuyen"]))

        fig_ss = ve_so_sanh_xu_huong(sub_ss, diem_xet_map=diem_map)
        st.pyplot(fig_ss)
        plt.close(fig_ss)

        bang_ss = sub_ss[[
            "school_code", "school_name", "major_code", "major_name",
            "combos_raw", "cutoff_2024", "cutoff_2025", "Diem_Chuan_2026_Du_Bao"
        ]].rename(columns={
            "school_code": "Mã trường",
            "school_name": "Tên trường",
            "major_code": "Mã ngành",
            "major_name": "Tên ngành",
            "combos_raw": "Tổ hợp xét tuyển",
            "cutoff_2024": "Chuẩn 2024",
            "cutoff_2025": "Chuẩn 2025",
            "Diem_Chuan_2026_Du_Bao": "Dự báo 2026",
        })
        st.dataframe(bang_ss, hide_index=True, width="stretch")

# =========================================================
# TAB 3: TRA CỨU ĐIỂM CHUẨN 5 TRƯỜNG
# =========================================================
with tab_tracuu:
    st.subheader("Tổng quan 5 trường Đại học Kỹ thuật Hà Nội")
    hien_thi_5_truong(bang_nganh_full)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    st.subheader("Tra cứu chi tiết điểm chuẩn 104 ngành (2024 – 2026)")

    tc1, tc2, tc3 = st.columns([2, 2, 3])
    with tc1:
        tr_tc = st.selectbox(
            "Lọc theo trường",
            options=["Tất cả 5 trường"] + list(THONG_TIN_TRUONG.keys()),
            format_func=lambda x: x if x == "Tất cả 5 trường" else f"{x} - {THONG_TIN_TRUONG[x]['ten']}",
        )
    with tc2:
        kh_tc = st.selectbox("Lọc theo tổ hợp", options=["Tất cả", "A00", "A01", "B00", "C00", "D01", "D07"])
    with tc3:
        kw_tc = st.text_input("Tìm tên ngành", placeholder="Nhập từ khóa ngành muốn tra cứu...")

    df_tc = bang_nganh_full.copy()
    if tr_tc != "Tất cả 5 trường":
        df_tc = df_tc[df_tc["school_code"] == tr_tc]
    if kh_tc != "Tất cả":
        df_tc = df_tc[df_tc["combos_raw"].astype(str).str.contains(kh_tc, na=False)]
    if kw_tc.strip():
        q = kw_tc.strip().lower()
        df_tc = df_tc[
            df_tc["major_name"].str.lower().str.contains(q, na=False)
            | df_tc["major_code"].astype(str).str.lower().str.contains(q, na=False)
        ]

    df_tc["Biến động 24-25"] = (df_tc["cutoff_2025"] - df_tc["cutoff_2024"]).round(2)
    st.dataframe(
        df_tc[[
            "school_code", "major_code", "major_name", "combos_raw",
            "cutoff_2024", "cutoff_2025", "Biến động 24-25", "Diem_Chuan_2026_Du_Bao"
        ]].rename(columns={
            "school_code": "Trường",
            "major_code": "Mã ngành",
            "major_name": "Tên ngành / Chương trình đào tạo",
            "combos_raw": "Tổ hợp xét tuyển",
            "cutoff_2024": "Chuẩn 2024",
            "cutoff_2025": "Chuẩn 2025",
            "Diem_Chuan_2026_Du_Bao": "Dự báo 2026",
        }),
        hide_index=True,
        width="stretch",
    )

# =========================================================
# TAB 4: PHƯƠNG PHÁP & ĐỘ TIN CẬY MÔ HÌNH
# =========================================================
with tab_mohinh:
    st.subheader("Kiến trúc mô hình & Kết quả kiểm định thực nghiệm")
    st.markdown(
        """
        Hệ thống kết hợp phân tích dữ liệu phổ điểm toàn quốc với mô hình Học máy theo 3 tầng xử lý:
        1. **Mô-đun A – Chuẩn hóa bách phân vị (Percentile Rank)**: Xử lý khoảng **3,4 triệu bản ghi** điểm thi THPT giai đoạn 2024–2026 thành bảng tra cứu thứ hạng cho 6 tổ hợp phổ biến (`A00, A01, B00, C00, D01, D07`), hỗ trợ phát hiện **bẫy điểm số**.
        2. **Mô-đun B – Dự báo điểm chuẩn (Ridge Regression)**: Kết hợp 14 đặc trưng lịch sử và chỉ số vĩ mô phổ điểm để dự báo điểm chuẩn 2026 cho **104 ngành** của 5 trường kỹ thuật.
        3. **Mô-đun C – Xác suất trúng tuyển ước lượng $P_{\\text{pass}}$**: Tính theo phân phối chuẩn tích lũy $P_{\\text{pass}} = \\Phi\\left(\\frac{X - \\hat{Y}}{\\sigma}\\right)$ với $\\sigma = \\text{RMSE} = 1.0931$, kiểm định bằng **Brier Score** và **Calibration Curve** trên 30.600 mẫu thí sinh thực tế.
        """
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        hien_thi_the_kpi("Sai số tuyệt đối (Test MAE)", f"{TEST_MAE:.4f} điểm", "Ridge Regression · R² = 0.8926", "#1f4e79")
    with m2:
        hien_thi_the_kpi("Độ lệch chuẩn sai số σ (RMSE)", f"{SIGMA:.4f} điểm", "Tham số độ bất định của P_pass", "#0369a1")
    with m3:
        hien_thi_the_kpi("Brier Score (Kiểm định P_pass)", f"{BRIER_SCORE:.4f}", "Tốt hơn ngưỡng cứng (0.1363)", "#15803d")

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    img_cal = os.path.join(BASE_DIR, "calibration_ppass.png")
    img_reg_candidates = [
        os.path.join(BASE_DIR, "danh_gia_mo_hinh.png"),
        os.path.join(PARENT_DIR, "MoHinh", "danh_gia_mo_hinh.png"),
    ]
    img_reg = next((p for p in img_reg_candidates if os.path.exists(p)), None)

    c_img1, c_img2 = st.columns(2)
    with c_img1:
        if img_reg:
            st.markdown("**Đánh giá mô hình dự báo điểm chuẩn (Bước 4)**")
            st.image(img_reg, width="stretch")
    with c_img2:
        if os.path.exists(img_cal):
            st.markdown("**Đánh giá độ hiệu chỉnh xác suất P_pass (Bước 5)**")
            st.image(img_cal, width="stretch")

    st.caption(
        "Lưu ý miễn trừ: Kết quả dự báo và xác suất P_pass là công cụ tham khảo dựa trên dữ liệu lịch sử 2024–2026, "
        "chưa bao gồm biến động chỉ tiêu đột ngột hoặc tiêu chí phụ của từng trường."
    )

st.markdown(
    """
    <div class="footer-note">
        Đồ án 1 · Xây dựng mô hình tư vấn chọn khối thi và ngành học tối ưu (2024 – 2026) · Trường Đại học Mỏ - Địa chất (HUMG)
    </div>
    """,
    unsafe_allow_html=True,
)
