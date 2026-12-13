"""G053 ADAS-DataEngine. Dashboard from p1/round2-test-normal-demo, adapted to CPU."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from cvat_export import export_cvat_xml
from runtime import DATA, EXAMPLES, ROOT, filtered, image_rgb, predict, preview_frame, render_video


@st.cache_data(show_spinner=False)
def load_diag_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(DATA / filename)


def load_diag_json(filename: str) -> dict:
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


cfg = load_diag_json("protocol.json")
PRIMARY_METRIC = str(cfg.get("winner_metric", "mAP50"))
PRIMARY_LABEL = "mAP@50" if PRIMARY_METRIC == "mAP50" else ("mAP@50:95" if PRIMARY_METRIC == "mAP" else PRIMARY_METRIC)
MODEL_NAME = Path(str((cfg.get("baseline") or {}).get("model", "yolo26m.pt"))).stem.upper()

# ----------------------------------------------------------------------------- page setup & styling
st.set_page_config(
    page_title=f"K5_L23_G053_V1 · Hard Example Fine-Tuning (BDD100K · {MODEL_NAME})",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(135deg, #0b1220 0%, #162238 55%, #1d2b45 100%);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 14px;
    padding: 20px 26px;
    margin-bottom: 18px;
    color: #f8fafc;
}
.hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 1.75rem;
    color: #38bdf8;
}
.hero-banner p {
    margin: 0;
    color: #cbd5e1;
    font-size: 0.96rem;
}
.info-card {
    background: #0f172a;
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 12px 16px;
    color: #e2e8f0;
    margin: 8px 0 14px 0;
}
/* The original five columns stay readable on laptop screens. */
[data-testid="stMain"] [data-testid="stMetric"] { container-type: inline-size; }
[data-testid="stMain"] [data-testid="stMetricValue"] {
    font-size: clamp(1.1rem, 17cqi, 2.25rem);
}
[data-testid="stMain"] [data-testid="stMetricValue"] > div {
    white-space: normal;
    overflow-wrap: anywhere;
    line-height: 1.25;
}
[data-testid="stMain"] [data-testid="stMetricLabel"] p { white-space: normal; }
@media (max-width: 1430px) {
    [data-testid="stMainBlockContainer"] { padding-inline: clamp(1rem, 2.5vw, 2.25rem); }
    [role="tab"] p { font-size: .81rem; }
}
@media (max-width: 750px) {
    .hero-banner { padding: 14px 16px; }
    .hero-banner h1 { font-size: 1.3rem; }
    .hero-banner p { font-size: .9rem; }
    [data-testid="stMainBlockContainer"] { padding-top: 4rem; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CLASS_COLORS = [
    (56, 189, 248),   # pedestrian - sky
    (52, 211, 153),   # car - emerald
    (167, 139, 250),  # truck - violet
    (244, 114, 182),  # bus - pink
    (250, 204, 21),   # traffic sign - yellow
    (251, 146, 60),   # extra 1
    (45, 212, 191),   # extra 2
    (248, 113, 113),  # extra 3
]


def draw_detections_with_gt(rgb_img: np.ndarray, preds_r, gt_rows: pd.DataFrame | None,
                            names: list[str], show_gt: bool = False) -> np.ndarray:
    """Draw YOLO predictions (solid colored boxes) and optional Ground Truth (dashed bright green)."""
    img = rgb_img.copy()
    if show_gt and gt_rows is not None and len(gt_rows):
        for r in gt_rows.itertuples():
            x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
            step = 10
            for x in range(x1, x2, step * 2):
                cv2.line(img, (x, y1), (min(x + step, x2), y1), (0, 255, 180), 2)
                cv2.line(img, (x, y2), (min(x + step, x2), y2), (0, 255, 180), 2)
            for y in range(y1, y2, step * 2):
                cv2.line(img, (x1, y), (x1, min(y + step, y2)), (0, 255, 180), 2)
                cv2.line(img, (x2, y), (x2, min(y + step, y2)), (0, 255, 180), 2)
            lbl = f"GT:{names[int(r.cls)]}"
            cv2.putText(img, lbl, (x1, max(14, y2 + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 180), 1, cv2.LINE_AA)

    boxes = preds_r
    if len(boxes):
        xyxy = boxes[:, :4]
        cls_ids = boxes[:, 5].astype(int)
        confs = boxes[:, 4]
        for (x1, y1, x2, y2), c, cf in zip(xyxy, cls_ids, confs):
            col = CLASS_COLORS[c % len(CLASS_COLORS)]
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, p1, p2, col, 2)
            txt = f"{names[c]} {cf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (p1[0], max(0, p1[1] - th - 6)), (p1[0] + tw + 4, p1[1]), col, -1)
            cv2.putText(img, txt, (p1[0] + 2, max(th + 2, p1[1] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 23, 42), 1, cv2.LINE_AA)
    return img


def get_champion_info(ps_df: pd.DataFrame, res_df: pd.DataFrame) -> tuple[str, str]:
    """Return (diag_tag e.g. 'R1_E2_hard100', registry_key e.g. 'R1 · E2_hard100') of best non-control model."""
    controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
    if not ps_df.empty:
        sort_col = "primary_all" if "primary_all" in ps_df.columns else ("mAP50_all" if PRIMARY_METRIC == "mAP50" else "mAP_all")
        sub = ps_df[~ps_df["exp"].isin(controls)]
        br = (sub if len(sub) else ps_df).sort_values(sort_col, ascending=False).iloc[0]
        rnd, exp = int(br["round"]), str(br["exp"])
    elif not res_df.empty:
        sub = res_df[(res_df["slice"] == "all") & (~res_df["exp"].isin(controls))]
        col = PRIMARY_METRIC if PRIMARY_METRIC in sub.columns else "mAP50"
        br = sub.sort_values(col, ascending=False).iloc[0]
        rnd, exp = int(br["round"]), str(br["exp"])
    else:
        return "R1_E2_hard100", "R1 · E2_hard100"
    if rnd == 0:
        n_base = int((cfg.get("split") or {}).get("n_base", 10000))
        return "baseline", f"M0 · Baseline ({n_base:,} D_base)"
    return f"R{rnd}_{exp}", f"R{rnd} · {exp}"


def compute_single_image_unc_score(preds_r, w_c: np.ndarray, unc_conf_min: float = 0.10, conf_thr: float = 0.30) -> float:
    """Exact label-free E5 uncertainty score formula for any single external image."""
    b = preds_r
    if b is None or len(b) == 0:
        return 0.0
    confs = b[:, 4]
    clss = b[:, 5].astype(int)
    mask = confs >= unc_conf_min
    if not mask.any():
        return 0.0
    c = confs[mask]
    raw = float(np.sum(w_c[clss[mask]] * 4.0 * c * (1.0 - c)))
    n_conf = int(np.sum(confs >= conf_thr))
    return raw / float(np.sqrt(max(n_conf, 1)))


def build_dynamic_rq_rows(ps_df: pd.DataFrame) -> pd.DataFrame:
    """Build RQ1–RQ4 summary directly from measured runs/ metrics (no hardcoded numbers)."""
    if ps_df.empty:
        return pd.DataFrame()
    pcol = "primary_all" if "primary_all" in ps_df.columns else ("mAP50_all" if PRIMARY_METRIC == "mAP50" else "mAP_all")
    hcol = "primary_test_hard" if "primary_test_hard" in ps_df.columns else "mAP50_test_hard"
    ncol = "primary_test_normal" if "primary_test_normal" in ps_df.columns else "mAP50_test_normal"
    controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
    r1 = ps_df[ps_df["round"] == 1].set_index("exp")
    r2 = ps_df[ps_df["round"] >= 2]
    base_s = ps_df[ps_df["round"] == 0]
    base_val = float(base_s.iloc[0][pcol]) if len(base_s) else float("nan")
    k_val = int(cfg.get("budget_k", 2000))

    r1_non_ctrl = ps_df[(ps_df["round"] == 1) & (~ps_df["exp"].isin(controls))].sort_values(pcol, ascending=False)
    r1_best = r1_non_ctrl.iloc[0] if len(r1_non_ctrl) else None

    rows = []
    # RQ1: Hard vs Random
    if r1_best is not None and "E1_random" in r1.index:
        e1 = r1.loc["E1_random"]
        dv = float(r1_best[pcol]) - float(e1[pcol])
        dh = float(r1_best[hcol]) - float(e1[hcol]) if hcol in r1.columns else float("nan")
        rows.append({
            "RQ": "RQ1",
            "Câu hỏi": f"Cùng K={k_val:,} ảnh, chọn ảnh khó có hơn chọn ngẫu nhiên (E1_random)?",
            "Kết luận": "CÓ ✔" if dv > 0 else "Chưa vượt",
            "Bằng chứng thực đo": f"R1 {r1_best['exp']} ({r1_best[pcol]:.2f}%) vs E1_random ({e1[pcol]:.2f}%): Δ = {dv:+.2f}% | Test_hard Δ = {dh:+.2f}%",
        })
    # RQ2: Mix ratio
    mix_exps = [e for e in ["E2_hard100", "E3_mix70", "E4_mix50"] if e in r1.index]
    if mix_exps:
        ordered = sorted(mix_exps, key=lambda e: float(r1.loc[e, pcol]), reverse=True)
        chain = " > ".join(f"{e} ({r1.loc[e, pcol]:.2f}%)" for e in ordered)
        top_e = ordered[0]
        norm_txt = f"; Test_normal = {r1.loc[top_e, ncol]:.2f}%" if (ncol in r1.columns and not pd.isna(r1.loc[top_e, ncol])) else ""
        rows.append({
            "RQ": "RQ2",
            "Câu hỏi": "100% ảnh khó hay trộn khó + dễ? Tỷ lệ nào tốt nhất?",
            "Kết luận": f"{top_e} dẫn đầu ✔",
            "Bằng chứng thực đo": f"{chain}{norm_txt}",
        })
    # RQ3: Multi-round (R2/R3)
    if not r2.empty and r1_best is not None:
        r2_best = r2.sort_values(pcol, ascending=False).iloc[0]
        d_r2 = float(r2_best[pcol]) - float(r1_best[pcol])
        max_rnd = int(r2["round"].max())
        q_rnd = f"Vòng 2–{max_rnd}" if max_rnd >= 3 else "Vòng 2"
        rows.append({
            "RQ": "RQ3",
            "Câu hỏi": f"Lặp {q_rnd} có tiếp tục cải thiện so với Vòng 1 không?",
            "Kết luận": f"Tăng thêm ({r2_best['label']}) ✔" if d_r2 > 0 else f"Chạm ngưỡng ({r2_best['release_gate']})",
            "Bằng chứng thực đo": f"{r2_best['label']} ({r2_best[pcol]:.2f}%) vs R1 {r1_best['exp']} ({r1_best[pcol]:.2f}%): Δ = {d_r2:+.2f}% (so với Baseline: {r2_best['delta_all']:+.2f}%)",
        })
    else:
        rows.append({
            "RQ": "RQ3",
            "Câu hỏi": "Lặp Vòng 2 có tiếp tục cải thiện so với Vòng 1 không?",
            "Kết luận": "Đang chờ chạy Vòng 2",
            "Bằng chứng thực đo": "Chạy notebook 03c_round2_and_demo_prep.ipynb để bổ sung kết quả Vòng 2.",
        })
    # RQ4: Label-free E5
    if "E5_uncertainty" in r1.index and r1_best is not None:
        e5 = r1.loc["E5_uncertainty"]
        gain_e5 = float(e5[pcol]) - base_val
        gain_best = max(float(r1_best[pcol]) - base_val, 1e-6)
        keep_pct = 100.0 * gain_e5 / gain_best
        sp_txt = f", Spearman(unc, hard) = {cfg['spearman']:.4f}"
        rows.append({
            "RQ": "RQ4",
            "Câu hỏi": "Không dùng nhãn (label-free E5) giữ được bao nhiêu cải thiện?",
            "Kết luận": f"Giữ {keep_pct:.1f}% mức tăng ✔",
            "Bằng chứng thực đo": f"E5_uncertainty ({e5[pcol]:.2f}%, {gain_e5:+.2f}% vs Baseline){sp_txt}",
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- sidebar & header
names = cfg["classes"]
res_df = load_diag_csv("results.csv").drop_duplicates(["round", "exp", "slice"], keep="last")
ps_gate = load_diag_csv("plasticity_stability_gate.csv")
champ_tag, champ_reg_key = get_champion_info(ps_gate, res_df)
weights_map = cfg["models"]
onnx_bench = load_diag_json("benchmark.json")

p_all_col = "primary_all" if (not ps_gate.empty and "primary_all" in ps_gate.columns) else "mAP50_all"
p_hard_col = "primary_test_hard" if (not ps_gate.empty and "primary_test_hard" in ps_gate.columns) else "mAP50_test_hard"
p_norm_col = "primary_test_normal" if (not ps_gate.empty and "primary_test_normal" in ps_gate.columns) else "mAP50_test_normal"

with st.sidebar:
    st.markdown("### 🚗 K5_L23_G053_V1 · ADAS 5-Class")
    st.caption(f"Hard Example Fine-Tuning · {MODEL_NAME} · {PRIMARY_LABEL}")
    st.divider()

    if not ps_gate.empty:
        controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
        cand_ps = ps_gate[~ps_gate["exp"].isin(controls)]
        best_row = (cand_ps if len(cand_ps) else ps_gate).sort_values(p_all_col, ascending=False).iloc[0]
        base_row = ps_gate[ps_gate["round"] == 0].iloc[0]
        st.metric("🏆 Model dẫn đầu", str(best_row["label"]))
        c1, c2 = st.columns(2)
        c1.metric(PRIMARY_LABEL, f"{best_row[p_all_col]:.2f}%", f"{best_row['delta_all']:+.2f}%")
        c2.metric("Test_hard", f"{best_row[p_hard_col]:.2f}%", f"{best_row['delta_test_hard']:+.2f}%")
        if p_norm_col in best_row and not pd.isna(best_row.get(p_norm_col)):
            st.metric("Test_normal (Stability)", f"{best_row[p_norm_col]:.2f}%",
                      f"{best_row['delta_test_normal']:+.2f}%")
        st.caption(f"mAP@50:95: **{best_row['mAP_all']:.2f}%** · Gate: **{best_row['release_gate']}** · Base: {base_row[p_all_col]:.2f}%")
    elif not res_df.empty:
        sub_all = res_df[res_df["slice"] == "all"].sort_values(PRIMARY_METRIC, ascending=False)
        if len(sub_all):
            top_r = sub_all.iloc[0]
            st.metric("🏆 Model dẫn đầu", f"R{int(top_r['round'])} {top_r['exp']}" if int(top_r["round"]) > 0 else "Baseline")
            st.metric(PRIMARY_LABEL, f"{top_r[PRIMARY_METRIC] * 100:.2f}%", f"mAP@50:95 = {top_r['mAP'] * 100:.2f}%")
    st.divider()

    st.markdown("#### 📦 Model Registry")
    if weights_map:
        for k in weights_map:
            st.markdown(f"- `{k}`")
    else:
        st.caption("Chưa có mô hình.")
    if onnx_bench:
        st.markdown(f"- `Benchmark ONNX`: **{onnx_bench.get('model_label')}** ({onnx_bench.get('onnx_size_mb')} MB)")
    st.divider()
    st.markdown("#### ⚙️ Giao thức cố định")
    _imgsz = cfg.get("eval", {}).get("imgsz", 960)
    _k = int(cfg.get("budget_k", 2000))
    _n_cls = len(names)
    _min_box = (cfg.get("split") or {}).get("min_box_size", 16)
    _stats = cfg["stats"]
    _n_test_h = _stats["test_hard"]["count"]
    _n_test_n = _stats["test_normal"]["count"]
    _split_counts = {k: _stats[k]["count"] for k in ("base", "pool", "dev", "test")}
    _tot_imgs = sum(_split_counts.values())
    st.caption(
        f"- Kiến trúc: **{MODEL_NAME}** (`imgsz={_imgsz}`, `{_n_cls}` class, `min_box={_min_box}px`)\n"
        f"- Chỉ số chính: **`{PRIMARY_LABEL}`** (phụ: `mAP@50:95`)\n"
        f"- Ngân sách Vòng 1: `budget_k = {_k:,}` ảnh\n"
        f"- Dữ liệu: `{_tot_imgs:,}` ảnh BDD100K (`0` trùng lặp)\n"
        f"- Test độc lập: `Test_hard ({_n_test_h:,})` + `Test_normal ({_n_test_n:,})`\n"
        f"- Seed cố định: `{cfg.get('seed', 42)}` · Paired Bootstrap 95% CI"
    )

    st.caption("Bản nghiên cứu · 9 mô hình ONNX trên CPU. Chỉ dùng để kiểm thử, không dùng để điều khiển phương tiện.")

_has_r3 = "r3" in weights_map.values()
_round_chain = "Vòng 0 → Vòng 1 → Vòng 2 → Vòng 3" if _has_r3 else "Vòng 0 → Vòng 1 → Vòng 2"

st.markdown(
    f"""
    <div class="hero-banner">
      <h1>Hard Example Fine-Tuning trên BDD100K ADAS (5-Class) · {MODEL_NAME}</h1>
      <p>Vòng lặp Data-Centric AI khép kín ({_round_chain}) — Đào đúng mẫu model làm sai để vá lỗi edge case mà không quên cảnh thông thường (Test_normal).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

audit_meta = load_diag_json("label_noise_audit.json")
_n_rev = int(audit_meta.get("total_reviewed", 0) or 0) if audit_meta else 0
_fig_dir = ROOT / "assets"

_tab2_lbl = (
    f"2️⃣ Failure Analysis & Audit {audit_meta.get('label_issue_pct', 0):.1f}%"
    if _n_rev > 0 else "2️⃣ Failure Analysis & Audit"
)
_tab3_lbl = "3️⃣ Kết quả R1–R3 & Release Gate" if _has_r3 else "3️⃣ Kết quả R1–R2 & Release Gate"

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1️⃣ Tổng quan & Weak Slices",
    _tab2_lbl,
    _tab3_lbl,
    "4️⃣ Phòng Lab So sánh Ảnh",
    "5️⃣ Video ADAS & ONNX FPS",
], on_change="rerun", key="section")


# ============================================================================= TAB 1
def overview():
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tổng dữ liệu BDD100K", f"{_tot_imgs:,} ảnh" if _tot_imgs else "41,972 ảnh", "0 ảnh trùng lặp")
    if not ps_gate.empty:
        controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
        base_r = ps_gate[ps_gate["round"] == 0].iloc[0]
        cand_ps = ps_gate[~ps_gate["exp"].isin(controls)]
        best_r = (cand_ps if len(cand_ps) else ps_gate).sort_values(p_all_col, ascending=False).iloc[0]
        k2.metric(f"Baseline M0 ({_split_counts.get('base', 10000):,})", f"{base_r[p_all_col]:.2f}%", f"mAP@50:95: {base_r['mAP_all']:.2f}%")
        k3.metric(f"Model tốt nhất ({best_r['label']})", f"{best_r[p_all_col]:.2f}%", f"{best_r['delta_all']:+.2f} pts vs M0")
        if "AP_rare" in best_r and not pd.isna(best_r.get("AP_rare")):
            k4.metric("Class hiếm (Bus/Truck)", f"{best_r['AP_rare']:.2f}%", f"{best_r['delta_rare']:+.2f} pts")
        elif not pd.isna(best_r.get("AP_VRU")):
            k4.metric("VRU Pedestrian AP", f"{best_r['AP_VRU']:.2f}%", f"{best_r['delta_VRU']:+.2f} pts")
    if audit_meta and _n_rev > 0:
        k5.metric(f"Nhiễu nhãn Top-{_n_rev}", f"{audit_meta.get('label_issue_pct', 0):.1f}%",
                  f"{audit_meta.get('label_issue_count', 0)}/{_n_rev} ảnh lỗi GT")
    else:
        k5.metric("Cấu hình ADAS ROI", f"{_n_cls} lớp ≥{_min_box}px", f"imgsz={_imgsz}")

    st.subheader("Kiến trúc vòng lặp Data Engine (Hard Example Fine-Tuning)")
    col_a, col_b = st.columns(2)
    img_loop = ROOT / "assets" / "loop_overview.jpg"
    img_steps = ROOT / "assets" / "loop_steps.jpg"
    if img_loop.exists():
        col_a.image(str(img_loop), caption="Vòng lặp Hard Example Fine-Tuning khép kín (Vòng 1 E0–E5 & Vòng 2 tích lũy)", width="stretch")
    if img_steps.exists():
        col_b.image(str(img_steps), caption="Quy trình 6 bước từ Baseline → Mine → Build → Review → Train → Eval → Winner", width="stretch")

    st.subheader("Kiểm toán chia dữ liệu Zero-Leakage (Khóa cứng D_test)")
    _rows_sp = []
    for _sp, _lbl, _src, _role in [
        ("base", "D_base", "train", "Huấn luyện Baseline M0 & nguồn ảnh dễ replay"),
        ("pool", "D_pool", "train", f"Mỏ đào ảnh khó (ngân sách K={_k:,} ảnh/vòng)"),
        ("dev", "D_dev", "train", "Early stopping & Validation Gate chọn checkpoint"),
        ("test_hard", "D_test → Test_hard", "val chính thức (LOCKED)", "Đánh giá độc lập tình huống khó (night ∪ rain_snow ∪ has_rare) — CẤM mining"),
        ("test_normal", "D_test → Test_normal", "val chính thức (LOCKED)", "Regression Suite độc lập (~test_hard) kiểm chứng không quên cảnh thường"),
    ]:
        _d = _stats[_sp]
        _rows_sp.append({
            "Tập dữ liệu": _lbl, "Số ảnh": f"{_d['count']:,}", "Nguồn BDD100K": _src,
            "% Ban đêm": f"{100*_d['night']:.1f}%",
            "% Class hiếm": f"{100*_d['rare']:.1f}%", "Vai trò": _role,
        })
    st.dataframe(pd.DataFrame(_rows_sp), width="stretch", hide_index=True)
    st.info(
        "**Chống rò rỉ dữ liệu:** Mỗi ảnh BDD100K trích 1 frame/video độc lập; "
        "`D_base ∩ D_pool ∩ D_dev ∩ D_test = ∅` (tổng trùng = **0**). Bộ lọc ADAS ROI (`min_box_size = 16 px`) áp dụng đồng nhất cho cả train và val."
    )

    st.subheader("Ma trận điểm yếu 2D thực tế trên BDD100K D_test")
    tw_df = load_diag_csv("timeofday_weather_matrix.csv")
    ca_df = load_diag_csv("condition_attribute_matrix.csv")
    if not tw_df.empty and not ca_df.empty:
        c_sel1, c_sel2 = st.columns([1.4, 1.0])
        m_pref = f"{PRIMARY_METRIC}_" if any(c.startswith(f"{PRIMARY_METRIC}_") for c in tw_df.columns) else "mAP_"
        metric_opts = [m for m in ["mAP50", "mAP"] if any(c.startswith(f"{m}_") for c in tw_df.columns)]
        pick_metric = c_sel2.radio("Chỉ số hiển thị:", metric_opts, index=0, horizontal=True, key="tab1_metric") if metric_opts else "mAP50"
        m_pref = f"{pick_metric}_"
        avail_m = [c.replace(m_pref, "") for c in tw_df.columns if c.startswith(m_pref)]
        def_idx = avail_m.index(champ_tag) if champ_tag in avail_m else len(avail_m) - 1
        sel_m = c_sel1.selectbox("Chọn model hiển thị trên ma trận 2D:", avail_m, index=def_idx, key="tab1_mat_m")
        mc1, mc2 = st.columns(2)
        with mc1:
            tods = ["daytime", "dawn/dusk", "night"]
            weathers = ["clear", "partly cloudy", "overcast", "rainy", "snowy"]
            pm = tw_df.pivot(index="timeofday", columns="weather", values=f"{m_pref}{sel_m}").reindex(index=tods, columns=weathers)
            pn = tw_df.pivot(index="timeofday", columns="weather", values="n_images").reindex(index=tods, columns=weathers)
            txt = [[f"n={int(pn.iloc[i,j])}<br><b>{pm.iloc[i,j]:.1f}%</b>" if not pd.isna(pm.iloc[i,j]) else f"n={int(pn.iloc[i,j])}"
                    for j in range(len(weathers))] for i in range(len(tods))]
            _zvals = pm.to_numpy(dtype=float)
            _zmin = float(np.nanmin(_zvals)) if not np.all(np.isnan(_zvals)) else 20.0
            _zmax = float(np.nanmax(_zvals)) if not np.all(np.isnan(_zvals)) else 80.0
            fig_tw = go.Figure(data=go.Heatmap(
                z=_zvals, x=weathers, y=tods, text=txt, texttemplate="%{text}",
                colorscale="YlOrRd_r", zmin=max(0.0, _zmin - 2.0), zmax=min(100.0, _zmax + 2.0),
                colorbar_title=f"{pick_metric} (%)"
            ))
            fig_tw.update_layout(title=f"Timeofday × Weather — {pick_metric} ({sel_m})", height=360, margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_tw, width="stretch")
        with mc2:
            conds = ["daytime", "dawn/dusk", "night", "rain_snow"]
            attrs = ["large", "medium", "small", "occluded", "truncated", "crowded"]
            rec_col = f"recall_{sel_m}" if f"recall_{sel_m}" in ca_df.columns else [c for c in ca_df.columns if c.startswith("recall_")][-1]
            pr = ca_df.pivot(index="condition", columns="attribute", values=rec_col).reindex(index=conds, columns=attrs)
            pw = ca_df.pivot(index="condition", columns="attribute", values="is_weak_baseline").reindex(index=conds, columns=attrs)
            txt2 = [[f"{'▼ ' if bool(pw.iloc[i,j]) else ''}{pr.iloc[i,j]:.1f}%" if not pd.isna(pr.iloc[i,j]) else "-"
                     for j in range(len(attrs))] for i in range(len(conds))]
            fig_ca = go.Figure(data=go.Heatmap(
                z=pr.to_numpy(), x=attrs, y=conds, text=txt2, texttemplate="%{text}",
                colorscale="YlGnBu", zmin=40, zmax=95, colorbar_title="Recall (%)"
            ))
            fig_ca.update_layout(title=f"Điều kiện × Thuộc tính — Recall@0.30 ({sel_m}, ▼ = weak)", height=360, margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_ca, width="stretch")
    else:
        st.info("Chưa có dữ liệu ma trận 2D — chạy `python -m pipeline.diagnostics` để tạo.")

    st.subheader("Chẩn đoán nguyên nhân: Recall theo Slice vs. % trong tập train")
    rvs = load_diag_csv("recall_vs_train_share.csv")
    if not rvs.empty:
        dim_pick = st.multiselect("Lọc chiều phân tích:", sorted(rvs["dim"].unique()), default=["size", "occluded", "timeofday", "class"])
        st.dataframe(rvs[rvs["dim"].isin(dim_pick)], width="stretch", hide_index=True)


# ============================================================================= TAB 2
def audit():
    _rev_disp = _n_rev if _n_rev > 0 else len(load_diag_csv("review.csv"))
    st.subheader(f"Audit thủ công Top-{_rev_disp} ảnh khó nhất: Lỗi dữ liệu hay Lỗi model?")
    if audit_meta and audit_meta.get("buckets"):
        buckets = audit_meta["buckets"]
        bcols = ["#0d9488", "#6366f1", "#f97316", "#64748b"]
        fig_aud = go.Figure()
        for b, col in zip(buckets, bcols):
            fig_aud.add_trace(go.Bar(
                y=[f"Top-{_rev_disp} Hard"], x=[b["pct"]], orientation="h", name=f"{b['label']} ({b['count']} ảnh)",
                text=f"{b['pct']:.1f}% ({b['count']})", textposition="inside",
                marker_color=col, textfont=dict(color="white", size=13),
            ))
        fig_aud.update_layout(
            barmode="stack", height=165, xaxis=dict(range=[0, 100], title=f"% trong Top-{_rev_disp} ảnh có hard_score cao nhất"),
            yaxis=dict(showticklabels=False), margin=dict(t=20, b=35, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
        )
        st.plotly_chart(fig_aud, width="stretch")

        rk = audit_meta.get("by_rank", {})
        a1, a2, a3, a4 = st.columns(4)
        if _rev_disp <= 100 and "top_25" in rk:
            a1.metric("Nhiễu nhãn Top-25", f"{rk['top_25']['pct']}%", f"{rk['top_25']['count']}/{rk['top_25']['n']} ảnh")
            a2.metric("Nhiễu nhãn Top-50", f"{rk['top_50']['pct']}%", f"{rk['top_50']['count']}/{rk['top_50']['n']} ảnh")
            a3.metric(f"Nhiễu nhãn Top-{_rev_disp}", f"{audit_meta.get('label_issue_pct', 0)}%", f"{audit_meta.get('label_issue_count', 0)}/{_rev_disp} ảnh")
        else:
            a1.metric("Nhiễu nhãn Top-50", f"{rk.get('top_50', {}).get('pct', 0)}%", f"{rk.get('top_50', {}).get('count', 0)}/50 ảnh")
            a2.metric("Nhiễu nhãn Top-100", f"{rk.get('top_100', {}).get('pct', 0)}%", f"{rk.get('top_100', {}).get('count', 0)}/100 ảnh")
            a3.metric(f"Nhiễu nhãn Top-{_rev_disp}", f"{audit_meta.get('label_issue_pct', 0)}%", f"{audit_meta.get('label_issue_count', 0)}/{_rev_disp} ảnh")
        a4.metric("Ca khó thật do Model", f"{audit_meta.get('genuine_model_error_pct', 0)}%", f"{audit_meta.get('genuine_model_error_count', 0)}/{_rev_disp} ảnh")
    else:
        st.info("200 ảnh được xếp hạng theo độ khó. Nhóm chưa chấm nhãn thủ công nên chưa có tỉ lệ nhiễu nhãn.")

    col_cm, col_tide = st.columns([1.25, 0.95])
    with col_cm:
        st.subheader("Confusion Matrix + cột Miss")
        cm_files = sorted((DATA).glob("confusion_matrix_*.csv"))
        if cm_files:
            cm_labels = [f.stem.replace("confusion_matrix_", "") for f in cm_files]
            cm_def = cm_labels.index(champ_tag) if champ_tag in cm_labels else len(cm_labels) - 1
            cm_pick = st.selectbox("Model xem Confusion Matrix:", cm_labels, index=cm_def)
            cm_df = pd.read_csv(DATA / f"confusion_matrix_{cm_pick}.csv", index_col=0)
            keep_c = [c for c in cm_df.index if c != "train"]
            mat = cm_df.loc[keep_c, keep_c + ["Miss"]]
            fig_cm = go.Figure(data=go.Heatmap(
                z=mat.to_numpy(), x=list(mat.columns), y=list(mat.index),
                text=[[f"{v:.1f}%" if v >= 0.5 else "" for v in row] for row in mat.to_numpy()],
                texttemplate="%{text}", colorscale="Blues", zmin=0, zmax=95,
            ))
            fig_cm.update_layout(height=420, xaxis_title="Dự đoán (hoặc Miss/FN)", yaxis_title="Ground Truth",
                                 margin=dict(t=20, b=40, l=20, r=20))
            st.plotly_chart(fig_cm, width="stretch")

    with col_tide:
        st.subheader(f"TIDE Oracle Δ {PRIMARY_LABEL} — Baseline")
        tide_df = load_diag_csv("tide_oracle_baseline.csv")
        if not tide_df.empty:
            dcol = "delta_primary_pts" if "delta_primary_pts" in tide_df.columns else "delta_mAP_pts"
            fig_tide = px.bar(
                tide_df.iloc[::-1], x=dcol, y="error_type", orientation="h",
                text=tide_df.iloc[::-1].apply(lambda r: f"+{r[dcol]:.2f} pts ({int(r['count']):,})", axis=1),
                color=dcol, color_continuous_scale="OrRd",
            )
            fig_tide.update_layout(height=420, showlegend=False, coloraxis_showscale=False,
                                   xaxis_title=f"Δ {PRIMARY_LABEL} tăng thêm nếu sửa hoàn toàn (điểm %)", yaxis_title="",
                                   margin=dict(t=20, b=40, l=10, r=25))
            fig_tide.update_traces(textposition="outside")
            st.plotly_chart(fig_tide, width="stretch")

    st.divider()
    st.subheader("Trình duyệt tương tác ảnh cần rà soát (`review_sheet.csv`)")
    rev_csv = DATA / "review.csv"
    if rev_csv.exists():
        rev = pd.read_csv(rev_csv, keep_default_na=False)
        f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.4, 1.2])
        issue_f = f1.selectbox("Lọc nhãn nhiễu (`label_issue`):", ["Tất cả", "y (Lỗi nhãn GT)", "n (Lỗi thật của model)"])
        tod_f = f2.multiselect("Thời điểm (`timeofday`):", sorted(rev["timeofday"].dropna().unique()), default=[])
        kw_f = f3.text_input("Tìm trong ghi chú (`note`):", placeholder="vd: sai class, thiếu nhãn, gộp...")
        rank_rng = f4.slider("Khoảng hạng (`rank`):", 1, max(int(rev["rank"].max()), 2), (1, min(30, int(rev["rank"].max()))))

        sub_rev = rev[(rev["rank"] >= rank_rng[0]) & (rev["rank"] <= rank_rng[1])].copy()
        if issue_f.startswith("y"):
            sub_rev = sub_rev[sub_rev["label_issue"].astype(str).str.lower().str.strip() == "y"]
        elif issue_f.startswith("n"):
            sub_rev = sub_rev[sub_rev["label_issue"].astype(str).str.lower().str.strip() == "n"]
        if tod_f:
            sub_rev = sub_rev[sub_rev["timeofday"].isin(tod_f)]
        if kw_f.strip():
            sub_rev = sub_rev[sub_rev["note"].fillna("").str.contains(kw_f.strip(), case=False, regex=False)]

        st.caption(f"Khớp **{len(sub_rev)}** ảnh (hiển thị tối đa 12 ảnh đầu). Quy ước màu: **Xanh = TP · Vàng = FN · Đỏ = FP · Cam = Nhầm class**.")
        grid_items = sub_rev.head(12).to_dict("records")
        rev_dir = ROOT / "review"
        for i in range(0, len(grid_items), 3):
            cols = st.columns(3)
            for col, item in zip(cols, grid_items[i : i + 3]):
                img_f = rev_dir / f"{int(item['rank']):04d}_{item['name']}"
                if img_f.exists():
                    col.image(str(img_f), width="stretch")
                lbl_val = str(item.get("label_issue", "")).strip().lower()
                tag = "🔴 NHIỄU NHÃN (y)" if lbl_val == "y" else ("🟢 LỖI MODEL (n)" if lbl_val == "n" else "⚪ Chưa chấm")
                col.markdown(
                    f"**#{int(item['rank'])}** · `{item['name']}` · {tag}  \n"
                    f"Score: `{item['hard_score']:.2f}` · FN=`{item['n_fn']}` FP=`{item['n_fp']}` · *{item['timeofday']}*  \n"
                    f"📝 {item.get('note', '')}"
                )
        with st.expander("Xem bảng chi tiết toàn bộ ảnh đã lọc"):
            st.dataframe(sub_rev[["rank", "name", "hard_score", "n_fn", "n_fp", "n_clsconf", "timeofday", "label_issue", "note"]],
                         width="stretch", hide_index=True)

    st.divider()
    st.subheader("Bộ lọc ứng viên thiếu nhãn chi phí thấp (`fp_bg` conf cao) & Xuất CVAT 1.1 XML")
    noise_grid = _fig_dir / "12_suspected_noise_grid.jpg"
    if noise_grid.exists():
        st.image(str(noise_grid), caption="Lưới 6 ca nghi ngờ thiếu nhãn GT tự tin cao nhất (fp_bg conf ≥ 0.80, IoU < 0.10)", width="stretch")
    hc_df = load_diag_csv("highconf_fp_candidates.csv")
    if not hc_df.empty:
        c_sl, c_n, c_dl = st.columns([1.2, 1.0, 1.2])
        min_c = c_sl.slider("Ngưỡng tự tin `fp_bg`:", 0.55, 0.95, 0.70, 0.01)
        top_k_xml = c_n.slider("Số ảnh xuất sang CVAT XML:", 10, 100, 30, 10)
        hc_sub = hc_df[hc_df["conf"] >= min_c]
        top_imgs = hc_sub.groupby("name").size().sort_values(ascending=False).head(top_k_xml).index.tolist()
        st.caption(
            f"Tìm thấy **{len(hc_sub):,}** box `fp_bg` có `conf ≥ {min_c:.2f}` trên **{hc_sub['name'].nunique():,}** ảnh `D_pool` "
            "(ứng viên ưu tiên cho bước QA/Relabel nhãn thiếu)."
        )
        if c_dl.button("📦 Tạo file CVAT 1.1 XML cho Top ảnh nghi thiếu nhãn"):
            pool_boxes = pd.read_csv(DATA / "boxes_pool.csv")
            xml_str = export_cvat_xml(
                top_imgs,
                pool_boxes[pool_boxes["name"].isin(top_imgs)],
                hc_sub[hc_sub["name"].isin(top_imgs)],
                cfg,
                conf_thr=min_c,
                task_name=f"bdd100k_missing_gt_top{top_k_xml}",
            )
            st.download_button(
                "⬇️ Tải về cvat_missing_gt_candidates.xml",
                data=xml_str.encode("utf-8"),
                file_name=f"cvat_missing_gt_top{top_k_xml}.xml",
                mime="application/xml", on_click="ignore",
            )
        st.dataframe(hc_sub[["name", "class_name", "conf", "x1", "y1", "x2", "y2"]].head(30), width="stretch", hide_index=True)


# ============================================================================= TAB 3
def results():
    img_roadmap = ROOT / "assets" / "kich_ban_vong1_den_vong3.png"
    if img_roadmap.exists():
        st.subheader("Kịch bản chọn chiến lược & Lộ trình thực đo Vòng 0 → Vòng 3")
        st.image(
            str(img_roadmap),
            caption="Sơ đồ so sánh 3 chiến lược từ Top 1 Vòng 1 (E2_hard100) và lộ trình tích lũy chống quên Vòng 0 → Vòng 3 (số liệu thực đo trên D_test khóa cứng).",
            width="stretch",
        )
        st.divider()

    st.subheader(f"Release Gate 3 cửa & Tổng hợp kết quả {_round_chain} ({PRIMARY_LABEL})")
    if not ps_gate.empty:
        controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
        passed_rows = ps_gate[(ps_gate["release_gate"] == "PASS") & (~ps_gate["exp"].isin(controls))].sort_values(p_all_col, ascending=False)
        cand_rows = ps_gate[~ps_gate["exp"].isin(controls)].sort_values(p_all_col, ascending=False)
        champ_r = passed_rows.iloc[0] if len(passed_rows) else cand_rows.iloc[0]
        norm_msg = (
            f", `Test_normal = {champ_r[p_norm_col]:.2f}%` ({champ_r['delta_test_normal']:+.2f}%)"
            if (p_norm_col in champ_r and not pd.isna(champ_r.get(p_norm_col))) else ""
        )
        st.success(
            f"**Quyết định Release Gate (Chỉ số chính: `{PRIMARY_LABEL}`):** "
            f"Model có mAP cao nhất trong nhóm đạt cả 3 điều kiện là **`{champ_r['label']}`** — **`{PRIMARY_LABEL} = {champ_r[p_all_col]:.2f}%`** "
            f"(`{champ_r['delta_all']:+.2f}%` vs Baseline, `mAP@50:95 = {champ_r['mAP_all']:.2f}%`, "
            f"`Test_hard = {champ_r[p_hard_col]:.2f}%` [`{champ_r['delta_test_hard']:+.2f}%`]{norm_msg}) — Trạng thái: **`{champ_r['release_gate']}`**."
        )
        gate_cols = [
            "label", "gate_ref", p_all_col, "delta_all", "mAP_all", "delta_vs_champ",
            p_hard_col, "delta_test_hard", p_norm_col, "delta_test_normal",
            "AP_rare", "AP_VRU", "gate1_overall_ci", "gate2_test_hard", "gate3_regression_normal", "release_gate",
        ]
        gate_cols = list(dict.fromkeys(c for c in gate_cols if c in ps_gate.columns))
        disp = ps_gate[gate_cols].rename(columns={
            "label": "Thí nghiệm", "gate_ref": "Mốc Gate",
            p_all_col: f"{PRIMARY_LABEL} All (%)", "delta_all": "Δ vs M0", "mAP_all": "mAP50:95 (%)",
            "delta_vs_champ": "Δ vs Gate", p_hard_col: "Test_hard (%)", "delta_test_hard": "Δ Hard",
            p_norm_col: "Test_normal (%)", "delta_test_normal": "Δ Normal",
            "AP_rare": "Bus/Truck (%)", "AP_VRU": "VRU (%)",
            "gate1_overall_ci": "G1: CI>0", "gate2_test_hard": "G2: Hard↑",
            "gate3_regression_normal": "G3: Normal OK", "release_gate": "Release Gate",
        })
        st.dataframe(disp, width="stretch", hide_index=True)
        normal = load_diag_csv("ci_r3.csv")
        delta = normal[(normal["slice"] == "test_normal") & (normal["reference"] == "R2_R2_mix70_4k")].iloc[0]
        st.caption(
            f"R3 dẫn đầu về mAP@50 toàn tập nhưng ở trạng thái HOLD. So với R2, R3 giảm "
            f"{-100*delta['delta']:.5f} điểm phần trăm trên Test_normal, vượt mức giảm cho phép 0,05. "
            f"Khoảng tin cậy 95% [{100*delta['ci_low']:+.3f}, {100*delta['ci_high']:+.3f}] chứa 0."
        )

        rq_df = build_dynamic_rq_rows(ps_gate)
        if not rq_df.empty:
            with st.expander("📋 Tóm tắt trả lời 4 Câu hỏi Nghiên cứu (RQ1–RQ4)", expanded=True):
                st.dataframe(rq_df, width="stretch", hide_index=True)

        pcol1, pcol2 = st.columns(2)
        with pcol1:
            pts = ps_gate[ps_gate["round"] > 0].copy()
            if not pts.empty and not pts["delta_test_normal"].isna().all():
                fig_ps = px.scatter(
                    pts, x="delta_test_normal", y="delta_test_hard", text="label",
                    color="release_gate", symbol=pts["round"].astype(str),
                    color_discrete_map={"PASS": "#10b981", "HOLD": "#ef4444"},
                    labels={
                        "delta_test_normal": f"Stability: Δ {PRIMARY_LABEL} trên Test_normal (điểm % vs M0)",
                        "delta_test_hard": f"Plasticity: Δ {PRIMARY_LABEL} trên Test_hard (điểm % vs M0)",
                        "symbol": "Vòng",
                    },
                    title="Plasticity (Test_hard) vs. Stability (Test_normal)",
                )
                fig_ps.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
                fig_ps.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
                fig_ps.update_traces(textposition="top center", marker=dict(size=13))
                fig_ps.update_layout(height=420)
                st.plotly_chart(fig_ps, width="stretch")
            else:
                st.info("Chưa có lát cắt `test_normal` — chạy `python scripts/reeval_cached_slices.py` rồi chạy lại `python -m pipeline.diagnostics`.")

        with pcol2:
            vru_df = load_diag_csv("vru_metrics.csv")
            if not vru_df.empty:
                vru_df["label"] = np.where(vru_df["round"] == 0, "Baseline", "R" + vru_df["round"].astype(str) + " " + vru_df["exp"])
                ap_pref = "ap50_" if PRIMARY_METRIC == "mAP50" and any(c.startswith("ap50_") for c in vru_df.columns) else "ap_"
                target_cols = [f"{ap_pref}{c.replace(' ', '_')}" for c in names if f"{ap_pref}{c.replace(' ', '_')}" in vru_df.columns]
                if target_cols:
                    melted = vru_df.melt(id_vars=["label", "round"], value_vars=target_cols, var_name="Class", value_name="AP (%)")
                    melted["Class"] = melted["Class"].str.replace(ap_pref, "", regex=False).str.replace("_", " ", regex=False)
                    fig_vru = px.bar(melted, x="Class", y="AP (%)", color="label", barmode="group",
                                     title=f"So sánh AP từng class ADAS ({'AP@50' if ap_pref == 'ap50_' else 'AP@50:95'})")
                    fig_vru.update_layout(height=420)
                    st.plotly_chart(fig_vru, width="stretch")
    else:
        st.info("Chưa có `runs/diagnostics/plasticity_stability_gate.csv` — chạy `python -m pipeline.diagnostics` để tạo bảng Release Gate.")

    dev_gate = load_diag_csv("dev_validation_gate.csv")
    if not dev_gate.empty:
        st.subheader("Validation Gate kiểm tra chéo trên D_dev (chống rò rỉ D_test)")
        cols_keep = [c for c in ["rank_dev", "label", "dev_mAP50", "dev_mAP", "test_mAP50", "test_mAP", "rank_test", "top1_agree"] if c in dev_gate.columns]
        st.dataframe(
            dev_gate[cols_keep].rename(columns={
                "rank_dev": "Hạng D_dev", "label": "Model", "dev_mAP50": "D_dev mAP50 (%)",
                "dev_mAP": "D_dev mAP (%)", "test_mAP50": "D_test mAP50 (%)",
                "test_mAP": "D_test mAP (%)", "rank_test": "Hạng D_test", "top1_agree": "Khớp Top-1 ✔",
            }),
            width="stretch", hide_index=True,
        )

    st.subheader("Kiểm định thống kê Paired Bootstrap 95% CI")
    ci_r1 = DATA / "ci_r1.csv"
    ci_r2 = DATA / "ci_r2.csv"
    ci_r3 = DATA / "ci_r3.csv"
    bc1, bc2 = st.columns(2)
    for col_box, ci_path, title_r, key_s in [
        (bc1, ci_r1, "Vòng 1 (`round_1/significance/bootstrap_ci.csv`)", "ci_ref1"),
        (bc2, ci_r2, "Vòng 2 (`round_2/significance/bootstrap_ci.csv`)", "ci_ref2"),
    ]:
        if ci_path.exists():
            with col_box:
                st.markdown(f"**{title_r}**")
                d_ci = pd.read_csv(ci_path)
                m_col = str(d_ci["metric"].iloc[0]) if "metric" in d_ci.columns and len(d_ci) else PRIMARY_METRIC
                ref_pick = st.selectbox("Mốc so sánh:", sorted(d_ci["reference"].unique()), index=0, key=key_s)
                cols_ci = [c for c in ["slice", "exp", m_col, "delta", "ci_low", "ci_high", "p_le_0", "significant"] if c in d_ci.columns]
                show_ci = d_ci[d_ci["reference"] == ref_pick][cols_ci].copy()
                for c in [m_col, "delta", "ci_low", "ci_high"]:
                    if c in show_ci.columns:
                        show_ci[c] = (show_ci[c] * 100).round(2)
                st.dataframe(show_ci, width="stretch", hide_index=True)
    if ci_r3.exists():
        st.markdown("**Vòng 3 (`round_3/significance/bootstrap_ci.csv`)**")
        d3 = pd.read_csv(ci_r3)
        m3 = str(d3["metric"].iloc[0]) if "metric" in d3.columns and len(d3) else PRIMARY_METRIC
        ref3 = st.selectbox("Mốc so sánh R3:", sorted(d3["reference"].unique()), index=0, key="ci_ref3")
        cols3 = [c for c in ["slice", "exp", m3, "delta", "ci_low", "ci_high", "p_le_0", "significant"] if c in d3.columns]
        show3 = d3[d3["reference"] == ref3][cols3].copy()
        for c in [m3, "delta", "ci_low", "ci_high"]:
            if c in show3.columns:
                show3[c] = (show3[c] * 100).round(2)
        st.dataframe(show3, width="stretch", hide_index=True)

    st.subheader("Chi tiết kết quả theo lát cắt (`all`, `test_hard`, `test_normal`, ...)")
    if not res_df.empty:
        avail_sl = sorted(res_df["slice"].unique())
        sl_pick = st.selectbox("Chọn lát cắt đánh giá:", avail_sl, index=avail_sl.index("all") if "all" in avail_sl else 0)
        sub_r = res_df[res_df["slice"] == sl_pick].copy()
        ap_pref = "ap50_" if PRIMARY_METRIC == "mAP50" and any(c.startswith("ap50_") for c in sub_r.columns) else "ap_"
        num_cols = ["mAP50", "mAP", "mAP75", "APs", "APm", "APl", "AR"] + [c for c in sub_r.columns if c.startswith(ap_pref)]
        num_cols = [c for c in num_cols if c in sub_r.columns]
        for c in num_cols:
            sub_r[c] = (sub_r[c] * 100).round(2)
        st.dataframe(sub_r[["round", "exp", "n_images"] + num_cols], width="stretch", hide_index=True)

    eb_df = load_diag_csv("error_breakdown_comparison.csv")
    if not eb_df.empty:
        with st.expander("Bảng so sánh 5 loại lỗi & FP / ảnh"):
            st.dataframe(eb_df, width="stretch", hide_index=True)

    st.subheader("Bộ biểu đồ & ảnh ghép báo cáo chuẩn Slide (01–12)")
    figs = (
        sorted(p for p in (list(_fig_dir.glob("*.png")) + list(_fig_dir.glob("*.jpg"))) if p.name[:2].isdigit() and p.name[2] == "_")
        if _fig_dir.exists() else []
    )
    if figs:
        for i in range(0, len(figs), 2):
            fcols = st.columns(2)
            for fc, fp in zip(fcols, figs[i : i + 2]):
                fc.image(str(fp), caption=fp.name, width="stretch")
    else:
        st.info("Chưa có biểu đồ trong `reports/figures/`. Chạy `make_figures.py`, `make_extended_figures.py` và `make_static_qc_artifacts.py`.")


# ============================================================================= TAB 4
def lab():
    st.subheader("Phòng Lab So sánh trực quan & Kiểm thử Ngoài miền (Active Learning)")
    if len(weights_map) < 1:
        st.warning("Chưa có mô hình để so sánh.")
    else:
        w_keys = list(weights_map.keys())
        def_b_idx = w_keys.index(champ_reg_key) if champ_reg_key in w_keys else len(w_keys) - 1
        c_m1, c_m2, c_cf, c_gt = st.columns([1.3, 1.3, 1.0, 0.8])
        model_a_k = c_m1.selectbox("Model A (Trái):", w_keys, index=0)
        model_b_k = c_m2.selectbox("Model B (Phải):", w_keys, index=def_b_idx)
        conf_thr = c_cf.slider("Ngưỡng Confidence:", 0.10, 0.85, 0.30, 0.05)
        show_gt = c_gt.checkbox("Hiện Ground Truth", value=True)

        mode = st.radio(
            "Nguồn ảnh kiểm thử:",
            ["🏆 Top ca cứu lỗi thật (FN → TP trên D_test)", "🌙 Chọn theo lát cắt (D_test)", "📤 Tải ảnh ngoài đời thực (Domain Shift)"],
            horizontal=True,
        )

        selected_img_name = None
        gt_for_img = None
        source_id = None
        rgb_src = None
        if mode.startswith("🏆"):
            rc_df = load_diag_csv("rescued.csv")
            rc_f1, rc_f2 = st.columns([1.0, 2.2])
            only_ctx = rc_f1.selectbox("Lọc bối cảnh:", ["Tất cả ca cứu tốt nhất", "Ban đêm (night)", "Mưa / Tuyết", "Có cứu người đi bộ (VRU)"])
            if only_ctx == "Ban đêm (night)":
                rc_view = rc_df[rc_df["timeofday"] == "night"]
            elif only_ctx == "Mưa / Tuyết":
                rc_view = rc_df[rc_df["weather"].isin(["rainy", "snowy"])]
            elif only_ctx.startswith("Có cứu"):
                rc_view = rc_df[rc_df["net_rescued_vru"] > 0]
            else:
                rc_view = rc_df
            top_rc = rc_view.head(40)
            opts = {
                f"[{r.timeofday}/{r.weather}] {r.name} | Cứu +{int(r.rescued)} FN→TP (ròng {int(r.net_rescued):+d}, VRU {int(r.net_rescued_vru):+d})": r.name
                for r in top_rc.itertuples()
            }
            if opts:
                pick_lbl = rc_f2.selectbox("Chọn ca cứu lỗi từ D_test:", list(opts.keys()))
                selected_img_name = opts[pick_lbl]
            st.caption("Danh sách ca cứu lỗi được xác định từ R3 so với M0 trên D_test ở ngưỡng 0,30.")
        elif mode.startswith("🌙"):
            slices = load_diag_json("slices.json")
            s1, s2 = st.columns([1.0, 2.2])
            sl_pick = s1.selectbox("Lát cắt D_test:", [*slices, "Ảnh minh họa"])
            if sl_pick == "Ảnh minh họa":
                curated = load_diag_json("curated.json")
                selected_img_name = s2.selectbox("Chọn ảnh trong lát cắt:", list(curated), format_func=curated.get)
            else:
                selected_img_name = s2.selectbox("Chọn ảnh trong lát cắt:", slices[sl_pick])
        else:
            up = st.file_uploader("Tải ảnh đường phố / dashcam thực tế (.jpg, .png, .webp):",
                                  type=["jpg", "jpeg", "png", "webp"], max_upload_size=10)
            if up is not None:
                try:
                    up.seek(0)
                    rgb_src = image_rgb(up)
                except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
                    st.warning("Không đọc được ảnh. Hãy chọn JPG, PNG hoặc WebP hợp lệ, tối đa 10 MB và 16 megapixel.")
                    return
                selected_img_name = Path(up.name).name
                source_id = ("upload", up.file_id)

        if selected_img_name is not None and rgb_src is None:
            source_id = ("test", selected_img_name)
            rgb_src = image_rgb(EXAMPLES / selected_img_name)
            test_boxes = load_diag_csv("boxes_test.csv")
            gt_for_img = test_boxes[test_boxes["name"] == selected_img_name]

        if rgb_src is not None:
            a, b = weights_map[model_a_k], weights_map[model_b_k]
            img_key = (a, b, source_id)
            if st.session_state.get("last_image_key") != img_key:
                with st.spinner("Đang chạy YOLO26m trên CPU…"):
                    st.session_state.image_result = predict(rgb_src, a, b)
                    st.session_state.last_image_key = img_key
            (ra_low,ta), (rb_low,tb) = st.session_state.image_result
            ra, rb = filtered(ra_low,conf_thr), filtered(rb_low,conf_thr)

            vis_a = draw_detections_with_gt(rgb_src, ra, gt_for_img, names, show_gt=show_gt)
            vis_b = draw_detections_with_gt(rgb_src, rb, gt_for_img, names, show_gt=show_gt)

            vc1, vc2 = st.columns(2)
            vc1.image(vis_a, caption=f"{model_a_k} · {len(ra)} vật · {ta:.1f} ms", width="stretch")
            vc2.image(vis_b, caption=f"{model_b_k} · {len(rb)} vật · {tb:.1f} ms", width="stretch")

            ca_s = pd.Series([names[int(c)] for c in ra[:, 5]]).value_counts() if len(ra) else pd.Series(dtype=int)
            cb_s = pd.Series([names[int(c)] for c in rb[:, 5]]).value_counts() if len(rb) else pd.Series(dtype=int)
            present_cls = sorted(set(ca_s.index) | set(cb_s.index) | (set(gt_for_img["cls"].map(dict(enumerate(names)))) if gt_for_img is not None and len(gt_for_img) else set()))
            rows_cmp = []
            gt_s = gt_for_img["cls"].map(dict(enumerate(names))).value_counts() if gt_for_img is not None and len(gt_for_img) else pd.Series(dtype=int)
            for cname in present_cls:
                va = int(ca_s.get(cname, 0))
                vb = int(cb_s.get(cname, 0))
                row = {"Class": cname}
                if gt_for_img is not None:
                    row["Ground Truth"] = int(gt_s.get(cname, 0))
                row[model_a_k] = va
                row[model_b_k if model_b_k != model_a_k else f"{model_b_k} (B)"] = vb
                row["Δ (B − A)"] = vb - va
                rows_cmp.append(row)
            st.markdown("#### Bảng đối chiếu số vật thể phát hiện theo Class")
            if rows_cmp:
                st.dataframe(pd.DataFrame(rows_cmp), width="stretch", hide_index=True)

            if not rows_cmp:
                st.info("Chưa phát hiện vật thể tại ngưỡng này. Bạn có thể giảm ngưỡng Confidence.")
            ref = load_diag_json("reference.json")
            gray_mean = float(cv2.cvtColor(rgb_src, cv2.COLOR_RGB2GRAY).mean())
            ref_mean, ref_std = ref["br_mean"], ref["br_std"]
            z_drift = (gray_mean - ref_mean) / max(ref_std, 1e-6)
            w_c = np.asarray(ref["weights"])
            unc_val = compute_single_image_unc_score(rb_low, w_c)

            d1, d2, d3 = st.columns(3)
            d1.metric("Độ sáng ảnh (Brightness)", f"{gray_mean:.1f} / 255", f"z = {z_drift:+.2f} vs D_base ({ref_mean:.0f})")
            drift_lbl = "⚠️ Cảnh báo Drift (Rất tối / Chói)" if abs(z_drift) > 1.5 else "✅ Trong miền phân phối D_base"
            d2.metric("Trạng thái Data Drift", drift_lbl)
            d3.metric("Điểm bất định E5 (`unc_score`)", f"{unc_val:.2f}", "Càng cao → càng ưu tiên gán nhãn")

            if len(rb):
                xy = rb[:, :4]
                pred_df_one = pd.DataFrame({
                    "name": selected_img_name,
                    "cls": rb[:, 5].astype(int),
                    "conf": rb[:, 4],
                    "x1": xy[:, 0], "y1": xy[:, 1], "x2": xy[:, 2], "y2": xy[:, 3],
                })
                xml_one = export_cvat_xml([selected_img_name], gt_for_img, pred_df_one, dict(cfg, image_size=rgb_src.shape[1::-1]), conf_thr=conf_thr, task_name="live_demo_export")
                st.download_button(
                    "⬇️ Xuất nhãn dự đoán ảnh này sang CVAT 1.1 XML",
                    data=xml_one.encode("utf-8"),
                    file_name=f"{Path(selected_img_name).stem}_cvat.xml",
                    mime="application/xml", on_click="ignore",
                )


# ============================================================================= TAB 5
def video():
    st.subheader("Benchmark Triển khai Thực tế · YOLO26m và ONNX")
    st.caption("Kết quả bên dưới do nhóm đo trong môi trường nghiên cứu. Phiên demo trên Streamlit chạy ONNX Runtime bằng CPU.")
    if onnx_bench and onnx_bench.get("benchmarks"):
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Model đóng gói ONNX", str(onnx_bench.get("model_label")))
        b2.metric("Kích thước (.pt → .onnx)", f"{onnx_bench.get('onnx_size_mb')} MB", f"PyTorch: {onnx_bench.get('pt_size_mb')} MB")
        b3.metric("Output Tensor", str(onnx_bench.get("output_shape")), "NMS-Free ✔" if onnx_bench.get("nms_free_end2end") else "Standard")
        b4.metric("GPU đo thực tế", str(onnx_bench.get("gpu_name")).replace("NVIDIA GeForce ", ""))

        bdf = pd.DataFrame(onnx_bench["benchmarks"])
        fig_fps = px.bar(
            bdf, x="backend", y="fps", text=bdf.apply(lambda r: f"{r['fps']:.1f} FPS ({r['mean_ms']:.1f} ms)", axis=1),
            color="fps", color_continuous_scale="Tealgrn",
            title=f"Tốc độ suy luận (FPS, batch=1, imgsz={onnx_bench.get('imgsz', _imgsz)}) — Ngưỡng Real-time ADAS = 30 FPS",
        )
        fig_fps.add_hline(y=30.0, line_dash="dash", line_color="#f97316", annotation_text="Real-time ADAS (30 FPS)")
        fig_fps.update_traces(textposition="outside")
        fig_fps.update_layout(height=380, coloraxis_showscale=False, xaxis_title="", yaxis_title="FPS")
        st.plotly_chart(fig_fps, width="stretch")
        st.dataframe(bdf, width="stretch", hide_index=True)
    else:
        st.info("Chưa có `runs/onnx_benchmark.json` — chạy `python scripts/export_onnx_benchmark.py` để tạo benchmark thực tế.")

    st.divider()
    st.subheader("Phòng Lab So sánh Video Lái xe (`.mp4`) Side-by-Side")
    if len(weights_map) >= 1:
        w_keys = list(weights_map.keys())
        def_vb_idx = w_keys.index(champ_reg_key) if champ_reg_key in w_keys else len(w_keys) - 1
        vc_a, vc_b, vc_c, vc_f = st.columns([1.2, 1.2, 0.9, 0.9])
        va_k = vc_a.selectbox("Model Trái (Video):", w_keys, index=0, key="vid_ma")
        vb_k = vc_b.selectbox("Model Phải (Video):", w_keys, index=def_vb_idx, key="vid_mb")
        v_conf = vc_c.slider("Confidence:", 0.10, 0.80, 0.30, 0.05, key="vid_conf")
        max_frames = vc_f.slider("Số frame xử lý:", 15, 180, 45, 15)

        vid_mode = st.radio(
            "Chọn nguồn video:",
            ["🎬 Clip tổng hợp từ các ca cứu lỗi D_test (không cần chuẩn bị file)", "📤 Tải video lái xe .mp4 từ máy"],
            horizontal=True,
        )
        up_vid = st.file_uploader("Tải file `.mp4`:", type=["mp4", "mov", "avi"]) if vid_mode.startswith("📤") else None
        sample = vid_mode.startswith("🎬")
        fast = False
        if sample:
            fast = st.checkbox("Dùng dự đoán ONNX đã tính sẵn cho clip mẫu", value=True)
            st.caption("Clip mẫu ghép tối đa 30 ảnh D_test, 2 khung hình/giây. Bỏ chọn để chạy lại trực tiếp trên CPU.")
        else:
            st.caption("Video tải lên được xử lý trực tiếp, tối đa 20 MB và 180 khung hình đầu. Nên thử 15 khung hình trước trên máy chủ miễn phí.")
        settings = (va_k, vb_k, v_conf, max_frames, sample, fast, up_vid.file_id if up_vid else None)
        if st.session_state.get("last_video_key") != settings:
            st.session_state.pop("comparison", None)
        if st.button("▶️ Chạy so sánh Video Side-by-Side", type="primary"):
            if not sample and up_vid is None:
                st.warning("Vui lòng tải lên một video trước khi chạy.")
                return
            progress = st.progress(0., text="Đang chuẩn bị video…")
            try:
                def draw(rgb, boxes):
                    return draw_detections_with_gt(rgb, boxes, None, names)

                output = render_video(up_vid, max_frames, va_k, vb_k, weights_map, v_conf, draw, progress, fast)
                st.session_state.comparison = output
                st.session_state.last_video_key = settings
                st.session_state["vid_preview"] = 1
            except ValueError as exc:
                st.warning(str(exc))
                return
            except (cv2.error, OSError, RuntimeError, OverflowError):
                st.warning("Không xử lý được clip. Hãy thử video MP4 H.264 ngắn hơn.")
                return
            finally:
                progress.empty()

        if "comparison" in st.session_state:
            video_bytes, rows = st.session_state.comparison
            vstats = pd.DataFrame(rows)
            st.video(video_bytes, format="video/mp4")
            f_idx = st.slider("Kéo xem từng khung hình so sánh:", 1, len(rows), key="vid_preview") if len(rows)>1 else 1
            try:
                frame = preview_frame(video_bytes, f_idx - 1)
                st.image(frame, caption=f"Frame {f_idx}/{len(rows)}", width="stretch")
            except (ValueError, cv2.error):
                st.caption("Bạn có thể xem trực tiếp trong trình phát MP4 phía trên.")
            dl_a, dl_b = st.columns(2)
            dl_a.download_button("⬇️ Tải video so sánh Side-by-Side (.mp4)", data=video_bytes,
                                 file_name="bdd100k_side_by_side_compare.mp4", mime="video/mp4", on_click="ignore")
            dl_b.download_button("⬇️ Tải kết quả từng khung hình (.csv)", data=vstats.to_csv(index=False).encode("utf-8-sig"),
                                 file_name="g053_video.csv", mime="text/csv", on_click="ignore")
            fig_vs = px.line(vstats, x="frame", y=[c for c in vstats.columns if c != "frame"],
                             title="Số đối tượng phát hiện qua từng khung hình", markers=True)
            fig_vs.update_layout(height=300, xaxis_title="Frame", yaxis_title="Số object")
            st.plotly_chart(fig_vs, width="stretch")


# Render just the visible section so research views never initialize a neural network.
for tab, render in zip((tab1, tab2, tab3, tab4, tab5), (overview, audit, results, lab, video)):
    if tab.open:
        with tab:
            render()
