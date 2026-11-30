import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import cv2
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from datetime import datetime
import glob
import os

# ==============================================================================
# 1. 페이지 설정 및 엔터프라이즈 다크 테마 CSS
# ==============================================================================
st.set_page_config(
    page_title="W.A.V.E. Enterprise YMS/ADC",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #0b111e;
        color: #e2e8f0;
        font-family: 'Pretendard', sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #070b14;
        border-right: 1px solid #1e293b;
    }
    /* 사이드바 기본 라벨 및 캡션 색상 */
    section[data-testid="stSidebar"] label, 
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {
        color: #f1f5f9 !important;
        font-weight: 500;
    }
    /* 사이드바 알림 박스(st.success / st.error / st.warning) 내부 글씨 진하게 고정 */
    section[data-testid="stSidebar"] div[data-testid="stAlert"] p,
    section[data-testid="stSidebar"] div[data-testid="stAlert"] span,
    section[data-testid="stSidebar"] div[data-testid="stAlert"] div {
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    /* 사이드바 일반 버튼(누적 통계 초기화 등) 글씨 진하게 고정 */
    section[data-testid="stSidebar"] button {
        color: #0f172a !important;
        background-color: #e2e8f0 !important;
        border: 1px solid #94a3b8 !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] button:hover {
        background-color: #ffffff !important;
        color: #0f172a !important;
    }
    /* 셀렉트박스 선택값 글씨 고정 */
    section[data-testid="stSidebar"] div[data-baseweb="select"] span {
        color: #0f172a !important;
        font-weight: 600 !important;
    }
    .card-box {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 18px;
        margin-bottom: 18px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
    }
    .card-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 12px;
        border-bottom: 1px solid #1f2937;
        padding-bottom: 8px;
    }
    .metric-card {
        background: #172033;
        border: 1px solid #2a3852;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.45rem;
        font-weight: 800;
        color: #ffffff;
    }
    .metric-lbl {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-bottom: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. 상태(Session State) 초기화 - 실시간 통계 & 차트 데이터 누적
# ==============================================================================
CLASSES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Near-full', 'Random', 'Scratch', 'none']

INITIAL_COUNTS = {
    'none': 852,
    'Scratch': 43,
    'Random': 26,
    'Loc': 21,
    'Edge-Ring': 19,
    'Edge-Loc': 16,
    'Donut': 12,
    'Near-full': 8,
    'Center': 3
}

if "class_counts" not in st.session_state:
    st.session_state.class_counts = INITIAL_COUNTS.copy()

if "history" not in st.session_state:
    st.session_state.history = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = []

if "trend_log" not in st.session_state:
    st.session_state.trend_log = [
        {"Date": "D-6", "Scratch": 3.1, "Edge-Ring": 2.0, "Random": 1.8},
        {"Date": "D-5", "Scratch": 3.4, "Edge-Ring": 1.9, "Random": 2.1},
        {"Date": "D-4", "Scratch": 3.8, "Edge-Ring": 2.2, "Random": 1.9},
        {"Date": "D-3", "Scratch": 4.0, "Edge-Ring": 1.8, "Random": 2.3},
        {"Date": "D-2", "Scratch": 4.1, "Edge-Ring": 2.0, "Random": 2.4},
        {"Date": "D-1", "Scratch": 4.2, "Edge-Ring": 1.9, "Random": 2.5},
    ]

# ==============================================================================
# 3. 모델 정의 및 다중 체크포인트(.pth) 자동 로드
# ==============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class WaferViT(nn.Module):
    def __init__(self, img_size=64, patch_size=8, in_channels=1, num_classes=9, embed_dim=128, depth=4, num_heads=4, mlp_ratio=2.0, dropout=0.1):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.transformer_encoder(x)
        cls_out = self.norm(x[:, 0])
        return self.head(cls_out)

def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ["model_state_dict", "state_dict", "model", "net", "weights"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt

def _clean_key(k):
    for prefix in ["module.", "model.", "net.", "vit."]:
        if k.startswith(prefix):
            k = k[len(prefix):]
    return k

@st.cache_resource
def load_all_models():
    pth_files = sorted(glob.glob("*.pth"))
    loaded_models = {}
    for path in pth_files:
        try:
            ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
            raw_sd = _extract_state_dict(ckpt)
            cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}

            model = WaferViT(
                img_size=cfg.get("img_size", 64),
                patch_size=cfg.get("patch_size", 8),
                in_channels=cfg.get("in_channels", 1),
                num_classes=cfg.get("num_classes", 9),
                embed_dim=cfg.get("embed_dim", 128),
                depth=cfg.get("depth", 4),
                num_heads=cfg.get("num_heads", 4),
                mlp_ratio=cfg.get("mlp_ratio", 2.0),
                dropout=cfg.get("dropout", 0.1)
            ).to(DEVICE)

            target_sd = model.state_dict()
            mapped_sd = {}

            for k, v in raw_sd.items():
                ck = _clean_key(k)
                if ck in target_sd and target_sd[ck].shape == v.shape:
                    mapped_sd[ck] = v
                elif k in target_sd and target_sd[k].shape == v.shape:
                    mapped_sd[k] = v

            for k, v in raw_sd.items():
                ck = _clean_key(k)
                if ck.endswith(".self_attn.in_proj_weight"):
                    base = ck[:-len(".in_proj_weight")]
                    d = v.shape[1]
                    q_w, k_w, v_w = v[0:d], v[d:2*d], v[2*d:3*d]
                    for part, w_part in [("q_proj_weight", q_w), ("k_proj_weight", k_w), ("v_proj_weight", v_w)]:
                        tk = f"{base}.{part}"
                        if tk in target_sd and target_sd[tk].shape == w_part.shape:
                            mapped_sd[tk] = w_part
                elif ck.endswith(".self_attn.in_proj_bias"):
                    base = ck[:-len(".in_proj_bias")]
                    d = v.shape[0] // 3
                    q_b, k_b, v_b = v[0:d], v[d:2*d], v[2*d:3*d]
                    for part, b_part in [("q_proj_bias", q_b), ("k_proj_bias", k_b), ("v_proj_bias", v_b)]:
                        tk = f"{base}.{part}"
                        if tk in target_sd and target_sd[tk].shape == b_part.shape:
                            mapped_sd[tk] = b_part

            model.load_state_dict(mapped_sd, strict=False)
            model.eval()
            loaded_models[os.path.basename(path)] = model

            if len(mapped_sd) == 0:
                st.sidebar.warning(f"{os.path.basename(path)}: 일치하는 가중치가 없어 기본 초기화 상태로 로드됨")
        except Exception as e:
            st.sidebar.warning(f"{path} 로드 실패: {e}")
    return loaded_models

models_dict = load_all_models()

# ==============================================================================
# 4. 사이드바 (라인/설비 설정, 알람 임계치, 메뉴, 데이터 초기화)
# ==============================================================================
with st.sidebar:
    st.markdown("### 🌐 **W.A.V.E.** `Enterprise`")
    st.caption("Wafer Anomaly & Vision-based Evaluation")
    st.write("---")
    
    menu = st.radio(
        "메뉴 선택",
        ["대시보드", "웨이퍼맵 상세 분석", "라인 모니터링", "판정 이력 및 리포트", "공정 점검 매뉴얼", "시스템 아키텍처"],
        label_visibility="collapsed"
    )
    
    st.write("---")
    st.markdown("#### 🏭 공정 라인 및 알람 설정")
    fab_line = st.selectbox("대상 FAB / 공정 라인", ["M14-ETCH-03 (식각)", "M14-CMP-01 (평탄화)", "M16-CVD-02 (증착)", "M16-CLEAN-04 (세정)"])
    lot_id = st.text_input("현재 검사 Lot ID", value="LOT-2026-W48A")
    alarm_threshold = st.slider("불량률 경보 임계치 (%)", min_value=5.0, max_value=30.0, value=15.0, step=0.5)

    st.write("---")
    if len(models_dict) > 0:
        st.success(f"✅ ViT 모델 {len(models_dict)}개 로드됨")
        infer_options = [f"🔥 Multi-Fold 앙상블 ({len(models_dict)}개)"] + list(models_dict.keys())
        selected_infer_mode = st.selectbox("추론 엔진 모드:", infer_options)
    else:
        st.error("⚠️ .pth 모델 파일 없음")
        selected_infer_mode = None

    if st.button("🔄 누적 통계 초기화", use_container_width=True):
        st.session_state.class_counts = INITIAL_COUNTS.copy()
        st.session_state.history = []
        st.session_state.batch_results = []
        st.rerun()

# ==============================================================================
# 5. 실시간 통계 계산 및 상단 헤더 / 인터록 경보 배너
# ==============================================================================
total_wafers = sum(st.session_state.class_counts.values())
normal_wafers = st.session_state.class_counts['none']
defect_wafers = total_wafers - normal_wafers
defect_rate = (defect_wafers / total_wafers * 100) if total_wafers > 0 else 0.0
is_alarm = defect_rate > alarm_threshold

header_col1, header_col2 = st.columns([2.6, 1.4])
with header_col1:
    st.title("웨이퍼맵 불량 분류 및 공정 이상 모니터링 시스템")
    st.caption(f"활성 라인: **{fab_line}** | 활성 Lot: **{lot_id}** | 엔진: **{selected_infer_mode}**")

with header_col2:
    current_time = datetime.now().strftime("%Y. %m. %d (%a) %H:%M")
    if is_alarm:
        status_badge = f'<span style="background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; padding: 6px 12px; border-radius: 6px; font-size: 0.85rem; margin-left: 8px; font-weight:700;">🚨 임계치 초과 ({defect_rate:.1f}% > {alarm_threshold}%)</span>'
    else:
        status_badge = '<span style="background: #064e3b; color: #34d399; border: 1px solid #10b981; padding: 6px 12px; border-radius: 6px; font-size: 0.85rem; margin-left: 8px; font-weight:700;">● 설비 정상 가동 중</span>'
    
    st.markdown(f"""
        <div style="text-align: right; padding-top: 12px;">
            <span style="background: #1e293b; color: #e2e8f0; padding: 6px 12px; border-radius: 6px; font-size: 0.85rem;">🗓️ {current_time}</span>
            {status_badge}
        </div>
    """, unsafe_allow_html=True)

if is_alarm:
    st.error(f"🚨 **[FDC 인터록 경보]** 현재 **{fab_line}** 라인의 누적 불량률이 **{defect_rate:.2f}%**로 설정된 임계치(**{alarm_threshold}%**)를 초과했습니다. 즉시 공정 파라미터 및 챔버 상태를 점검하십시오.")

st.write("")

# ==============================================================================
# 6. 공정 점검 가이드 데이터
# ==============================================================================
GUIDE_DATA = {
    "Scratch": [
        ("설비 접촉 / 이송 손상 (Robot/Handler)", ["웨이퍼 이송 로봇 암(Arm) 티칭 좌표 및 수평도 점검", "로드락(Load-Lock) 및 챔버 내 파티클/파편 잔존 확인"]),
        ("공정 간 기계적 마찰 (CMP)", ["CMP 연마 패드 컨디셔닝 상태 및 슬러리 공급 유량 점검", "리테이닝 링(Retaining Ring) 마모도 측정"]),
        ("세정 및 건조 공정 이상", ["세정 브러시 압력 및 세정액 필터 차압 확인"])
    ],
    "Edge-Ring": [
        ("식각(Etch) 챔버 엣지 불균일", ["포커스 링(Focus Ring) 침식/마모 상태 점검 및 교체 주기 확인", "챔버 외곽부 RF 플라즈마 밀도 및 배기(Exhaust) 균일도 점검"]),
        ("증착(CVD/ALD) 온도 편차", ["히터 척(Heater Chuck) 엣지 존 열전대(TC) 센서 교정"])
    ],
    "Edge-Loc": [
        ("웨이퍼 클램프/척 국부 간섭", ["정전척(ESC) 엣지 클램프 압력 및 정렬 상태 점검", "웨이퍼 카세트/보트 슬롯 마찰 흔적 확인"])
    ],
    "Center": [
        ("열처리(Furnace/RTP) 중앙부 편차", ["중앙부 히터 존 파워 출력 및 온도 프로파일 교정"]),
        ("스핀 코팅(PR Coating) 분사 이상", ["감광액(PR) 디스펜스 노즐 정중앙 얼라인 및 토출 압력 점검"])
    ],
    "Donut": [
        ("플라즈마/가스 분사 분포 불균일", ["샤워헤드(Showerhead) 중간 반경 가스 분사 홀 막힘 점검", "중간 영역 냉각수(Chiller) 유로 흐름 확인"])
    ],
    "Loc": [
        ("국부 파티클 낙하 및 오염", ["챔버 상부 밸브/O-ring 기밀 상태 및 진공 누설(Leak) 점검", "케미컬 라인 기포 발생 여부 확인"])
    ],
    "Random": [
        ("클린룸 및 챔버 전반 오염", ["진공 펌프 역류 및 배기 라인 압력 헌팅 점검", "습식 세정조(Wet Bath) 케미컬 순도 및 교체 주기 확인"])
    ],
    "Near-full": [
        ("치명적 전면적 공정 불량 (Critical)", ["즉시 설비 인터록(Interlock) 가동 및 후속 Lot 투입 중지", "전 공정 레시피 인터록, 가스 유량계(MFC), RF 제너레이터 긴급 점검"])
    ],
    "none": [
        ("정상 양품 판정 (Pass)", ["특이 결함 패턴이 검출되지 않았습니다.", "현재 공정 레시피 및 설비 조건을 유지하십시오."])
    ]
}

# ==============================================================================
# 7. 메뉴별 화면 렌더링
# ==============================================================================
if menu in ["대시보드", "웨이퍼맵 상세 분석"]:
    top_col1, top_col2 = st.columns([1.2, 1])

    with top_col1:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">⊕ 다중 웨이퍼맵 입고 및 자동 전처리 (64×64 Zero-Padding)</div>', unsafe_allow_html=True)
        
        up_col1, up_col2 = st.columns([1, 1.5])
        with up_col1:
            uploaded_files = st.file_uploader(
                "웨이퍼맵 파일 다중 선택 (.npy / .csv)", 
                type=["npy", "csv"], 
                accept_multiple_files=True
            )
            analyze_btn = st.button("▶ 일괄 결함 분석 실행", use_container_width=True, type="primary")

        if analyze_btn:
            if not uploaded_files:
                st.warning("먼저 왼쪽에서 1개 이상의 .npy 또는 .csv 파일을 선택해주세요.")
            elif len(models_dict) == 0:
                st.error("로드된 모델(.pth)이 없습니다.")
            else:
                new_results = []
                for f in uploaded_files:
                    f.seek(0)
                    raw_map = np.load(f) if f.name.endswith(".npy") else pd.read_csv(f, header=None).values

                    valid_dies = np.sum((raw_map == 1) | (raw_map == 2))
                    defect_dies = np.sum(raw_map == 2)
                    die_defect_pct = (defect_dies / valid_dies * 100) if valid_dies > 0 else 0.0

                    h, w = raw_map.shape
                    sq_size = max(h, w)
                    padded = np.zeros((sq_size, sq_size), dtype=np.uint8)
                    top, left = (sq_size - h) // 2, (sq_size - w) // 2
                    padded[top:top+h, left:left+w] = raw_map.astype(np.uint8)
                    resized_map = cv2.resize(padded, (64, 64), interpolation=cv2.INTER_NEAREST)

                    input_tensor = torch.from_numpy(resized_map).float().unsqueeze(0).unsqueeze(0) / 2.0
                    input_tensor = input_tensor.to(DEVICE)

                    with torch.no_grad():
                        if selected_infer_mode.startswith("🔥"):
                            prob_list = [torch.softmax(m(input_tensor), dim=1).cpu().numpy()[0] for m in models_dict.values()]
                            probs = np.mean(prob_list, axis=0)
                        else:
                            probs = torch.softmax(models_dict[selected_infer_mode](input_tensor), dim=1).cpu().numpy()[0]

                        pred_idx = np.argmax(probs)
                        pred_class = CLASSES[pred_idx]
                        pred_prob = float(probs[pred_idx])
                        
                        top3_indices = np.argsort(probs)[-3:][::-1]
                        top3_df = pd.DataFrame({
                            'Class': [CLASSES[i] for i in top3_indices],
                            'Prob': [float(probs[i]) for i in top3_indices]
                        })

                    st.session_state.class_counts[pred_class] += 1

                    res_item = {
                        "file_name": f.name,
                        "original_map": raw_map,
                        "resized_map": resized_map,
                        "pred_class": pred_class,
                        "pred_prob": pred_prob,
                        "die_defect_pct": die_defect_pct,
                        "top3": top3_df
                    }
                    new_results.append(res_item)
                    
                    st.session_state.history.insert(0, {
                        "검사 시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Lot ID": lot_id,
                        "공정 라인": fab_line,
                        "파일명": f.name,
                        "해상도": f"{h}×{w}",
                        "불량 다이율(%)": f"{die_defect_pct:.1f}%",
                        "AI 판정": pred_class,
                        "확신도(%)": f"{pred_prob*100:.2f}%"
                    })

                st.session_state.batch_results = new_results
                st.rerun()

        with up_col2:
            if len(st.session_state.batch_results) > 0:
                file_names = [item["file_name"] for item in st.session_state.batch_results]
                selected_name = st.selectbox("상세 검사할 웨이퍼 선택:", file_names)
                selected_res = next(item for item in st.session_state.batch_results if item["file_name"] == selected_name)

                fig, ax = plt.subplots(1, 2, figsize=(6, 3), facecolor='#111827')
                ax[0].imshow(selected_res["original_map"], cmap="viridis", vmin=0, vmax=2)
                ax[0].set_title(f"Raw Wafer Map\n({selected_res['original_map'].shape[0]} x {selected_res['original_map'].shape[1]})", color="white", fontsize=9)
                ax[0].axis('off')
                
                ax[1].imshow(selected_res["resized_map"], cmap="viridis", vmin=0, vmax=2)
                ax[1].set_title("Normalized Input\n(64 x 64 Padded)", color="white", fontsize=9)
                ax[1].axis('off')
                st.pyplot(fig)
            else:
                selected_res = {
                    "file_name": "대기 중",
                    "pred_class": "none",
                    "pred_prob": 0.0,
                    "die_defect_pct": 0.0,
                    "top3": pd.DataFrame({'Class': ['-', '-', '-'], 'Prob': [0.0, 0.0, 0.0]})
                }
                st.info("좌측에서 웨이퍼맵 파일을 업로드한 뒤 [▶ 일괄 결함 분석 실행] 버튼을 누르십시오.")
                
        st.markdown('</div>', unsafe_allow_html=True)

    with top_col2:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.markdown(f'<div class="card-title">🔍 ADC 결함 패턴 분류 결과 ({selected_res["file_name"]})</div>', unsafe_allow_html=True)
        
        res_c1, res_c2, res_c3 = st.columns(3)
        with res_c1:
            color = "#34d399" if selected_res["pred_class"] == "none" else "#818cf8"
            st.markdown(f"""
                <div style="background:#172033; border:1px solid #2a3852; border-radius:8px; padding:12px; text-align:center;">
                    <div style="color:#94a3b8; font-size:0.75rem;">판정 패턴</div>
                    <div style="color:{color}; font-size:1.4rem; font-weight:800; margin-top:4px;">{selected_res['pred_class']}</div>
                </div>
            """, unsafe_allow_html=True)
        with res_c2:
            st.markdown(f"""
                <div style="background:#172033; border:1px solid #2a3852; border-radius:8px; padding:12px; text-align:center;">
                    <div style="color:#94a3b8; font-size:0.75rem;">AI 확신도</div>
                    <div style="color:#ffffff; font-size:1.4rem; font-weight:800; margin-top:4px;">{selected_res['pred_prob']*100:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)
        with res_c3:
            st.markdown(f"""
                <div style="background:#172033; border:1px solid #2a3852; border-radius:8px; padding:12px; text-align:center;">
                    <div style="color:#94a3b8; font-size:0.75rem;">불량 다이 면적비</div>
                    <div style="color:#fbbf24; font-size:1.4rem; font-weight:800; margin-top:4px;">{selected_res['die_defect_pct']:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)

        st.write("")
        st.caption("클래스별 예측 확률 분포 (Top 3)")
        for _, row in selected_res["top3"].iterrows():
            st.write(f"**{row['Class']}**")
            st.progress(float(row['Prob']))
            st.markdown(f"<div style='text-align:right; font-size:0.78rem; color:#94a3b8;'>{row['Prob']:.4f}</div>", unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    if len(st.session_state.batch_results) > 1:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.markdown(f'<div class="card-title">📑 현재 Lot ({lot_id}) 일괄 판정 요약 리포트</div>', unsafe_allow_html=True)
        summary_df = pd.DataFrame([
            {
                "파일명": r["file_name"],
                "원본 해상도": f"{r['original_map'].shape[0]}×{r['original_map'].shape[1]}",
                "불량 다이 비율(%)": round(r["die_defect_pct"], 2),
                "AI 판정 결과": r["pred_class"],
                "확신도(%)": round(r["pred_prob"] * 100, 2),
                "상태": "정상(Pass)" if r["pred_class"] == "none" else "불량(Fail)"
            }
            for r in st.session_state.batch_results
        ])
        st.dataframe(summary_df, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if menu == "대시보드":
        btm_col1, btm_col2 = st.columns([1.2, 1])

        with btm_col1:
            st.markdown('<div class="card-box">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">📊 실시간 수율 및 불량 발생 모니터링 (Live Sync)</div>', unsafe_allow_html=True)
            
            yield_rate = 100.0 - defect_rate
            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(f'<div class="metric-card"><div class="metric-lbl">누적 검사 수</div><div class="metric-val">{total_wafers:,}</div></div>', unsafe_allow_html=True)
            m2.markdown(f'<div class="metric-card"><div class="metric-lbl">누적 불량 수</div><div class="metric-val" style="color:#f87171;">{defect_wafers:,}</div></div>', unsafe_allow_html=True)
            m3.markdown(f'<div class="metric-card"><div class="metric-lbl">누적 불량률</div><div class="metric-val" style="color:#a78bfa;">{defect_rate:.1f}%</div></div>', unsafe_allow_html=True)
            m4.markdown(f'<div class="metric-card"><div class="metric-lbl">라인 추정 수율</div><div class="metric-val" style="color:#34d399;">{yield_rate:.1f}%</div></div>', unsafe_allow_html=True)
            
            st.write("")
            c1, c2 = st.columns(2)
            with c1:
                st.caption("클래스별 실시간 점유율 (%)")
                pie_labels = list(st.session_state.class_counts.keys())
                pie_values = list(st.session_state.class_counts.values())
                fig_pie = go.Figure(data=[go.Pie(labels=pie_labels, values=pie_values, hole=.55, textinfo='percent')])
                fig_pie.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=220, paper_bgcolor='rgba(0,0,0,0)', showlegend=True, legend=dict(font=dict(size=9, color='#cbd5e1')))
                st.plotly_chart(fig_pie, use_container_width=True)

            with c2:
                st.caption("주요 불량 패턴 일자별 추이 (Today 실시간 반영)")
                today_scratch = (st.session_state.class_counts['Scratch'] / total_wafers) * 100
                today_edge = (st.session_state.class_counts['Edge-Ring'] / total_wafers) * 100
                today_random = (st.session_state.class_counts['Random'] / total_wafers) * 100
                
                trend_df = pd.DataFrame(st.session_state.trend_log + [{
                    "Date": "Today",
                    "Scratch": round(today_scratch, 2),
                    "Edge-Ring": round(today_edge, 2),
                    "Random": round(today_random, 2)
                }])
                
                fig_line = go.Figure()
                fig_line.add_trace(go.Scatter(x=trend_df["Date"], y=trend_df["Scratch"], mode='lines+markers', name='Scratch', line=dict(color='#818cf8', width=2.5)))
                fig_line.add_trace(go.Scatter(x=trend_df["Date"], y=trend_df["Edge-Ring"], mode='lines+markers', name='Edge-Ring', line=dict(color='#38bdf8', width=2)))
                fig_line.add_trace(go.Scatter(x=trend_df["Date"], y=trend_df["Random"], mode='lines+markers', name='Random', line=dict(color='#2dd4bf', width=2)))
                fig_line.update_layout(
                    margin=dict(l=0, r=0, t=10, b=0), height=220,
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#94a3b8', size=9), legend=dict(orientation="h", y=1.18)
                )
                st.plotly_chart(fig_line, use_container_width=True)

            st.markdown('</div>', unsafe_allow_html=True)

        with btm_col2:
            st.markdown('<div class="card-box">', unsafe_allow_html=True)
            st.markdown(f'<div class="card-title">🔧 FDC 공정 점검 가이드 ({selected_res["pred_class"]})</div>', unsafe_allow_html=True)
            
            if selected_res["pred_class"] == "none":
                st.success("정상 양품(none)으로 판정되었습니다. 설비 파라미터가 정상 범위 내에 있습니다.")
            else:
                st.warning(f"**{selected_res['pred_class']}** 결함이 검출되었습니다. 아래 원인 설비 및 체크리스트를 점검하십시오.")
            
            for cause, items in GUIDE_DATA.get(selected_res["pred_class"], []):
                with st.expander(f"🔹 {cause}", expanded=True):
                    for item in items:
                        st.markdown(f"- {item}")

            st.markdown('</div>', unsafe_allow_html=True)

elif menu == "라인 모니터링":
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.subheader(f"📈 {fab_line} 클래스별 누적 발생 건수 현황")
    bar_df = pd.DataFrame({
        "불량 유형": list(st.session_state.class_counts.keys()),
        "누적 건수": list(st.session_state.class_counts.values())
    })
    fig_bar = go.Figure(data=[go.Bar(x=bar_df["불량 유형"], y=bar_df["누적 건수"], marker_color='#6366f1')])
    fig_bar.update_layout(height=400, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='white'))
    st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "판정 이력 및 리포트":
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.subheader("📋 실시간 웨이퍼맵 판정 이력 (MES/YMS Log)")
    if len(st.session_state.history) > 0:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)
        
        csv_data = hist_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label="📥 분석 리포트 CSV 다운로드",
            data=csv_data,
            file_name=f"WAVE_Report_{lot_id}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            type="primary"
        )
    else:
        st.info("아직 분석 이력이 없습니다. [대시보드]에서 웨이퍼맵 파일을 업로드해 분석을 실행하십시오.")
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "공정 점검 매뉴얼":
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.subheader("🛠️ 반도체 공정 불량 유형별 표준 대응 매뉴얼 (SOP)")
    selected_type = st.selectbox("불량 패턴 선택:", CLASSES)
    for cause, items in GUIDE_DATA.get(selected_type, []):
        st.markdown(f"#### 🔹 {cause}")
        for item in items:
            st.markdown(f"- {item}")
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "시스템 아키텍처":
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.subheader("ℹ️ W.A.V.E. Enterprise YMS/ADC 시스템 구조")
    st.markdown(f"""
    - **시스템 명칭**: W.A.V.E. (Wafer Anomaly & Vision-based Evaluation)
    - **추론 엔진**: Multi-Fold Vision Transformer Ensemble ({len(models_dict)}개 모델 가중 평균 추론)
    - **입력 파이프라인**: Raw Wafer Map → 유효 다이 결함률 정량 산출 → 64×64 Zero-Padding → 정규화(`/ 2.0`)
    - **이상 감지(FDC)**: 실시간 누적 불량률 계산 및 설정 임계치(`{alarm_threshold}%`) 초과 시 설비 인터록(Interlock) 경보 발령
    - **분류 클래스**: 9종 (`Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Near-full`, `Random`, `Scratch`, `none`)
    """)
    st.markdown('</div>', unsafe_allow_html=True)
