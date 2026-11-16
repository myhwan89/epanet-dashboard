"""
EPANET 관망해석 웹앱 — 발표용
  실행: py -m streamlit run present.py   (또는 run_present.bat)
  왼쪽 메뉴를 차례로 눌러가며 보여주는 구성:
    🗺 관망도 → ⏱ 시간대별 압력 → 💧 관로 유량 → 📉 수요 변경 → ➕ 신규 수요 추가 → 📈 수요 증가 분석
  계산은 epanet_engine.py (WNTR → EPANET 2.2)가 담당합니다.
"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd
import streamlit as st

import time
import epanet_engine as _eng

# 클라우드에서 첫 접속이 동시에 들어오면 엔진 모듈이 아직 다 읽히지 않은 상태로 보일 수 있음
# → 마지막에 정의되는 함수가 생길 때까지 잠깐 기다린다 (최대 30초)
for _ in range(60):
    if hasattr(_eng, "find_min_diameter"):
        break
    time.sleep(0.5)
STD_DIAM_MM, DEFAULT_DIURNAL = _eng.STD_DIAM_MM, _eng.DEFAULT_DIURNAL
compare_results, has_demand_patterns, load_network = _eng.compare_results, _eng.has_demand_patterns, _eng.load_network
make_eps, network_geometry, run_model, sweep_summary = _eng.make_eps, _eng.network_geometry, _eng.run_model, _eng.sweep_summary

st.set_page_config(page_title="EPANET 관망해석", page_icon="💧", layout="wide")

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    st.error("plotly가 필요합니다. cmd에서 `py -m pip install plotly` 실행 후 새로고침하세요.")
    st.stop()

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(APP_DIR, "networks")
DATA_DIR = os.environ.get("EPANET_DATA_DIR", r"C:\epanet_data")
PRIVATE_DIR = os.path.join(DATA_DIR, "raw")

PAGES = ["🗺 관망도", "🎨 압력 분포", "📈 압력 변화", "🌊 유량 분포", "📈 유량 변화",
         "🔧 수요 변경", "➕ 신규 수요 추가", "📊 수요 증가 분석"]

# =====================================================================
# 사이드바: 관망 · 메뉴 · 모의 조건
# =====================================================================
st.sidebar.title("💧 EPANET 관망해석")
files = {}
for folder, tag in [(PUBLIC_DIR, "공개"), (os.path.join(PUBLIC_DIR, "mcp_out"), "MCP 생성"), (PRIVATE_DIR, "🔒 로컬")]:
    for p in sorted(glob.glob(os.path.join(folder, "*.inp"))):
        files[f"[{tag}] {os.path.basename(p)}"] = p
up = st.sidebar.file_uploader("📂 INP 파일 올리기 (EPANET에서 만든 관망)", type=["inp"],
                              help="EPANET에서 그리거나 수정한 관망을 바로 불러옵니다. "
                                   "배포된 웹앱에 올린 파일은 외부 서버로 전송되므로 공개·가상 관망만 올리세요.")
if up is not None:
    files = {f"[업로드] {up.name}": up.getvalue(), **files}
if not files:
    st.info("networks 폴더에 INP 파일을 넣거나, 위에서 INP 파일을 올려주세요.")
    st.stop()
labels = list(files)
default_i = 0 if up is not None else next((i for i, l in enumerate(labels) if "ky15_base" in l), 0)
net_label = st.sidebar.selectbox("관망", labels, index=default_i)
if isinstance(files[net_label], bytes):
    raw = files[net_label]
else:
    with open(files[net_label], "rb") as f:
        raw = f.read()
try:
    base_wn, _ = load_network(raw, net_label)
except Exception as e:
    st.error(f"INP 파일을 읽지 못했습니다: {e}")
    st.stop()
net_key = (net_label, hashlib.md5(raw).hexdigest())

# 정상류 모델이면 원본 패턴·제어를 그대로 두고 24시간으로만 늘림
eps_note = ""
if base_wn.options.time.duration == 0 and has_demand_patterns(base_wn):
    model_wn, _, _ = make_eps(base_wn, net_key, 24, 60, tuple(DEFAULT_DIURNAL), False, False, 30, 90, True)
    eps_note = "원본 정상류 모델을 24시간 모의로 확장(원본 패턴·제어 유지)"
else:
    model_wn = base_wn

page = st.sidebar.radio("메뉴", PAGES, key="page")

with st.sidebar.expander("⚙️ 모의 조건", expanded=False):
    mult = st.slider("전체 수요 배율", 0.5, 2.0, 1.0, 0.1)
    is_pdd = st.radio("해석 방법", ["DDA (EPANET 기본)", "PDD (압력 의존 수요)"],
                      help="DDA: 수요가 모두 공급된다고 가정 → 물이 부족하면 음압으로 나타남\n\n"
                           "PDD: 압력이 낮으면 공급량이 줄어듦 → 단수·공급률(%)로 나타남").startswith("PDD")
    p_min, p_req = 0.0, 15.0
    if is_pdd:
        p_min = st.number_input("P_min (m): 이하면 공급 0", 0.0, 50.0, 0.0, 1.0)
        p_req = st.number_input("P_req (m): 이상이면 100% 공급", 1.0, 100.0, 15.0, 1.0)
    low_p = st.number_input("저압 기준 (m)", 0.0, 100.0, 15.0, 1.0)
st.sidebar.caption(f"계산 엔진: EPANET 2.2 (WNTR) · {('DDA' if not is_pdd else 'PDD')} · 수요 {mult:.1f}배")
if eps_note:
    st.sidebar.caption("⏱ " + eps_note)


@st.cache_resource(show_spinner="EPANET 계산 중...")
def base_run(_wn, key, mult, is_pdd, p_min, p_req, low_p):
    return run_model(_wn, mult, is_pdd, p_min, p_req, low_p)


def get_base(pdd=None):
    pdd = is_pdd if pdd is None else pdd
    return base_run(model_wn, net_key, mult, pdd, p_min, p_req, low_p)


def node_demand_now(wn, nid, mult=1.0):
    """절점의 현재 기본 수요 (m³/h)와 하루 평균 수요 (m³/h, 패턴·배율 반영)"""
    j = wn.get_node(nid)
    base = avg = 0.0
    for d in j.demand_timeseries_list:
        q = d.base_value * 3600
        pn = d.pattern_name or (wn.options.hydraulic.pattern
                                if wn.options.hydraulic.pattern in wn.pattern_name_list else None)
        f = float(np.mean(wn.get_pattern(pn).multipliers)) if pn else 1.0
        base += q
        avg += q * f
    return base, avg * mult


def fill_demand_cols(df, wn, mult):
    """수요 변경 표의 표시용 열(현재·평균·변경 후)을 채운다"""
    df = df.copy()
    jset = set(wn.junction_name_list)
    cur, avg, after = [], [], []
    for _, row in df.iterrows():
        nid = str(row.get("절점") or "").strip()
        if nid not in jset:
            cur.append(None); avg.append(None); after.append(None)
            continue
        b, a = node_demand_now(wn, nid, mult)
        v, how = row.get("값"), row.get("방식")
        if v is None or pd.isna(v):
            new = None
        elif how == "배율":
            new = b * float(v)
        elif how == "설정 (m³/h)":
            new = float(v)
        else:
            new = b + float(v)
        cur.append(round(b, 3)); avg.append(round(a, 3)); after.append(None if new is None else round(new, 3))
    df["현재 기준 수요 (m³/h)"] = cur
    df["하루 평균 (m³/h)"] = avg
    df["변경 후 기준 수요 (m³/h)"] = after
    return df


def _chg_edited(ekey, wn, mult):
    """표가 바뀔 때마다 편집 내용을 반영하고 표시용 열을 다시 계산"""
    delta = st.session_state.get(ekey) or {}
    df = st.session_state["chg_df"].copy()
    for i, ch in (delta.get("edited_rows") or {}).items():
        for col, v in ch.items():
            df.at[df.index[int(i)], col] = v
    dels = [df.index[int(i)] for i in (delta.get("deleted_rows") or []) if int(i) < len(df)]
    df = df.drop(index=dels)
    for row in delta.get("added_rows") or []:
        df = pd.concat([df, pd.DataFrame([{"절점": None, "방식": "추가 (m³/h)", "값": None, **row}])],
                       ignore_index=True)
    st.session_state["chg_df"] = fill_demand_cols(df.reset_index(drop=True), wn, mult)
    st.session_state["chg_ver"] = st.session_state.get("chg_ver", 0) + 1


geom = network_geometry(base_wn, net_key)
if not geom["has_coords"]:
    st.error("이 INP에는 좌표가 없어 관망도를 그릴 수 없습니다.")
    st.stop()
coords, ends = geom["coords"], geom["ends"]
link_types = {lid: base_wn.get_link(lid).link_type for lid in ends.index}


# =====================================================================
# 그리기 도구
# =====================================================================
def flow_direction(q):
    """유량 부호 → 실제 흐름 방향 글자 (INP의 관로 정의 방향 기준)"""
    e = ends.reindex(q.index)
    return pd.Series(np.where(q >= 0, e["s"] + " → " + e["e"], e["e"] + " → " + e["s"]), index=q.index)


def net_map(node_val=None, node_title="압력 (m)", cmin=None, cmax=None, cscale="RdYlBu",
            link_mag=None, link_dir=None, marks=(), added=None, height=560, node_hover=None):
    fig = go.Figure()
    # 관로
    if link_mag is None:
        fig.add_trace(go.Scattergl(x=geom["line_x"], y=geom["line_y"], mode="lines", hoverinfo="skip",
                                   line=dict(color="#9AA4B2", width=1.2), name="관로"))
    else:
        fig.add_trace(go.Scattergl(x=geom["line_x"], y=geom["line_y"], mode="lines", hoverinfo="skip",
                                   line=dict(color="#E1E5EA", width=1), showlegend=False))
        v = link_mag[link_mag.index.isin(ends.index)].abs()
        edges = np.unique(np.quantile(v.values, [0, 0.5, 0.75, 0.9, 0.97, 1.0])) if len(v) else np.array([0, 1])
        colors = ["#BFD7EA", "#6BAED6", "#2171B5", "#F28E2B", "#D62728"]
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            ids = v[(v >= lo) & ((v < hi) if i < len(edges) - 2 else (v <= hi))].index
            xs, ys = [], []
            for lid in ids:
                s_, e_ = ends.loc[lid, ["s", "e"]]
                xs += [coords.loc[s_, "x"], coords.loc[e_, "x"], None]
                ys += [coords.loc[s_, "y"], coords.loc[e_, "y"], None]
            if xs:
                fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", hoverinfo="skip",
                                           line=dict(color=colors[min(i, 4)], width=1.5 + 1.2 * i),
                                           name=f"유량 {lo:,.0f}~{hi:,.0f} m³/h"))
    # 관로 정보 (가운데에 마우스)
    mid = (coords.loc[ends["s"]].to_numpy() + coords.loc[ends["e"]].to_numpy()) / 2
    lab = ends["label"].copy()
    if link_mag is not None:
        lab = lab + "<br>유량 " + link_mag.reindex(ends.index).abs().map("{:,.1f}".format) + " m³/h"
    if link_dir is not None:
        lab = lab + "<br>흐름 " + link_dir.reindex(ends.index).fillna("")
    fig.add_trace(go.Scattergl(x=mid[:, 0], y=mid[:, 1], mode="markers", showlegend=False,
                               marker=dict(size=8, color="rgba(0,0,0,0)"), text=lab,
                               hovertemplate="%{text}<extra></extra>"))
    # 절점
    if node_val is None:
        j = [n for n in base_wn.junction_name_list if n in coords.index]
        xy = coords.loc[j]
        txt = node_hover.reindex(j) if node_hover is not None else pd.Series(j, index=j)
        fig.add_trace(go.Scattergl(x=xy["x"], y=xy["y"], mode="markers", name="절점",
                                   marker=dict(size=4, color="#5A6270"), text=txt,
                                   hovertemplate="%{text}<extra></extra>"))
    else:
        v = node_val[node_val.index.isin(coords.index)]
        xy = coords.loc[v.index]
        fig.add_trace(go.Scattergl(
            x=xy["x"], y=xy["y"], mode="markers", name=node_title,
            marker=dict(size=7, color=v.values, colorscale=cscale, cmin=cmin, cmax=cmax,
                        colorbar=dict(title=node_title, thickness=14)),
            text=v.index, customdata=v.values,
            hovertemplate="절점 %{text}<br>" + node_title + " %{customdata:.2f}<extra></extra>"))
    # 강조 표시
    for ids, label, color, symbol, size in marks:
        ids = [i for i in ids if i in coords.index]
        if ids:
            xy = coords.loc[ids]
            fig.add_trace(go.Scattergl(x=xy["x"], y=xy["y"], mode="markers", name=f"{label} {len(ids)}",
                                       marker=dict(size=size, color=color, symbol=symbol,
                                                   line=dict(width=2, color=color)),
                                       text=ids, hovertemplate=label + " %{text}<extra></extra>"))
    # 신규 절점·관로
    if added:
        xs, ys = [], []
        for n, a in added.items():
            xs += [a["conn_xy"][0], a["xy"][0], None]
            ys += [a["conn_xy"][1], a["xy"][1], None]
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(color="#00A86B", width=5),
                                   name="신규 관로", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[a["xy"][0] for a in added.values()], y=[a["xy"][1] for a in added.values()],
                                 mode="markers+text", text=list(added), textposition="top center",
                                 marker=dict(size=18, symbol="star", color="#00A86B", line=dict(width=1, color="black")),
                                 name="신규 절점", hovertemplate="신규 절점 %{text}<extra></extra>"))
    # 시설
    pumps = [l for l, t in link_types.items() if t == "Pump"]
    valves = [l for l, t in link_types.items() if t == "Valve"]
    for ids, label, color, symbol, size in [(geom["tanks"], "배수지", "#1F4E99", "square", 14),
                                            (geom["reservoirs"], "수원", "#2CA02C", "triangle-up", 16)]:
        if ids:
            xy = coords.loc[ids]
            fig.add_trace(go.Scattergl(x=xy["x"], y=xy["y"], mode="markers", name=label, text=ids,
                                       marker=dict(size=size, symbol=symbol, color=color, line=dict(color="white", width=1)),
                                       hovertemplate=label + " %{text}<extra></extra>"))
    for ids, label, color, symbol in [(pumps, "펌프", "#9467BD", "circle"), (valves, "밸브", "#8C564B", "diamond")]:
        if ids:
            m = (coords.loc[ends.loc[ids, "s"]].to_numpy() + coords.loc[ends.loc[ids, "e"]].to_numpy()) / 2
            fig.add_trace(go.Scattergl(x=m[:, 0], y=m[:, 1], mode="markers", name=label, text=ids,
                                       marker=dict(size=10, symbol=symbol, color=color, line=dict(color="white", width=1)),
                                       hovertemplate=label + " %{text}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white", dragmode="pan",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right"))
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})


def ts_chart(df, ylab, hour=None, hline=None, height=360, dash_cols=()):
    fig = go.Figure()
    for c in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df[c], name=str(c), mode="lines",
                                 line=dict(width=2.5, dash="dot" if c in dash_cols else "solid")))
    if hline is not None:
        fig.add_hline(y=hline, line=dict(color="#D62728", dash="dash", width=1),
                      annotation_text=f"저압 기준 {hline:g} m", annotation_position="bottom right")
    if hour is not None:
        fig.add_vline(x=hour, line=dict(color="#888", dash="dot"))
    fig.update_layout(height=height, hovermode="x unified", margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="시간 (h)", yaxis_title=ylab,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig, use_container_width=True)


def hour_picker(r, key, default="min"):
    hours = list(r["junction_p"].index)
    k = r["kpi"]
    d = k.get("최저압 발생 시각 (h)", hours[0]) if default == "min" else hours[0]
    d = min(hours, key=lambda h: abs(h - d))
    return st.select_slider("시각", options=hours, value=d, format_func=lambda h: f"{h:g}시", key=key)


def p_scale(r):
    vals = r["junction_p"].to_numpy()
    return 0.0, float(max(np.nanpercentile(vals, 98), low_p + 5))


# =====================================================================
# 페이지
# =====================================================================
name = net_label.split("] ", 1)[-1]

if page == PAGES[0]:   # ---------------- 관망도 ----------------
    st.title(f"🗺 관망 개요 · {name}")
    tot_len = sum(l.length for _, l in base_wn.pipes()) / 1000
    c = st.columns(7)
    c[0].metric("절점", f"{base_wn.num_junctions:,}")
    c[1].metric("관로", f"{base_wn.num_pipes:,}", f"총 {tot_len:,.0f} km", delta_color="off")
    c[2].metric("배수지", base_wn.num_tanks)
    c[3].metric("수원", base_wn.num_reservoirs)
    c[4].metric("펌프", base_wn.num_pumps)
    c[5].metric("밸브", base_wn.num_valves)
    c[6].metric("모의 기간", f"{model_wn.options.time.duration / 3600:g} h")
    elev = st.toggle("절점 표고로 색칠", value=False)
    hover = pd.Series({n: f"절점 {n}<br>표고 {base_wn.get_node(n).elevation:.1f} m<br>기본 수요 "
                          f"{sum(d.base_value for d in base_wn.get_node(n).demand_timeseries_list) * 3600:.2f} m³/h"
                       for n in base_wn.junction_name_list})
    if elev:
        ev = pd.Series({n: base_wn.get_node(n).elevation for n in base_wn.junction_name_list})
        net_map(ev, "표고 (m)", cscale="Earth")
    else:
        net_map(node_hover=hover)
    st.caption("■ 배수지 · ▲ 수원 · ● 펌프 · ◆ 밸브 · 마우스 휠로 확대/축소, 드래그로 이동, 점·관로 가운데에 마우스를 올리면 정보 표시")
    if "ky15" in name.lower():
        st.caption("자료: Kentucky Water Distribution System Research Database KY15 (Ormsbee et al., 2022, "
                   "J. Water Resour. Plann. Manage. 148(5)). 기준 모델 구축 과정은 보고서 참조.")

elif page == PAGES[1]:   # ---------------- 압력 분포 (지도) ----------------
    st.title("🎨 시간대별 압력 분포")
    r = get_base()
    k = r["kpi"]
    c = st.columns(4)
    c[0].metric("최소 압력", f"{k['최소 압력 (m)']} m", f"절점 {k['최소 압력 절점']}", delta_color="off")
    c[1].metric("최소 압력 시각", f"{k.get('최저압 발생 시각 (h)', 0):g}시")
    c[2].metric("음압 절점", f"{k['음압 절점 수']:,}개")
    c[3].metric(f"저압 절점 (<{low_p:g} m)", f"{k[f'저압 절점 수 (<{low_p:g} m)']:,}개")
    hour = hour_picker(r, "p_hour")
    pv = r["junction_p"].loc[hour]
    cmin, cmax = p_scale(r)
    net_map(pv, "압력 (m)", cmin, cmax,
            marks=[(list(pv.index[pv < 0]), "음압", "#111111", "x", 12),
                   (list(pv.index[(pv >= 0) & (pv < low_p)]), "저압", "#FF9F1C", "circle-open", 12)])
    st.caption(f"{hour:g}시 · 시각 막대를 움직이면 시간대별 분포가 바뀝니다 (색 범위는 하루 전체 기준 고정) · "
               "절점별 그래프는 왼쪽 '📈 압력 변화' 메뉴")

elif page == PAGES[2]:   # ---------------- 압력 변화 (그래프) ----------------
    st.title("📈 절점별 압력 변화")
    r = get_base()
    worst = r["node_min"].nsmallest(30)
    g1, g2 = st.columns([3, 2])
    sel = g1.multiselect("절점 (압력이 낮은 30곳 중)", list(worst.index), default=list(worst.index[:3]), key="p_nodes")
    extra = [x.strip() for x in g2.text_input("다른 절점 ID (쉼표, 🗺 관망도에서 확인)", "", key="p_extra").split(",")
             if x.strip() in r["junction_p"].columns]
    ids = list(dict.fromkeys(sel + extra))
    if ids:
        ch, tb = st.columns([3, 1])
        with ch:
            ts_chart(r["junction_p"][ids], "압력 (m)", hline=low_p, height=470)
        jp = r["junction_p"][ids]
        summ = pd.DataFrame({"최소 (m)": jp.min().round(1), "최소 시각": jp.idxmin().map(lambda h: f"{h:g}시"),
                             "평균 (m)": jp.mean().round(1), "최대 (m)": jp.max().round(1)})
        summ.index.name = "절점"
        tb.dataframe(summ, height=470)

elif page == PAGES[3]:   # ---------------- 유량 분포 (지도) ----------------
    st.title("🌊 관로 유량 분포")
    r = get_base()
    lf = r["link_flow"]
    t1, t2 = st.columns([1, 3])
    peak = t1.toggle("하루 중 최대 유량", value=False)
    with t2:
        if peak:
            mag, dirn, hour, when = lf.abs().max(), flow_direction(lf.mean()), None, "하루 중 최대 (방향은 평균 흐름 기준)"
        else:
            hour = hour_picker(r, "q_hour", default="first")
            q = lf.loc[hour]
            mag, dirn, when = q.abs(), flow_direction(q), f"{hour:g}시"
    top = mag.idxmax()
    c = st.columns(4)
    c[0].metric("최대 유량", f"{mag.max():,.1f} m³/h", f"{top} ({link_types.get(top, '')})", delta_color="off")
    c[1].metric("최대 유속", f"{float((r['link_vel'].loc[hour] if hour is not None else r['link_vel'].max()).max()):.2f} m/s")
    c[2].metric("총 공급량", f"{float(r['demand_total'].loc[hour] if hour is not None else r['demand_total'].max()):,.1f} m³/h")
    c[3].metric("가동 펌프", f"{int(sum(1 for l, t in link_types.items() if t == 'Pump' and (lf[l].loc[hour] if hour is not None else lf[l].abs().max()) > 1e-3))}"
                f" / {sum(1 for t in link_types.values() if t == 'Pump')}대")
    net_map(link_mag=mag, link_dir=dirn)
    st.caption(f"{when} · 굵고 붉을수록 유량이 큰 관로 · 관로 가운데에 마우스를 올리면 유량과 흐름 방향(A → B) · "
               "관로별 그래프는 왼쪽 '📈 유량 변화' 메뉴")

elif page == PAGES[4]:   # ---------------- 유량 변화 (그래프) ----------------
    st.title("📈 관로별 유량 변화")
    r = get_base()
    lf = r["link_flow"]
    tops = lf.abs().max().nlargest(30).index.tolist()
    pipe_tops = [l for l in tops if link_types.get(l) == "Pipe"]
    g1, g2 = st.columns([3, 2])
    sel = g1.multiselect("관로 (유량이 큰 30개 중)", tops, default=pipe_tops[:3], key="q_links")
    extra = [x.strip() for x in g2.text_input("다른 관로 ID (쉼표, 🌊 유량 분포에서 확인)", "", key="q_extra").split(",")
             if x.strip() in lf.columns]
    ids = list(dict.fromkeys(sel + extra))
    if ids:
        ch, tb = st.columns([3, 2])
        with ch:
            ts_chart(lf[ids].abs(), "유량 (m³/h)", height=470)
        tbl = pd.DataFrame({
            "흐름 방향": flow_direction(lf[ids].mean()),
            "평균 (m³/h)": lf[ids].abs().mean().round(1),
            "최대 (m³/h)": lf[ids].abs().max().round(1),
            "최대 유속 (m/s)": r["link_vel"][ids].max().round(2),
            "관경 (mm)": [round(getattr(base_wn.get_link(i), "diameter", np.nan) * 1000) for i in ids]})
        tbl.index.name = "관로"
        tb.dataframe(tbl, height=470)
        st.caption("유량은 크기로 표시합니다. 흐름 방향은 하루 평균 기준이며, 표의 'A → B'는 A에서 B로 흐른다는 뜻입니다.")

elif page in (PAGES[5], PAGES[6]):   # ---------------- 수요 변경 / 신규 수요 ----------------
    is_add = page == PAGES[6]
    st.title("➕ 신규 수요 추가" if is_add else "📉 절점 수요 변경")
    st.caption("수요를 바꾼 뒤 [▶ 시나리오 실행]을 누르면, 같은 조건의 변경 전 결과와 비교합니다.")
    skey = "add_res" if is_add else "chg_res"
    _prev = st.session_state.get(skey)
    has_res = bool(_prev and _prev["net"] == net_key)
    with st.expander("✏️ 입력", expanded=not has_res):
        pdd_here = st.toggle("PDD로 보기 (단수·공급률)", value=is_pdd,
                             help="DDA는 물이 부족하면 음압으로, PDD는 공급률(%)로 보여줍니다.")
        if is_add:
            st.markdown("새 절점을 기존 절점에 새 관로로 연결합니다. 표고를 비우면 연결 절점과 같게, 신규 절점끼리 이어도 됩니다.")
            df = st.data_editor(
                pd.DataFrame([{"신규 절점": "N-1", "연결 절점": "", "표고 (m)": None, "기본 수요 (m³/h)": 20.0,
                               "관 길이 (m)": 500.0, "관경 (mm)": 150.0, "조도 C": 130.0}]),
                num_rows="dynamic", hide_index=True, key="add_tbl", use_container_width=True)
            inputs, errs, known = [], [], set(base_wn.node_name_list)
            for _, row in df.iterrows():
                new, conn = str(row.get("신규 절점") or "").strip(), str(row.get("연결 절점") or "").strip()
                if not new or new == "nan":
                    continue
                if not conn or conn in ("nan", "None"):
                    continue                      # 연결 절점을 아직 안 넣은 행은 건너뜀
                if new in known:
                    errs.append(f"{new}: 이미 있는 ID")
                elif conn not in known:
                    errs.append(f"{new}: 연결 절점 '{conn}'을 지도에서 찾아 넣어주세요")
                elif pd.isna(row.get("관 길이 (m)")) or pd.isna(row.get("관경 (mm)")):
                    errs.append(f"{new}: 관 길이·관경 필요")
                else:
                    inputs.append({"신규 절점": new, "연결 절점": conn,
                                   "표고 (m)": None if pd.isna(row.get("표고 (m)")) else float(row["표고 (m)"]),
                                   "기본 수요 (m³/h)": 0.0 if pd.isna(row.get("기본 수요 (m³/h)")) else float(row["기본 수요 (m³/h)"]),
                                   "관 길이 (m)": float(row["관 길이 (m)"]), "관경 (mm)": float(row["관경 (mm)"]),
                                   "조도 C": 130.0 if pd.isna(row.get("조도 C")) else float(row["조도 C"])})
                    known.add(new)
        else:
            st.markdown("절점을 고르면 **현재 수요**가 바로 표시됩니다. 값의 m³/h는 기본 수요(패턴 적용 전)이며, "
                        "그 절점의 시간 패턴을 그대로 따릅니다.")
            jlist = sorted(base_wn.junction_name_list)
            if st.session_state.get("chg_net") != net_key:          # 관망이 바뀌면 표 초기화
                st.session_state["chg_net"] = net_key
                st.session_state["chg_ver"] = st.session_state.get("chg_ver", 0) + 1
                st.session_state["chg_df"] = fill_demand_cols(
                    pd.DataFrame([{"절점": None, "방식": "추가 (m³/h)", "값": 20.0}]), model_wn, mult)
            st.session_state["chg_df"] = fill_demand_cols(st.session_state["chg_df"], model_wn, mult)  # 배율 변경 반영
            ekey = f"chg_tbl_{st.session_state['chg_ver']}"
            df = st.data_editor(
                st.session_state["chg_df"], num_rows="dynamic", hide_index=True, key=ekey,
                use_container_width=True, on_change=_chg_edited, args=(ekey, model_wn, mult),
                column_order=["절점", "현재 기준 수요 (m³/h)", "하루 평균 (m³/h)", "방식", "값", "변경 후 기준 수요 (m³/h)"],
                column_config={
                    "절점": st.column_config.SelectboxColumn(options=jlist, help="목록에서 고르거나 ID를 입력해 찾기"),
                    "방식": st.column_config.SelectboxColumn(options=["배율", "추가 (m³/h)", "설정 (m³/h)"], required=True),
                    "현재 기준 수요 (m³/h)": st.column_config.NumberColumn(disabled=True, format="%.2f",
                                                                     help="INP의 기본 수요 (패턴 적용 전)"),
                    "하루 평균 (m³/h)": st.column_config.NumberColumn(disabled=True, format="%.2f",
                                                                 help="기본 수요 × 시간 패턴 평균 × 전체 수요 배율"),
                    "변경 후 기준 수요 (m³/h)": st.column_config.NumberColumn(disabled=True, format="%.2f")})
            inputs, errs, jset = [], [], set(base_wn.junction_name_list)
            for _, row in df.iterrows():
                nid = str(row.get("절점") or "").strip()
                if not nid or nid in ("nan", "None") or pd.isna(row.get("값")):
                    continue
                if nid not in jset:
                    errs.append(f"'{nid}' 없음")
                else:
                    inputs.append({"절점": nid, "방식": row.get("방식") or "배율", "값": float(row["값"])})
        if errs:
            st.error(" / ".join(errs))
        skey = "add_res" if is_add else "chg_res"
        if st.button("▶ 시나리오 실행", type="primary", disabled=not inputs):
            with st.spinner("변경 전·후를 계산 중..."):
                b = get_base(pdd_here)
                rr = run_model(model_wn, mult, pdd_here, p_min, p_req, low_p,
                               node_changes=None if is_add else inputs, additions=inputs if is_add else None)
                st.session_state[skey] = {"net": net_key, "inputs": inputs, "r": rr, "base": b,
                                          "cmp": compare_results(b, rr, low_p), "pdd": pdd_here,
                                          "cond": (mult, p_min, p_req, low_p)}
    res = st.session_state.get(skey)
    if res and res["net"] == net_key:
        rr, b, cmp_ = res["r"], res["base"], res["cmp"]
        ck = cmp_["kpi"]
        c = st.columns(4)
        if is_add:
            c[0].metric("신규 절점 최소 압력", f"{ck.get('신규 절점 최소 압력 (m)', '-')} m")
        else:
            c[0].metric("최대 압력 저하", f"{ck['최대 압력 저하 (m)']} m")
        c[1].metric("새 음압 절점", f"{ck['새 음압 절점 수']:,}개")
        c[2].metric("새 저압 절점", f"{ck['새 저압 절점 수']:,}개")
        if res["pdd"] and rr.get("supply") is not None:
            sr = rr["supply"]["ratio"] * 100
            c[3].metric("공급률 50% 미만 절점", f"{int((sr < 50).sum()):,}개", f"최저 {sr.min():.0f}%", delta_color="off")
        else:
            c[3].metric("압력이 바뀐 절점 (≥0.5 m)", f"{ck['압력 변화 절점 수 (≥0.5 m)']:,}개")
        if ck["새 음압 절점 수"] and not res["pdd"]:
            st.warning("음압이 새로 생겼습니다 → 이 절점들은 실제로는 물이 나오지 않거나 적게 나옵니다. "
                       "'PDD로 보기'를 켜고 다시 실행하면 공급률로 볼 수 있습니다.")
        t = cmp_["table"]
        marks = [(list(t.index[t["판정"] == "새 음압"]), "새 음압", "#111111", "x", 12),
                 (list(t.index[t["판정"] == "새 저압"]), "새 저압", "#FF9F1C", "circle-open", 12)]
        if not is_add:
            marks.append(([x["절점"] for x in res["inputs"]], "수요 변경", "#7B2CBF", "diamond", 16))
        tab_names = ["🗺 압력 변화 지도", "🗺 변경 후 압력 지도", "📈 압력 그래프", "📋 바뀐 절점"]
        if is_add:
            tab_names.append("🔧 최소 관경")
        tabs = st.tabs(tab_names)
        with tabs[0]:
            d = cmp_["delta"]
            lim = max(float(d.abs().quantile(0.99)) if len(d) else 1.0, 0.5)
            net_map(d, "압력 변화 (m)", -lim, lim, "RdBu", marks=marks, added=rr.get("added"), height=520)
            st.caption("빨간색 = 압력이 낮아진 절점, 파란색 = 높아진 절점 (하루 중 최소 압력 기준)")
        with tabs[1]:
            cmin, cmax = p_scale(rr)
            net_map(rr["node_min"], "최소 압력 (m)", cmin, cmax, marks=marks, added=rr.get("added"), height=520)
        with tabs[2]:
            focus = list(rr.get("added") or {}) if is_add else [x["절점"] for x in res["inputs"]]
            focus = [n for n in focus if n in rr["junction_p"].columns]
            drop = [n for n in cmp_["delta"].nsmallest(3).index if n not in focus]
            show = (focus + drop)[:4]
            if show:
                df_ts = pd.concat({**{f"{n}": rr["junction_p"][n] for n in show},
                                   **{f"{n} (전)": b["junction_p"][n] for n in show if n in b["junction_p"].columns}},
                                  axis=1)
                ts_chart(df_ts, "압력 (m)", hline=low_p, height=470,
                         dash_cols=[c_ for c_ in df_ts.columns if c_.endswith("(전)")])
                st.caption("실선 = 변경 후, 점선 = 변경 전 · " + ("신규 절점과 " if is_add else "수요를 바꾼 절점과 ")
                           + "압력이 가장 많이 떨어진 절점")
        with tabs[3]:
            st.dataframe(t, height=480)
        if is_add:
          with tabs[4]:
              st.caption("신규 관로 관경을 D50부터 D600까지 바꿔가며, 새 음압이 없고 신규 절점이 저압 기준 이상인 가장 작은 관경을 찾습니다.")
              if st.button("▶ 최소 관경 계산"):
                  rows, prog = [], st.progress(0.0)
                  cands = [d_ for d_ in STD_DIAM_MM if d_ <= 600]
                  base_neg = int((b["node_min"] < 0).sum())
                  for i, d_ in enumerate(cands):
                      trial = [dict(x, **{"관경 (mm)": float(d_)}) for x in res["inputs"]]
                      lr = run_model(model_wn, mult, res["pdd"], p_min, p_req, low_p, light=True, additions=trial)
                      nm = lr["node_min"]
                      new_ids = [x["신규 절점"] for x in res["inputs"]]
                      rows.append({"관경 (mm)": d_, "신규 절점 최소 압력 (m)": round(float(nm[new_ids].min()), 2),
                                   "음압 절점 수": int((nm < 0).sum())})
                      prog.progress((i + 1) / len(cands), text=f"D{d_}")
                  prog.empty()
                  tb = pd.DataFrame(rows)
                  ok = tb[(tb["음압 절점 수"] <= base_neg) & (tb["신규 절점 최소 압력 (m)"] >= low_p)]
                  st.session_state["mindia"] = {"net": net_key, "tbl": tb,
                                                "best": int(ok["관경 (mm)"].iloc[0]) if len(ok) else None}
              md = st.session_state.get("mindia")
              if md and md["net"] == net_key:
                  if md["best"]:
                      st.success(f"조건을 만족하는 최소 관경: **D{md['best']} mm**")
                  else:
                      st.error("D600까지 키워도 조건을 만족하지 못합니다. 연결 위치·표고를 바꾸거나 가압이 필요합니다.")
                  fig = go.Figure(go.Bar(x=[f"D{d_}" for d_ in md["tbl"]["관경 (mm)"]],
                                         y=md["tbl"]["신규 절점 최소 압력 (m)"].clip(lower=-50),
                                         marker_color=np.where(md["tbl"]["신규 절점 최소 압력 (m)"] >= low_p, "#2171B5", "#D62728")))
                  fig.add_hline(y=low_p, line=dict(color="#D62728", dash="dash"), annotation_text=f"저압 기준 {low_p:g} m")
                  fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="신규 절점 최소 압력 (m)")
                  st.plotly_chart(fig, use_container_width=True)
    elif not inputs:
        st.info("위 표에 " + ("연결할 기존 절점 ID를 넣고" if is_add else "절점 ID를 넣고")
                + " [▶ 시나리오 실행]을 누르세요. 절점 ID는 🗺 관망도 메뉴에서 점 위에 마우스를 올리면 보입니다.")

elif page == PAGES[7]:   # ---------------- 수요 증가 분석 ----------------
    st.title("📈 수요 증가 분석: 어디부터 압력이 무너지나")
    c1, c2, c3 = st.columns(3)
    lo = c1.number_input("시작 배율", 0.5, 3.0, 1.0, 0.1)
    hi = c2.number_input("끝 배율", 0.6, 4.0, 2.0, 0.1)
    step = c3.number_input("간격", 0.05, 0.5, 0.1, 0.05)
    mults = [float(m) for m in np.round(np.arange(lo, hi + step / 2, step), 3)][:40]
    if st.button("▶ 분석 실행", type="primary"):
        prog, rows, mins = st.progress(0.0), [], {}
        for i, m in enumerate(mults):
            lr = run_model(model_wn, m, is_pdd, p_min, p_req, low_p, light=True)
            nm = lr["node_min"]
            mins[m] = nm
            rows.append({"수요 배율": m, "최소 압력 (m)": round(float(nm.min()), 2),
                         "음압 절점": int((nm < 0).sum()), f"저압 절점 (<{low_p:g} m)": int((nm < low_p).sum())})
            prog.progress((i + 1) / len(mults), text=f"{m:g}배")
        prog.empty()
        st.session_state["sweep_p"] = {"net": net_key, "tbl": pd.DataFrame(rows).set_index("수요 배율"),
                                       "mins": pd.DataFrame(mins)}
    sw = st.session_state.get("sweep_p")
    if sw and sw["net"] == net_key:
        tb = sw["tbl"]
        crit, start_low, new_low, sm = sweep_summary(sw["mins"], 0.0)
        first = tb.index[tb["음압 절점"] > 0]
        c = st.columns(3)
        c[0].metric("음압이 처음 생기는 배율", f"{first[0]:g}배" if len(first) else f"{sm[-1]:g}배 초과")
        c[1].metric(f"{sm[-1]:g}배 음압 절점", f"{int(tb['음압 절점'].iloc[-1]):,}개")
        c[2].metric(f"{sm[-1]:g}배 최소 압력", f"{tb['최소 압력 (m)'].iloc[-1]} m")
        tg, tm = st.tabs(["📈 배율별 그래프", "🗺 취약 지점 지도"])
        with tg:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(x=tb.index, y=tb["음압 절점"], name="음압 절점 수", marker_color="#F4A259"), secondary_y=True)
            fig.add_trace(go.Scatter(x=tb.index, y=tb["최소 압력 (m)"], name="최소 압력", mode="lines+markers",
                                     line=dict(color="#D62728", width=3)), secondary_y=False)
            fig.add_hline(y=0, line=dict(color="#888", dash="dot"))
            fig.update_layout(height=470, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
            fig.update_xaxes(title_text="수요 배율")
            fig.update_yaxes(title_text="최소 압력 (m)", secondary_y=False)
            fig.update_yaxes(title_text="음압 절점 수", secondary_y=True, rangemode="tozero")
            st.plotly_chart(fig, use_container_width=True)
        with tm:
            cv = crit.dropna()
            never = list(crit.index[crit.isna()])
            net_map(cv, "음압 시작 배율", sm[0], sm[-1], "RdYlBu",
                    marks=[(never, f"{sm[-1]:g}배까지 음압 없음", "#C8CDD5", "circle", 5)])
            st.caption("빨간색일수록 수요가 조금만 늘어도 음압이 생기는 취약 지점입니다.")
