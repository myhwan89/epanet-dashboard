"""
EPANET 계산 엔진 연계 모듈 (WNTR → EPANET 2.2)
- 관망 읽기, 모의 조건 적용(수요 배율·DDA/PDD·수요 변경·신규 절점/관로·관로 차단·수위 패턴),
  EPANET 실행, 결과 정리(KPI·시계열), 변경 전후 비교, 제수밸브 구간 분석, 기준 모델 진단·보정
- 화면(Streamlit) 코드는 app.py(분석용), present.py(발표용)에 있고, 이 모듈의 함수를 불러 씁니다.
"""
import copy
import io
import os
import tempfile
import time

import numpy as np
import pandas as pd
import streamlit as st
import wntr

def decode_inp(raw: bytes) -> str:
    """INP 파일 글자 인코딩 처리 (국내 관망은 한글 주석 때문에 cp949인 경우가 많음)"""
    for enc in ("utf-8-sig", "cp949", "euc-kr", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


@st.cache_resource(show_spinner=False)
def load_network(raw: bytes, name: str):
    """INP를 읽어 관망 모델 생성. 같은 파일은 한 번만 읽고 재사용(캐싱)."""
    t0 = time.perf_counter()
    tmpdir = tempfile.mkdtemp(prefix="epanet_")
    path = os.path.join(tmpdir, "network.inp")
    with open(path, "w", encoding="utf-8") as f:
        f.write(decode_inp(raw))
    wn = wntr.network.WaterNetworkModel(path)
    if wn.num_nodes < 2:
        raise ValueError("INP 파일이 비어 있거나 절점이 없습니다. 파일을 다시 만들어 주세요.")
    load_sec = time.perf_counter() - t0
    return wn, load_sec


def _read_csv_any(raw):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(raw), encoding="latin-1", dtype=str)


DEFAULT_DIURNAL = [0.55, 0.50, 0.48, 0.48, 0.52, 0.70, 1.05, 1.40, 1.45, 1.25, 1.10, 1.05,
                   1.10, 1.05, 0.98, 0.95, 1.00, 1.15, 1.35, 1.40, 1.30, 1.10, 0.85, 0.68]


def _undirected_length_graph(wn):
    import networkx as nx
    G = nx.Graph()
    for lid, l in wn.links():
        w = float(getattr(l, "length", 0.0) or 1.0)
        u, v = l.start_node_name, l.end_node_name
        if G.has_edge(u, v):
            G[u][v]["w"] = min(G[u][v]["w"], w)
            G[u][v]["ids"].append(lid)
        else:
            G.add_edge(u, v, w=w, ids=[lid])
    return G


def assign_pump_tanks(wn):
    """펌프마다 '토출 쪽에서 가장 가까운 배수지(Tank)'를 찾음. 흡입 쪽 배수지는 제외."""
    import networkx as nx
    G = _undirected_length_graph(wn)
    tanks = set(wn.tank_name_list)
    out = {}
    for pid, pump in wn.pumps():
        s, e = pump.start_node_name, pump.end_node_name
        if not G.has_edge(s, e):
            continue
        data = G[s][e]
        G.remove_edge(s, e)          # 펌프 자신을 빼고 양쪽에서 거리 계산
        try:
            d_end = nx.single_source_dijkstra_path_length(G, e, weight="w")
            d_start = nx.single_source_dijkstra_path_length(G, s, weight="w")
        finally:
            G.add_edge(s, e, **data)
        cands = [(d_end[t], t) for t in tanks if t in d_end and (t not in d_start or d_end[t] < d_start[t])]
        if cands:
            out[pid] = min(cands)
    return out


def has_demand_patterns(wn):
    """INP에 수요 패턴이 들어 있는지 (기본 패턴 또는 절점별 패턴)"""
    if wn.options.hydraulic.pattern and wn.options.hydraulic.pattern in wn.pattern_name_list:
        return True
    for _, j in wn.junctions():
        for d in j.demand_timeseries_list:
            if d.pattern_name:
                return True
    return False


@st.cache_resource(show_spinner="시간모의 모델로 변환하는 중...")
def make_eps(_wn, key, dur_h, step_min, pattern, apply_all, add_ctrl, lo_pct, hi_pct, keep_orig=False):
    """keep_orig=True: 기간·간격만 바꾸고 원본 수요 패턴·펌프 제어는 그대로 (공개 KY 관망 등)"""
    from wntr.network.controls import Control, ControlAction, ValueCondition
    wn = copy.deepcopy(_wn)
    t = wn.options.time
    t.duration = int(dur_h * 3600)
    t.hydraulic_timestep = int(step_min * 60)
    t.report_timestep = int(step_min * 60)
    t.pattern_timestep = t.pattern_timestep or 3600
    t.pattern_start = 0
    t.report_start = 0
    if keep_orig:
        return wn, 0, pd.DataFrame()

    pname = "EPS_DIURNAL"
    if pname in wn.pattern_name_list:
        wn.remove_pattern(pname)
    wn.add_pattern(pname, [float(x) for x in pattern])
    n_pat = 0
    for jn, j in wn.junctions():
        dl = j.demand_timeseries_list
        items = [(d.base_value, d.pattern_name, d.category) for d in dl]
        if not items:
            continue
        if apply_all or all(p is None for _, p, _ in items):
            dl.clear()
            for b, _, c in items:
                j.add_demand(b, pname, c)
            n_pat += 1
    wn.options.hydraulic.pattern = pname      # 패턴이 없는 나머지 수요의 기본 패턴

    rows = []
    if add_ctrl and wn.num_tanks and wn.num_pumps:
        has_ctrl = set()
        for _, ctrl in wn.controls():
            try:
                for a in ctrl.actions():
                    has_ctrl.add(getattr(a.target()[0], "name", None))
            except Exception:
                pass
        for pid, (dist, tid) in assign_pump_tanks(wn).items():
            if pid in has_ctrl:
                rows.append({"펌프": pid, "대상 배수지": tid, "거리 (km)": round(dist / 1000, 2),
                             "가동 수위 (m)": None, "정지 수위 (m)": None, "비고": "기존 규칙 유지"})
                continue
            tank, pump = wn.get_node(tid), wn.get_link(pid)
            span = tank.max_level - tank.min_level
            lo = tank.min_level + span * lo_pct / 100
            hi = tank.min_level + span * hi_pct / 100
            wn.add_control(f"AUTO_ON_{pid}", Control(
                ValueCondition(tank, "level", "<", lo), ControlAction(pump, "status", wntr.network.LinkStatus.Opened)))
            wn.add_control(f"AUTO_OFF_{pid}", Control(
                ValueCondition(tank, "level", ">", hi), ControlAction(pump, "status", wntr.network.LinkStatus.Closed)))
            rows.append({"펌프": pid, "대상 배수지": tid, "거리 (km)": round(dist / 1000, 2),
                         "가동 수위 (m)": round(lo, 2), "정지 수위 (m)": round(hi, 2), "비고": "자동 규칙 추가"})
        for pid in wn.pump_name_list:
            if pid not in {r_["펌프"] for r_ in rows}:
                rows.append({"펌프": pid, "대상 배수지": None, "거리 (km)": None,
                             "가동 수위 (m)": None, "정지 수위 (m)": None, "비고": "토출 쪽 배수지 없음 → 초기 상태 유지"})
    return wn, n_pat, pd.DataFrame(rows)


def parse_time_hours(col):
    """시간 열 → 시간(h) 숫자. '7', '7.5', '07:30', '2026-11-01 07:00' 모두 허용"""
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().mean() > 0.9:
        return num.to_numpy(float)
    td = pd.to_timedelta(col.astype(str).str.strip().where(col.astype(str).str.count(":") != 1,
                                                            col.astype(str).str.strip() + ":00"),
                         errors="coerce")
    if td.notna().mean() > 0.9:
        return (td.dt.total_seconds() / 3600).to_numpy(float)
    dt = pd.to_datetime(col, errors="coerce")
    if dt.notna().mean() > 0.9:
        return ((dt - dt.min()).dt.total_seconds() / 3600).to_numpy(float)
    raise ValueError("첫 번째 열(시간)을 읽지 못했습니다. 0~23 같은 숫자나 07:00 형식으로 넣어주세요.")


def _find_col(df, names):
    low = {c.strip().lower().replace(" ", ""): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None


@st.cache_resource(show_spinner="제수밸브 위치를 관망에 매칭하는 중...")
def build_valve_layer(_wn, key, src, raw, nk, snap_tol=20.0):
    """밸브 레이어(link, node) 생성. 반환: (layer DataFrame, 메시지 목록)"""
    msgs = []
    if src == "virtual":
        layer = wntr.network.layer.generate_valve_layer(_wn, placement_type="strategic", n=nk, seed=0)
        layer = layer.copy()
        layer.index = [f"V{i + 1}" for i in range(len(layer))]
        msgs.append(f"가상 밸브 {len(layer):,}개 배치 (실제 위치가 아님)")
        return layer[["link", "node"]], msgs

    df = _read_csv_any(raw)
    id_col = _find_col(df, ["id", "밸브id", "밸브", "valve", "valveid", "관리번호"])
    link_col = _find_col(df, ["link", "pipe", "관로", "관로id", "pipeid", "linkid"])
    node_col = _find_col(df, ["node", "절점", "절점id", "nodeid", "junction"])
    x_col = _find_col(df, ["x", "xcoord", "x좌표", "lon"])
    y_col = _find_col(df, ["y", "ycoord", "y좌표", "lat"])
    ids = df[id_col].astype(str).str.strip() if id_col else pd.Series([f"V{i + 1}" for i in range(len(df))])

    rows = []
    if link_col and node_col:
        for vid, l, n in zip(ids, df[link_col].astype(str).str.strip(), df[node_col].astype(str).str.strip()):
            if l in _wn.link_name_list:
                link = _wn.get_link(l)
                if n in (link.start_node_name, link.end_node_name):
                    rows.append((vid, l, n, 0.0))
        msgs.append(f"관로·절점 ID로 {len(rows):,}/{len(df):,}개 매칭")
    elif x_col and y_col:
        from scipy.spatial import cKDTree
        P = np.column_stack([pd.to_numeric(df[x_col], errors="coerce"), pd.to_numeric(df[y_col], errors="coerce")])
        names = list(_wn.link_name_list)
        S = np.array([_wn.get_node(_wn.get_link(l).start_node_name).coordinates for l in names], float)
        E = np.array([_wn.get_node(_wn.get_link(l).end_node_name).coordinates for l in names], float)
        tree = cKDTree((S + E) / 2)
        k = min(20, len(names))
        for vid, p in zip(ids, P):
            if np.isnan(p).any():
                continue
            _, cand = tree.query(p, k=k)
            cand = np.atleast_1d(cand)
            a, b = S[cand], E[cand]
            ab = b - a
            t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
            d = np.linalg.norm(a + ab * t[:, None] - p, axis=1)
            j = int(np.argmin(d))
            if d[j] > snap_tol:
                continue
            l = names[cand[j]]
            link = _wn.get_link(l)
            n = link.start_node_name if t[j] < 0.5 else link.end_node_name
            rows.append((vid, l, n, round(float(d[j]), 1)))
        msgs.append(f"좌표로 {len(rows):,}/{len(df):,}개 매칭 (관로에서 {snap_tol:g} m 이내만)")
    else:
        raise ValueError("CSV에서 [관로ID, 절점ID] 또는 [X, Y] 열을 찾지 못했습니다. 열 이름을 확인하세요.")

    layer = pd.DataFrame(rows, columns=["id", "link", "node", "매칭 거리 (m)"]).drop_duplicates(["link", "node"])
    return layer.set_index("id"), msgs


@st.cache_resource(show_spinner="제수밸브 구간을 나누는 중...")
def valve_segments(_wn, _layer, key):
    try:
        G = wntr.network.to_graph(_wn)
    except Exception:
        G = _wn.to_graph()
    node_seg, link_seg, seg_size = wntr.metrics.valve_segments(G, _layer[["link", "node"]])
    return node_seg, link_seg


def isolation_plan(layer, node_seg, link_seg, break_ids):
    """파손 관로가 속한 구간 → 잠글 밸브(구간 경계 밸브)와 구간 내 관로·절점"""
    segs = set(link_seg.reindex(break_ids).dropna())
    seg_links = list(link_seg.index[link_seg.isin(segs)])
    seg_nodes = list(node_seg.index[node_seg.isin(segs)])
    in_l = link_seg.reindex(layer["link"]).isin(segs).to_numpy()
    in_n = node_seg.reindex(layer["node"]).isin(segs).to_numpy()
    valves = layer[in_l ^ in_n].copy()
    valves.index.name = "밸브"
    valves = valves.rename(columns={"link": "설치 관로", "node": "인접 절점"})
    return seg_links, seg_nodes, valves


def apply_reservoir_patterns(wn, res_patterns):
    """수원(Reservoir)에 시간별 수두 패턴 적용.
    res_patterns: {수원 ID: (시간[h] 배열, 수두[EL. m] 배열)}
    EPANET 수원 수두 = 기준 수두 × 패턴 배수 이므로, 기준 수두를 평균값으로 두고 배수를 계산한다."""
    if not res_patterns:
        return
    step = wn.options.time.pattern_timestep or 3600
    dur = max(wn.options.time.duration, step)
    t = np.arange(0, dur + 1, step) / 3600.0                      # 패턴 시각 (h)
    for rid, (hrs, heads) in res_patterns.items():
        hrs, heads = np.asarray(hrs, float), np.asarray(heads, float)
        order = np.argsort(hrs)
        hrs, heads = hrs[order], heads[order]
        tq = np.mod(t, 24.0) if hrs.max() <= 24 else t           # 하루 자료면 매일 반복
        h = np.interp(tq, hrs, heads)
        base = float(np.mean(h)) or 1.0
        pname = f"RESHEAD_{rid}"
        if pname in wn.pattern_name_list:
            wn.remove_pattern(pname)
        wn.add_pattern(pname, list(h / base))
        res = wn.get_node(rid)
        res.base_head = base
        res.head_pattern_name = pname


def _coord_scale(wn, n=300):
    """좌표 단위 / 관 길이(m) 비율 추정 → 신규 절점을 관 길이에 맞는 거리에 배치"""
    ratios = []
    for i, (_, l) in enumerate(wn.pipes()):
        if i >= n:
            break
        a = np.array(wn.get_node(l.start_node_name).coordinates, float)
        b = np.array(wn.get_node(l.end_node_name).coordinates, float)
        d = np.linalg.norm(a - b)
        if l.length > 0 and d > 0:
            ratios.append(d / l.length)
    return float(np.median(ratios)) if ratios else 1.0


def _demand_pattern_of(wn, node_id):
    j = wn.get_node(node_id)
    for d in getattr(j, "demand_timeseries_list", []):
        if d.pattern_name:
            return d.pattern_name
    return wn.options.hydraulic.pattern if wn.options.hydraulic.pattern in wn.pattern_name_list else None


def apply_node_changes(wn, changes):
    """절점 수요 변경. changes: [{'절점','방식','값'}]  방식: 배율 / 추가 (m³/h) / 설정 (m³/h)
    m³/h 값은 '기본 수요'(패턴 적용 전)이며, 절점의 기존 수요 패턴을 그대로 따른다."""
    for ch in changes or []:
        j = wn.get_node(ch["절점"])
        dl = j.demand_timeseries_list
        v = float(ch["값"])
        base = sum(d.base_value for d in dl)
        if ch["방식"] == "배율":
            for d in dl:
                d.base_value *= v
        elif ch["방식"] == "추가 (m³/h)":
            j.add_demand(v / 3600, _demand_pattern_of(wn, ch["절점"]))
        elif ch["방식"] == "설정 (m³/h)":
            if base > 0:
                for d in dl:
                    d.base_value *= (v / 3600) / base
            else:
                j.add_demand(v / 3600, _demand_pattern_of(wn, ch["절점"]))


def apply_additions(wn, adds):
    """신규 절점·관로 추가. adds: [{'신규 절점','연결 절점','표고 (m)','기본 수요 (m³/h)','관 길이 (m)','관경 (mm)','조도 C'}]
    반환: {신규 절점: {'conn', 'pipe', 'xy'}}"""
    out = {}
    if not adds:
        return out
    scale = _coord_scale(wn)
    for i, a in enumerate(adds):
        new, conn = str(a["신규 절점"]).strip(), str(a["연결 절점"]).strip()
        cn = wn.get_node(conn)
        elev = a.get("표고 (m)")
        if elev is None or (isinstance(elev, float) and np.isnan(elev)):
            elev = getattr(cn, "elevation", 0.0)
        L = float(a["관 길이 (m)"])
        ang = np.deg2rad(35 + 70 * i)
        x0, y0 = cn.coordinates
        xy = (x0 + L * scale * np.cos(ang), y0 + L * scale * np.sin(ang))
        q = float(a.get("기본 수요 (m³/h)") or 0.0) / 3600
        wn.add_junction(new, base_demand=q, demand_pattern=_demand_pattern_of(wn, conn) if q > 0 else None,
                        elevation=float(elev), coordinates=xy)
        pid = str(a.get("신규 관로") or f"{new}-P").strip()
        wn.add_pipe(pid, conn, new, length=L, diameter=float(a["관경 (mm)"]) / 1000,
                    roughness=float(a.get("조도 C") or 130.0))
        out[new] = {"conn": conn, "pipe": pid, "xy": xy, "conn_xy": (x0, y0)}
    return out


def _p_state(x, low_p):
    return np.where(x < 0, "음압", np.where(x < low_p, "저압", "정상"))


def compare_results(base_r, r, low_p):
    """같은 조건의 변경 전(base_r)과 변경 후(r)를 절점별 기간 중 최소 압력으로 비교"""
    b, k = base_r["node_min"], r["node_min"]
    idx = k.index.union(b.index)
    df = pd.DataFrame({"변경 전 최소 압력 (m)": b.reindex(idx), "변경 후 최소 압력 (m)": k.reindex(idx)})
    df["변화 (m)"] = df["변경 후 최소 압력 (m)"] - df["변경 전 최소 압력 (m)"]
    df["변경 전"] = np.where(df["변경 전 최소 압력 (m)"].isna(), "신규",
                          _p_state(df["변경 전 최소 압력 (m)"].fillna(999), low_p))
    df["변경 후"] = np.where(df["변경 후 최소 압력 (m)"].isna(), "제외",
                          _p_state(df["변경 후 최소 압력 (m)"].fillna(999), low_p))
    if base_r.get("supply") is not None and r.get("supply") is not None and base_r["kpi"]["해석"] == "PDD":
        df["변경 전 공급률 (%)"] = (base_r["supply"]["ratio"] * 100).reindex(idx).round(1)
        df["변경 후 공급률 (%)"] = (r["supply"]["ratio"] * 100).reindex(idx).round(1)
    new_neg = (df["변경 후"] == "음압") & (df["변경 전"] != "음압")
    new_low = (df["변경 후"] == "저압") & (df["변경 전"] == "정상")
    added = df["변경 전"] == "신규"
    changed = new_neg | new_low | added | (df["변화 (m)"].abs() >= 0.5)
    out = df[changed].copy()
    out["판정"] = np.where(added[changed], "신규 절점",
                         np.where(new_neg[changed], "새 음압", np.where(new_low[changed], "새 저압", "압력 변화")))
    out = out.sort_values(["변화 (m)"], na_position="first").round(2)
    out.index.name = "절점"
    kpi = {"새 음압 절점 수": int(new_neg.sum()), "새 저압 절점 수": int(new_low.sum()),
           "최대 압력 저하 (m)": round(float(df["변화 (m)"].min()), 2) if df["변화 (m)"].notna().any() else 0.0,
           "압력 변화 절점 수 (≥0.5 m)": int((df["변화 (m)"].abs() >= 0.5).sum())}
    if added.any():
        kpi["신규 절점 최소 압력 (m)"] = round(float(df.loc[added, "변경 후 최소 압력 (m)"].min()), 2)
    return {"table": out, "delta": df["변화 (m)"].dropna(), "kpi": kpi,
            "base_neg": int((df["변경 전 최소 압력 (m)"] < 0).sum())}


def run_model(base_wn, mult, is_pdd, p_min, p_req, low_p, closed=(), res_patterns=None, light=False,
              node_changes=None, additions=None):
    """light=True: 스윕 분석용. 절점별 최소압력과 KPI만 남기고 큰 시계열은 버림."""
    t0 = time.perf_counter()
    wn = copy.deepcopy(base_wn)
    wn.options.hydraulic.demand_multiplier = mult
    apply_reservoir_patterns(wn, res_patterns)
    apply_node_changes(wn, node_changes)
    added = apply_additions(wn, additions)
    # 관로·펌프·밸브 차단 (차단된 링크를 다시 여는 제어 규칙도 제거)
    closed_set = set(closed)
    for lid in closed:
        wn.get_link(lid).initial_status = wntr.network.LinkStatus.Closed
    if closed_set:
        for cname, ctrl in list(wn.controls()):
            try:
                if any(getattr(a.target()[0], "name", None) in closed_set for a in ctrl.actions()):
                    wn.remove_control(cname)
            except Exception:
                pass
    if is_pdd:
        wn.options.hydraulic.demand_model = "PDD"
        wn.options.hydraulic.minimum_pressure = p_min
        wn.options.hydraulic.required_pressure = p_req
        wn.options.hydraulic.pressure_exponent = 0.5
    else:
        wn.options.hydraulic.demand_model = "DDA"
    t1 = time.perf_counter()

    tmpdir = tempfile.mkdtemp(prefix="epanet_run_")
    results = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=os.path.join(tmpdir, "run"))
    t2 = time.perf_counter()

    # --- 결과 정리 ---
    to_h = lambda df: df.set_axis(df.index / 3600, axis=0).rename_axis("시간 (h)")
    pressure = results.node["pressure"]
    jp = to_h(pressure[wn.junction_name_list]).astype("float32")
    tp = to_h(pressure[wn.tank_name_list]) if wn.num_tanks else pd.DataFrame()
    rh = to_h(results.node["head"][wn.reservoir_name_list]) if wn.num_reservoirs else pd.DataFrame()
    vel = results.link["velocity"][wn.pipe_name_list].abs()

    # 실제 수요 절점(기본 수요 > 0)만 대상으로 압력 KPI 계산
    dem_nodes = [n for n in wn.junction_name_list
                 if sum(d.base_value for d in wn.get_node(n).demand_timeseries_list) > 0]
    if not dem_nodes:
        dem_nodes = wn.junction_name_list
    jp_dem = jp[dem_nodes]
    node_min = jp_dem.min()

    kpi = {
        "시나리오": None,
        "해석": "PDD" if is_pdd else "DDA",
        "수요량 배율": mult,
        "최소 압력 (m)": round(float(node_min.min()), 2),
        "최소 압력 절점": str(node_min.idxmin()),
        f"저압 절점 수 (<{low_p:g} m)": int((node_min < low_p).sum()),
        "음압 절점 수": int((node_min < 0).sum()),
        "최대 유속 (m/s)": round(float(vel.max().max()), 2),
    }

    # 시간별 총 공급량과 최저압 → 첨두 KPI
    dem = results.node["demand"][wn.junction_name_list]
    demand_total = to_h(dem.clip(lower=0).sum(axis=1).to_frame("q"))["q"] * 3600     # m³/h
    min_p_t = jp_dem.min(axis=1)
    if len(demand_total):
        kpi["첨두 공급량 (m³/h)"] = round(float(demand_total.max()), 1)
        kpi["첨두 공급 시각 (h)"] = float(demand_total.idxmax())
        kpi["평균 공급량 (m³/h)"] = round(float(demand_total.mean()), 1)
        kpi["최저압 발생 시각 (h)"] = float(min_p_t.idxmin())

    # 수요 충족률 (실제 공급량 / 필요 수요량)
    supply = None
    try:
        actual = results.node["demand"][wn.junction_name_list].clip(lower=0)
        expected = wntr.metrics.expected_demand(
            wn, timestep=wn.options.time.report_timestep)[wn.junction_name_list]
        common = actual.index.intersection(expected.index)
        if len(common) > 0 and expected.loc[common].values.sum() > 0:
            kpi["수요 충족률 (%)"] = round(
                float(actual.loc[common].values.sum() / expected.loc[common].values.sum() * 100), 1)
            act_mean = actual.loc[common].mean()          # 절점별 평균 공급량 (m³/s)
            exp_mean = expected.loc[common].mean()        # 절점별 평균 필요 수요량 (m³/s)
            supply = pd.DataFrame({"act": act_mean, "exp": exp_mean}).loc[dem_nodes]
            supply["ratio"] = (supply["act"] / supply["exp"].replace(0, np.nan)).clip(upper=1.0)
    except Exception:
        supply = None

    if wn.num_tanks:
        kpi["탱크 최저 수심 (m)"] = round(float(tp.min().min()), 2)
        kpi["탱크 최고 수심 (m)"] = round(float(tp.max().max()), 2)

    kpi["실행 시간 (s)"] = round(t2 - t1, 1)
    timing = {"모델 복사·설정": t1 - t0, "EPANET 계산": t2 - t1, "결과 정리": time.perf_counter() - t2}

    out = {"kpi": kpi, "node_min": node_min, "timing": timing, "supply": supply, "closed": list(closed),
           "added": added, "node_changes": list(node_changes or [])}
    if light:
        return out
    links_all = wn.link_name_list
    out.update({"junction_p": jp_dem, "tank_p": tp, "res_head": rh,
                "node_head": to_h(results.node["head"][dem_nodes]).astype("float32"),
                "node_demand": (to_h(dem[dem_nodes].clip(lower=0)) * 3600).astype("float32"),
                "link_flow": (to_h(results.link["flowrate"][links_all]) * 3600).astype("float32"),
                "link_vel": to_h(results.link["velocity"][links_all].abs()).astype("float32"),
                "demand_total": demand_total, "min_p_t": min_p_t,
                "res_pattern": sorted(res_patterns) if res_patterns else []})
    return out


def disconnected_nodes(wn, closed, nodes):
    """차단 후 어떤 수원·배수지와도 연결되지 않는 절점 (관망 연결성 분석)"""
    import networkx as nx
    try:
        G = wntr.network.to_graph(wn)
    except Exception:
        G = wn.to_graph()
    G = nx.MultiGraph(G.to_undirected())
    for lid in closed:
        link = wn.get_link(lid)
        for u, v in [(link.start_node_name, link.end_node_name), (link.end_node_name, link.start_node_name)]:
            if G.has_edge(u, v, key=lid):
                G.remove_edge(u, v, key=lid)
                break
    reach = set()
    for s in list(wn.reservoir_name_list) + list(wn.tank_name_list):
        if s in G and s not in reach:
            reach |= nx.node_connected_component(G, s)
    return set(n for n in nodes if n not in reach)


def break_impact(base_wn, base_r, brk_r, outage_pct):
    """평상시 vs 차단 시 절점별 공급률 비교 → 단수 / 공급 감소 절점 판정"""
    b, k = base_r["supply"], brk_r["supply"]
    if b is None or k is None:
        return None, {}
    thr = outage_pct / 100
    df = pd.DataFrame({
        "기본 수요 (m³/d)": (b["exp"] * 86400).round(2),
        "평상시 공급률 (%)": (b["ratio"] * 100).round(1),
        "차단 시 공급률 (%)": (k["ratio"] * 100).round(1),
    })
    df["감소 (%p)"] = (df["평상시 공급률 (%)"] - df["차단 시 공급률 (%)"]).round(1)
    disc = disconnected_nodes(base_wn, brk_r["closed"], df.index)
    df["연결 끊김"] = df.index.isin(disc)
    outage = (df["차단 시 공급률 (%)"] <= outage_pct) & (df["평상시 공급률 (%)"] > outage_pct) | df["연결 끊김"]
    reduced = ~outage & (df["감소 (%p)"] >= 5)
    df["상태"] = np.where(outage, "단수", np.where(reduced, "공급 감소", "영향 없음"))
    aff = df[df["상태"] != "영향 없음"].sort_values(["상태", "차단 시 공급률 (%)"], ascending=[False, True])
    aff.index.name = "절점"
    lost = float(((b["act"] - k["act"]).clip(lower=0) * 86400).sum())
    kpi = {
        "파손 관로": ", ".join(brk_r.get("break") or brk_r["closed"]),
        "차단 관로 수": len(brk_r["closed"]),
        "단수 절점 수": int(outage.sum()),
        "공급 감소 절점 수": int(reduced.sum()),
        "단수 지역 수요량 (m³/d)": round(float(df.loc[outage, "기본 수요 (m³/d)"].sum()), 1),
        "공급 감소량 (m³/d)": round(lost, 1),
    }
    return aff, kpi


@st.cache_resource(show_spinner="관망도 좌표를 정리하는 중...")
def network_geometry(_wn, key):
    """관로 선(꺾인점 포함)과 절점 좌표를 한 번만 정리해서 재사용. 좌표계 종류와 무관하게 동작."""
    coords = pd.DataFrame.from_dict(
        {n: _wn.get_node(n).coordinates for n in _wn.node_name_list},
        orient="index", columns=["x", "y"]).astype(float)
    has_coords = len(coords.drop_duplicates()) > 1

    xs, ys = [], []
    for _, link in _wn.links():
        pts = [coords.loc[link.start_node_name].tolist()]
        pts += [list(v) for v in (getattr(link, "vertices", None) or [])]
        pts.append(coords.loc[link.end_node_name].tolist())
        for x, y in pts:
            xs.append(x)
            ys.append(y)
        xs.append(None)
        ys.append(None)

    ends = pd.DataFrame(
        [(name, l.start_node_name, l.end_node_name,
          f"{l.link_type} {name}" + (f" (D{l.diameter * 1000:.0f} mm)" if l.link_type == "Pipe" else ""))
         for name, l in _wn.links()],
        columns=["id", "s", "e", "label"]).set_index("id")
    return {"coords": coords, "has_coords": has_coords, "line_x": xs, "line_y": ys, "ends": ends,
            "tanks": list(_wn.tank_name_list), "reservoirs": list(_wn.reservoir_name_list)}


def impact_ids(r, state):
    imp = r.get("impact")
    if imp is None or imp.empty:
        return []
    return list(imp.index[imp["상태"] == state])


def _seg_xy(ids, geom, coords):
    xs, ys = [], []
    for i in ids:
        s_, e_ = geom["ends"].loc[i, ["s", "e"]]
        xs += [coords.loc[s_, "x"], coords.loc[e_, "x"], None]
        ys += [coords.loc[s_, "y"], coords.loc[e_, "y"], None]
    return xs, ys


def break_overlay_xy(r, geom, coords):
    """차단 구간(분홍)과 파손 관로(빨강) 선 좌표. 반환: [(xs, ys, 이름, 색, 굵기)]"""
    valid = geom["ends"].index
    brk = [i for i in (r.get("break") or []) if i in valid]
    seg = [i for i in r.get("closed", []) if i in valid and i not in brk]
    out = []
    if seg:
        out.append((*_seg_xy(seg, geom, coords), f"차단 구간 관로 {len(seg):,}개", "#E700E7", 5))
    if brk:
        out.append((*_seg_xy(brk, geom, coords), f"파손 관로 {len(brk)}개", "#FF0000", 8))
    return out


def valve_xy(r, geom, coords):
    """잠글 밸브 위치: 인접 절점에서 관로 방향으로 15% 들어간 지점"""
    iso = r.get("isolation")
    if not iso or iso["valves"].empty:
        return None
    v = iso["valves"]
    ends = geom["ends"].loc[v["설치 관로"]]
    other = np.where(ends["s"].to_numpy() == v["인접 절점"].to_numpy(), ends["e"], ends["s"])
    a = coords.loc[v["인접 절점"], ["x", "y"]].to_numpy()
    b = coords.loc[other, ["x", "y"]].to_numpy()
    p = a + 0.15 * (b - a)
    labels = [f"제수밸브 {i}<br>관로 {l} · 절점 {n} 쪽" for i, l, n in zip(v.index, v["설치 관로"], v["인접 절점"])]
    return p[:, 0], p[:, 1], labels


DEFAULT_EPSG = 5187   # 실제 관망 확인 결과 동부원점이 맞음 (2026-10-30)


CRS_OPTIONS = {
    5186: "EPSG:5186 · 중부원점 GRS80 (2010년 이후 표준, 가장 흔함)",
    5185: "EPSG:5185 · 서부원점 GRS80",
    5187: "EPSG:5187 · 동부원점 GRS80",
    5188: "EPSG:5188 · 동해원점 GRS80",
    5183: "EPSG:5183 · 동부원점 GRS80 (북쪽 가산값 500000)",
    5176: "EPSG:5176 · 동부원점 Bessel (구 좌표계)",
    5181: "EPSG:5181 · 중부원점 GRS80 (북쪽 가산값 500000)",
    5174: "EPSG:5174 · 중부원점 Bessel (구 좌표계)",
    5179: "EPSG:5179 · UTM-K (국가기본도 등)",
    4326: "EPSG:4326 · 경위도 (WGS84)",
}


def guess_crs(coords):
    """좌표 숫자 범위로 좌표계 추정 (정답 보장은 아님 → 화면에서 도로와 맞는지 확인)"""
    x, y = coords["x"].median(), coords["y"].median()
    if abs(x) <= 180 and abs(y) <= 90:
        return 4326
    if 600_000 < x < 1_500_000 and 1_200_000 < y < 2_300_000:
        return 5179
    return DEFAULT_EPSG


@st.cache_resource(show_spinner="좌표를 위경도로 변환하는 중...")
def to_lonlat(_geom, key, epsg):
    from pyproj import Transformer
    if epsg == 4326:
        lon, lat = _geom["coords"]["x"].to_numpy(), _geom["coords"]["y"].to_numpy()
        lx, ly = _geom["line_x"], _geom["line_y"]
    else:
        tf = Transformer.from_crs(epsg, 4326, always_xy=True)
        lon, lat = tf.transform(_geom["coords"]["x"].to_numpy(), _geom["coords"]["y"].to_numpy())
        import numpy as np
        lxa = np.array([np.nan if v is None else v for v in _geom["line_x"]], dtype=float)
        lya = np.array([np.nan if v is None else v for v in _geom["line_y"]], dtype=float)
        lxa, lya = tf.transform(lxa, lya)
        lx = [None if v != v else float(v) for v in lxa]
        ly = [None if v != v else float(v) for v in lya]
    ll = pd.DataFrame({"lon": lon, "lat": lat}, index=_geom["coords"].index)
    return ll, lx, ly


def sweep_summary(node_min_df, low_p):
    """절점×배율 최소압력 표 → 절점별 한계 배율, 시작부터 저압 여부, 배율별 신규 저압 절점 수"""
    nm = node_min_df.reindex(sorted(node_min_df.columns), axis=1)
    mults = [float(m) for m in nm.columns]
    below = nm.lt(low_p) & nm.notna()
    any_b = below.any(axis=1)
    crit = below.idxmax(axis=1).astype(float).where(any_b)
    start_low = below.iloc[:, 0]
    new_low = crit[~start_low].value_counts().reindex(mults, fill_value=0)
    return crit, start_low, new_low, mults


STD_DIAM_MM = [50, 75, 80, 100, 125, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800,
               900, 1000, 1100, 1200, 1350, 1500, 1650, 1800, 2000]


def _demand_nodes(wn):
    dn = [n for n in wn.junction_name_list
          if sum(d.base_value for d in wn.get_node(n).demand_timeseries_list) > 0]
    return dn or list(wn.junction_name_list)


def _sim_dda(wn, res_patterns):
    """진단용 기준 조건: 수요 1.0배, DDA"""
    w = copy.deepcopy(wn)
    w.options.hydraulic.demand_model = "DDA"
    w.options.hydraulic.demand_multiplier = 1.0
    apply_reservoir_patterns(w, res_patterns)
    res = wntr.sim.EpanetSimulator(w).run_sim(file_prefix=os.path.join(tempfile.mkdtemp(prefix="epanet_dg_"), "run"))
    return w, res


def _source_grade(wn, res):
    g = []
    if wn.num_reservoirs:
        g.append(float(res.node["head"][wn.reservoir_name_list].max().max()))
    for tid in wn.tank_name_list:
        t = wn.get_node(tid)
        g.append(t.elevation + t.max_level)
    return max(g) if g else float("inf")


def _reachable_at(wn, res, t):
    """시각 t에 열린 링크만으로 수원·배수지에서 닿는 절점 집합"""
    import networkx as nx
    st_ = res.link["status"].loc[t]
    G = nx.Graph()
    G.add_nodes_from(wn.node_name_list)
    for lid, l in wn.links():
        if st_.get(lid, 1) != 0:
            G.add_edge(l.start_node_name, l.end_node_name)
    reach = set()
    for s in list(wn.reservoir_name_list) + list(wn.tank_name_list):
        if s not in reach:
            reach |= nx.node_connected_component(G, s)
    return reach


def diagnose(wn, target, res_patterns):
    w, res = _sim_dda(wn, res_patterns)
    P = res.node["pressure"]
    dn = _demand_nodes(w)
    pm = P[dn]
    worst = pm.min()
    bad = worst[worst < target].sort_values()
    grade = _source_grade(w, res)
    times = list(pm.index)
    reach_cache, rows = {}, []
    for n in bad.index:
        s = pm[n]
        tw = s.idxmin()
        elev = w.get_node(n).elevation
        if elev >= grade - 0.01:
            cause = "고지대 (공급원보다 높음)"
        else:
            if tw not in reach_cache:
                reach_cache[tw] = _reachable_at(w, res, tw)
            if n not in reach_cache[tw]:
                cause = "고립 (펌프·밸브 차단)"
            elif len(times) > 3 and (s.loc[times[:2]] < target).any() and (s.loc[times[2:]] >= target).all():
                cause = "초기 조건 (배수지 초기 수위)"
            else:
                cause = "마찰손실 과다 (관경 부족)"
        rows.append({"절점": n, "최소 압력 (m)": round(float(s.min()), 2), "발생 시각 (h)": tw / 3600,
                     "기준 미달 시간 수": int((s < target).sum()), "표고 (m)": round(elev, 2),
                     "공급원 최고 수두 (m)": round(grade, 2), "원인": cause})
    summary = {"수요 절점 수": len(dn), "기준 미달 절점 수": len(bad),
               "음압 절점 수": int((worst < 0).sum()), "최소 압력 (m)": round(float(worst.min()), 2)}
    return pd.DataFrame(rows).set_index("절점") if rows else pd.DataFrame(), summary


def correct_model(wn, diag, target, res_patterns, init_level, pumps_open, high_zone, upsize, max_iter, prog=None):
    import networkx as nx
    w = copy.deepcopy(wn)
    log = []
    if init_level:
        for tid in w.tank_name_list:
            t = w.get_node(tid)
            new = t.min_level + 0.5 * (t.max_level - t.min_level)
            if abs(new - t.init_level) > 1e-6:
                log.append({"조치": "배수지 초기 수위 → 운영 범위 50%", "대상": tid,
                            "변경 전": round(t.init_level, 2), "변경 후": round(new, 2), "근거": "초기 조건 안정화"})
                t.init_level = new
    if pumps_open:
        for pid, p in w.pumps():
            if p.initial_status == wntr.network.LinkStatus.Closed:
                p.initial_status = wntr.network.LinkStatus.Opened
                log.append({"조치": "펌프 초기 상태 → 가동", "대상": pid, "변경 전": "정지", "변경 후": "가동",
                            "근거": "고립 구간 해소"})
    skip = set()
    if high_zone and not diag.empty:
        for n in diag.index[diag["원인"].str.startswith("고지대")]:
            j = w.get_node(n)
            q = sum(d.base_value for d in j.demand_timeseries_list)
            for d in j.demand_timeseries_list:
                d.base_value = 0.0
            skip.add(n)
            log.append({"조치": "고지대 수요 분리 (가압 구역)", "대상": n, "변경 전": f"{q * 86400:.2f} m³/d",
                        "변경 후": "0", "근거": "공급원 최고 수두보다 높아 자연유하 공급 불가"})
    if upsize:
        for it in range(int(max_iter)):
            w2, res = _sim_dda(w, res_patterns)
            pm = res.node["pressure"][_demand_nodes(w2)]
            worst = pm.min()
            bad = worst[(worst < target) & ~worst.index.isin(skip)]
            if bad.empty:
                break
            n = bad.idxmin()
            tw = pm[n].idxmin()
            Q, H = res.link["flowrate"].loc[tw], res.node["head"].loc[tw]
            D = nx.DiGraph()
            for lid, l in w.links():
                q = Q.get(lid, 0.0)
                if abs(q) < 1e-9:
                    continue
                u, v = (l.start_node_name, l.end_node_name) if q > 0 else (l.end_node_name, l.start_node_name)
                D.add_edge(u, v, lid=lid, w=float(getattr(l, "length", 1.0) or 1.0))
            for s in list(w.reservoir_name_list) + list(w.tank_name_list):
                if s in D:
                    D.add_edge("__SRC__", s, lid=None, w=0.0)
            try:
                path = nx.shortest_path(D, "__SRC__", n, weight="w")
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                skip.add(n)
                log.append({"조치": "보정 불가 (공급 경로 없음)", "대상": n, "변경 전": "", "변경 후": "",
                            "근거": "펌프 운전 규칙·밸브 상태 확인 필요"})
                continue
            best = None
            for a, b in zip(path[1:-1], path[2:]):
                lid = D[a][b]["lid"]
                l = w.get_link(lid)
                if l.link_type != "Pipe" or l.diameter * 1000 >= STD_DIAM_MM[-1]:
                    continue
                uh = abs(H[a] - H[b]) / max(l.length, 1.0) * 1000
                if best is None or uh > best[0]:
                    best = (uh, lid)
            if best is None:
                skip.add(n)
                log.append({"조치": "보정 불가 (키울 관로 없음)", "대상": n, "변경 전": "", "변경 후": "",
                            "근거": "경로상 관로가 이미 최대 관경"})
                continue
            l = w.get_link(best[1])
            d_old = l.diameter * 1000
            d_new = next(d for d in STD_DIAM_MM if d > d_old + 1)
            l.diameter = d_new / 1000
            log.append({"조치": "관경 상향", "대상": best[1], "변경 전": f"D{d_old:.0f}", "변경 후": f"D{d_new}",
                        "근거": f"절점 {n} 압력 {float(worst[n]):.1f} m · 단위손실 {best[0]:.1f} m/km"})
            if prog:
                prog.progress(min((it + 1) / max_iter, 1.0), text=f"관경 상향 {it + 1}회 · 남은 미달 절점 {len(bad)}개")
    return w, pd.DataFrame(log)


def inp_bytes(wn):
    """관망 모델 → INP 파일 내용. WNTR 버전에 따라 쓰기 함수 이름이 달라서 차례로 시도"""
    path = os.path.join(tempfile.mkdtemp(prefix="epanet_out_"), "out.inp")
    errors = []
    writers = [
        ("wntr.epanet.io.InpFile", lambda: wntr.epanet.io.InpFile().write(path, wn)),
        ("wntr.network.io.write_inp", lambda: wntr.network.io.write_inp(wn, path)),
        ("wn.write_inpfile", lambda: wn.write_inpfile(path)),
    ]
    for name, fn in writers:
        try:
            fn()
            if os.path.getsize(path) > 0:
                with open(path, "rb") as f:
                    return f.read()
            errors.append(f"{name}: 빈 파일")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError("INP 파일 쓰기 실패 → " + " / ".join(errors))


def find_min_diameter(model_wn, r, res_patterns, low_p, prog=None):
    adds = r.get("additions_input") or []
    a = r["run_args"]
    rows = []
    # 비교 기준: 신규 추가만 뺀 상태 (수요 변경·차단은 유지) → 신규 관로 때문에 생긴 음압만 판정
    ref = run_model(model_wn, a["mult"], a["is_pdd"], a["p_min"], a["p_req"], a["low_p"], closed=a["closed"],
                    res_patterns=res_patterns, light=True, node_changes=a["node_changes"])
    ref_neg = int((ref["node_min"] < 0).sum())
    cands = [d for d in STD_DIAM_MM if d <= 600]
    for i, d in enumerate(cands):
        trial = [dict(x, **{"관경 (mm)": float(d)}) for x in adds]
        rr = run_model(model_wn, a["mult"], a["is_pdd"], a["p_min"], a["p_req"], a["low_p"], closed=a["closed"],
                       res_patterns=res_patterns, light=True, node_changes=a["node_changes"], additions=trial)
        nm = rr["node_min"]
        new_ids = [x["신규 절점"] for x in adds if x["신규 절점"] in nm.index]
        rows.append({"관경 (mm)": d, "신규 절점 최소 압력 (m)": round(float(nm[new_ids].min()), 2) if new_ids else None,
                     "음압 절점 수": int((nm < 0).sum()), f"저압 절점 수 (<{low_p:g} m)": int((nm < low_p).sum())})
        if prog:
            prog.progress((i + 1) / len(cands), text=f"D{d} 계산 완료")
    tbl = pd.DataFrame(rows)
    ok = tbl[(tbl["음압 절점 수"] <= ref_neg) &
             (tbl["신규 절점 최소 압력 (m)"] >= low_p)]
    return tbl, (int(ok["관경 (mm)"].iloc[0]) if len(ok) else None)


__all__ = ['decode_inp', 'load_network', '_read_csv_any', 'DEFAULT_DIURNAL', '_undirected_length_graph', 'assign_pump_tanks', 'has_demand_patterns', 'make_eps', 'parse_time_hours', '_find_col', 'build_valve_layer', 'valve_segments', 'isolation_plan', 'apply_reservoir_patterns', '_coord_scale', '_demand_pattern_of', 'apply_node_changes', 'apply_additions', '_p_state', 'compare_results', 'run_model', 'disconnected_nodes', 'break_impact', 'network_geometry', 'impact_ids', '_seg_xy', 'break_overlay_xy', 'valve_xy', 'DEFAULT_EPSG', 'CRS_OPTIONS', 'guess_crs', 'to_lonlat', 'sweep_summary', 'STD_DIAM_MM', '_demand_nodes', '_sim_dda', '_source_grade', '_reachable_at', 'diagnose', 'correct_model', 'inp_bytes', 'find_min_diameter']
