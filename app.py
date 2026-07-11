"""SAM3 Auto-Label WebUI — 演示 / 标注 / 审阅回写。"""

from __future__ import annotations

import hashlib
import sys
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotator import Detection, ImageAnnotations, SAM3Annotator, load_classes
from src.exporter import draw_preview, export_yolo_dataset
from src.labelme_io import export_labelme_dataset, load_labelme_dir
from src.media_scan import prepare_images, scan_media_dir
from src.paths import pick_directory
from src.presets import ensure_demo_images, get_preset, preset_names

st.set_page_config(
    page_title="SAM3 Auto-Label",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEMO_DIR = ROOT / "data" / "demo"
DEFAULT_INPUT = ROOT / "data" / "input"
DEFAULT_FRAMES = ROOT / "data" / "frames"
DEFAULT_YOLO = ROOT / "data" / "yolo_dataset"
DEFAULT_LABELME = ROOT / "data" / "labelme_dataset"
DEFAULT_REVIEWED = ROOT / "data" / "yolo_dataset_reviewed"
# 每轮只标 1 张，停止按钮在下一张前即可生效
BATCH_SIZE = 1

_defaults = {
    "class_rows": get_preset("演示：街景多人多车"),
    "class_editor_nonce": 0,
    "last_stats": None,
    "prepared_images": [],
    "prepared_scan_summary": "",
    "prepared_fingerprint": "",
    "input_dir": str(DEFAULT_INPUT),
    "frames_dir": str(DEFAULT_FRAMES),
    "job": None,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        if k == "class_rows":
            st.session_state[k] = [dict(x) for x in v]
        elif isinstance(v, list):
            st.session_state[k] = list(v)
        else:
            st.session_state[k] = v


def _weight_ok(path: str) -> Path | None:
    p = Path(path)
    if not p.is_file():
        p = ROOT / path
    if p.is_file() and p.stat().st_size > 1_000_000:
        return p
    return None


@st.cache_resource(show_spinner="加载 SAM3（首次较慢）…")
def get_annotator(model: str, conf_v: float, iou_v: float, half_v: bool, device_v: str) -> SAM3Annotator:
    dev: str | int = int(device_v) if str(device_v).isdigit() else device_v
    return SAM3Annotator(model_path=model, conf=conf_v, iou=iou_v, half=half_v, device=dev)


def _show_previews(anns, max_n: int = 6):
    if not anns:
        return
    st.markdown("#### 标注预览")
    step = max(1, len(anns) // max_n)
    picked = anns[::step][:max_n]
    cols = st.columns(min(3, len(picked)))
    for i, ann in enumerate(picked):
        bgr = draw_preview(ann)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cnt = Counter(d.class_name for d in ann.detections)
        detail = ", ".join(f"{k}×{v}" for k, v in cnt.items()) or "无检出"
        cols[i % len(cols)].image(rgb, caption=f"{ann.image_path.name} · {detail}", width="stretch")


def _export(anns, classes, yolo_dir, labelme_dir, train_ratio, do_yolo, do_labelme, copy_images, skip_empty):
    outs = []
    if do_yolo:
        p = export_yolo_dataset(
            anns,
            classes,
            yolo_dir,
            train_ratio=float(train_ratio),
            val_ratio=1.0 - float(train_ratio),
            copy_images=copy_images,
            clear=True,
            skip_empty=skip_empty,
        )
        outs.append(("YOLO", str(p)))
    if do_labelme:
        p = export_labelme_dataset(
            anns,
            labelme_dir,
            classes=classes,
            copy_images=copy_images,
            clear=True,
            skip_empty=skip_empty,
        )
        outs.append(("Labelme", str(p)))
    return outs


def _path_row(label: str, state_key: str, default: str) -> Path:
    """单一真源：只用 session_state[state_key] 作为 text_input 的 key。"""
    if state_key not in st.session_state or not st.session_state[state_key]:
        st.session_state[state_key] = default
    c1, c2 = st.columns([4, 1])
    # 不要同时传 value= 与另一套 key
    c1.text_input(label, key=state_key)
    if c2.button("浏览…", key=f"browse_{state_key}", use_container_width=True):
        picked = pick_directory(f"选择：{label}")
        if picked:
            st.session_state[state_key] = picked
            st.rerun()
        else:
            st.caption("未能打开文件夹对话框（远程/无 GUI 请手动粘贴路径）")
    return Path(st.session_state[state_key])


def _prepare_fingerprint(input_dir: Path, frames_dir: Path, fps: float, max_frames: int) -> str:
    """输入目录内容指纹：路径列表 + mtime + 抽帧参数。"""
    parts: list[str] = [f"fps={fps}", f"max={max_frames}", f"frames={frames_dir.resolve()}"]
    if input_dir.is_dir():
        for p in sorted(input_dir.rglob("*")):
            if p.is_file():
                try:
                    parts.append(f"{p.relative_to(input_dir)}:{p.stat().st_mtime_ns}:{p.stat().st_size}")
                except OSError:
                    parts.append(str(p))
    raw = "|".join(parts)
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()


def _class_editor():
    st.markdown("**name** = YOLO 类名，**prompt** = SAM3 英文描述。可用预设一键填充。")
    c1, c2 = st.columns([2, 2])
    preset = c1.selectbox("加载预设", preset_names(), index=0, key="preset_select")
    if c2.button("应用预设", use_container_width=True):
        st.session_state.class_rows = get_preset(preset)
        st.session_state.class_editor_nonce += 1
        st.rerun()

    df = pd.DataFrame(st.session_state.class_rows)
    if df.empty or "name" not in df.columns:
        df = pd.DataFrame([{"name": "person", "prompt": "a person"}])

    edited = st.data_editor(
        df,
        num_rows="dynamic",
        width="stretch",
        column_config={
            "name": st.column_config.TextColumn("类名 name", required=True, width="medium"),
            "prompt": st.column_config.TextColumn("自然语言 prompt", required=True, width="large"),
        },
        key=f"class_editor_{st.session_state.class_editor_nonce}",
    )
    rows = []
    seen = set()
    for _, r in edited.iterrows():
        name = str(r.get("name", "")).strip()
        prompt = str(r.get("prompt", "")).strip()
        if not name:
            continue
        if name in seen:
            st.warning(f"重复类名已跳过：{name}")
            continue
        seen.add(name)
        rows.append({"name": name, "prompt": prompt or name})
    if not rows:
        rows = [{"name": "person", "prompt": "a person"}]
    st.session_state.class_rows = rows
    st.caption(f"当前 **{len(rows)}** 类：" + " · ".join(r["name"] for r in rows))
    return rows


def _start_job(kind: str, paths: list[Path], classes_rows: list[dict], export: bool):
    st.session_state.job = {
        "kind": kind,
        "paths": [str(p) for p in paths],
        "idx": 0,
        "anns": [],
        "classes": classes_rows,
        "export": export,
        "cancel": False,
    }


def _process_job(model_path, conf, iou, half, device, yolo_dir, labelme_dir, train_ratio, do_yolo, do_labelme, copy_images, skip_empty):
    job = st.session_state.job
    if not job:
        return

    if job.get("kind") == "demo":
        yolo_dir = str(ROOT / "data" / "demo_yolo")
        labelme_dir = str(ROOT / "data" / "demo_labelme")

    total = len(job["paths"])
    c1, c2, c3 = st.columns([3, 1, 1])
    c1.info(f"任务进行中：{job['idx']}/{total}（每张处理后可停止）")
    if c2.button("停止任务", type="secondary", use_container_width=True, key="btn_cancel_job"):
        job["cancel"] = True
        st.session_state.job = job
        st.rerun()
    if c3.button("清除任务", use_container_width=True, key="btn_clear_job"):
        st.session_state.job = None
        st.rerun()

    if job["cancel"]:
        st.warning(f"已停止。已完成 {job['idx']}/{total} 张（未导出）。")
        st.session_state.job = None
        return

    classes = load_classes(job["classes"])
    annotator = get_annotator(model_path, conf, iou, half, device)
    paths = [Path(p) for p in job["paths"]]
    start = job["idx"]
    end = min(start + BATCH_SIZE, total)

    bar = st.progress(start / max(total, 1), text=f"标注 {start}/{total}")
    for i in range(start, end):
        ann = annotator.annotate_image(paths[i], classes, conf=conf)
        job["anns"].append(
            {
                "path": str(ann.image_path),
                "w": ann.width,
                "h": ann.height,
                "dets": [
                    {
                        "class_id": d.class_id,
                        "class_name": d.class_name,
                        "xyxy": list(d.xyxy),
                        "conf": d.conf,
                    }
                    for d in ann.detections
                ],
            }
        )
        job["idx"] = i + 1
        bar.progress(job["idx"] / total, text=f"[{job['idx']}/{total}] {paths[i].name} → {len(ann.detections)} 框")

    st.session_state.job = job

    if job["idx"] < total:
        st.rerun()

    anns = []
    for item in job["anns"]:
        dets = [
            Detection(d["class_id"], d["class_name"], tuple(d["xyxy"]), d["conf"])  # type: ignore[arg-type]
            for d in item["dets"]
        ]
        anns.append(ImageAnnotations(Path(item["path"]), item["w"], item["h"], dets))

    boxes = sum(len(a.detections) for a in anns)
    empty = sum(1 for a in anns if not a.detections)
    by_cls = Counter(d.class_name for a in anns for d in a.detections)
    st.session_state.last_stats = {"images": len(anns), "boxes": boxes, "empty": empty, "by_class": dict(by_cls)}
    _show_previews(anns, max_n=6)
    st.success(f"标注完成：{len(anns)} 图 · {boxes} 框 · 空标 {empty}")
    st.write("按类：", dict(by_cls))

    if job.get("export"):
        outs = _export(
            anns, classes, yolo_dir, labelme_dir, train_ratio, do_yolo, do_labelme, copy_images, skip_empty
        )
        for kind, path in outs:
            st.code(f"{kind}: {path}")
        if do_labelme:
            st.info("下一步：用 Labelme 审阅，再到「审阅回写」页转 YOLO。")

    st.session_state.job = None


# ---- sidebar（任务中也保留模型/导出设置）----
with st.sidebar:
    st.title("SAM3 Auto-Label")
    st.caption("自然语言 → 矩形框 → YOLO / Labelme")

    st.subheader("模型")
    model_path = st.text_input("权重路径", value=str(ROOT / "sam3.pt"))
    w = _weight_ok(model_path)
    if w:
        st.success(f"权重就绪 · {w.stat().st_size / 1e9:.2f} GB")
    else:
        st.error("未找到 sam3.pt")
        st.caption("约 3.5GB · ModelScope 免申请")
        if st.button("自动下载权重", type="primary", use_container_width=True, key="btn_dl_weight"):
            try:
                sys.path.insert(0, str(ROOT / "scripts"))
                from download_sam3 import download_weight

                with st.spinner("下载中（约 3.5GB）…"):
                    out = download_weight(ROOT / "sam3.pt", source="auto")
                get_annotator.clear()
                st.success(f"完成：{out.name}（{out.stat().st_size / 1e9:.2f} GB）")
                st.rerun()
            except Exception as e:
                st.exception(e)

    conf = st.slider("置信度 conf", 0.05, 0.95, 0.30, 0.05)
    iou = st.slider("NMS IoU", 0.1, 0.95, 0.70, 0.05)
    half = st.checkbox("FP16", value=True)
    device = st.text_input("设备", value="0", help="GPU: 0 / CPU: cpu")

    st.subheader("导出")
    yolo_dir = st.text_input("YOLO 目录", value=str(DEFAULT_YOLO))
    labelme_dir = st.text_input("Labelme 目录", value=str(DEFAULT_LABELME))
    train_ratio = st.slider("训练集比例", 0.5, 0.95, 0.8, 0.05)
    do_yolo = st.checkbox("导出 YOLO", value=True)
    do_labelme = st.checkbox("导出 Labelme", value=True)
    copy_images = st.checkbox("复制图片到输出", value=True)
    skip_empty = st.checkbox("跳过空标图片", value=False, help="无检出框的图不写入导出目录")
    st.caption("导出会清空对应输出目录；全量导出前需二次确认。")

st.title("自动标注工作台")
st.caption("演示上手 → 标注自己的数据 → Labelme 审阅后回写 YOLO。")

job = st.session_state.job
weight_ok = bool(_weight_ok(model_path))

# ---- 任务挂起：有 job 但权重不可用 ----
if job and not weight_ok:
    st.error("检测到进行中的任务，但当前权重不可用（路径错误或文件缺失）。任务已挂起。")
    if st.button("清除挂起任务", type="primary", key="btn_clear_hung"):
        st.session_state.job = None
        st.rerun()
    st.stop()

# ---- 任务进行中：只跑 job UI，跳过四 tab 重逻辑 ----
if job and weight_ok:
    _process_job(
        model_path,
        conf,
        iou,
        half,
        device,
        yolo_dir,
        labelme_dir,
        train_ratio,
        do_yolo,
        do_labelme,
        copy_images,
        skip_empty,
    )
    st.stop()

tab_demo, tab_data, tab_review, tab_help = st.tabs(["快速演示", "我的数据", "审阅回写", "帮助"])

# ==================== DEMO ====================
with tab_demo:
    st.markdown("用公开示例图 + COCO 风格多类别 **一键试跑**，确认环境正常。")
    demo_preset = st.selectbox("演示类别", ["演示：街景多人多车", "演示：人物与配饰", "交通常用"], key="demo_preset")
    d1, d2 = st.columns(2)
    run_demo = d1.button("一键运行演示", type="primary", use_container_width=True)
    prep_only = d2.button("仅下载演示图片", use_container_width=True)

    if prep_only or run_demo:
        try:
            with st.spinner("准备演示图片…"):
                demo_paths = ensure_demo_images(DEMO_DIR)
            st.success(f"演示图：{DEMO_DIR}（{len(demo_paths)} 张）")
            thumbs = st.columns(len(demo_paths))
            for i, p in enumerate(demo_paths):
                thumbs[i].image(str(p), caption=p.name, width="stretch")
        except Exception as e:
            st.error(f"演示图准备失败（需联网）: {e}")
            if run_demo:
                st.stop()

    if run_demo:
        if not _weight_ok(model_path):
            st.error("请先在左侧下载 sam3.pt")
            st.stop()
        demo_paths = ensure_demo_images(DEMO_DIR)
        rows = get_preset(demo_preset)
        st.session_state.class_rows = rows
        st.session_state.class_editor_nonce += 1
        _start_job("demo", demo_paths, rows, export=True)
        st.rerun()

# ==================== MY DATA ====================
with tab_data:
    st.subheader("① 多类别")
    rows = _class_editor()

    st.subheader("② 数据路径")
    st.markdown("一个目录即可：图片 / 视频 / 混合。可用 **浏览…** 选择文件夹。")
    input_dir = _path_row("输入目录", "input_dir", str(DEFAULT_INPUT))
    frames_dir = _path_row("抽帧缓存目录", "frames_dir", str(DEFAULT_FRAMES))
    c_fps, c_max = st.columns(2)
    extract_fps = c_fps.number_input("视频抽帧 fps", 1.0, 30.0, 10.0, 1.0)
    max_frames = c_max.number_input("每视频最多抽帧（0=不限）", 0, 5000, 0, 10)

    scan = scan_media_dir(input_dir) if input_dir.is_dir() else None
    m1, m2, m3 = st.columns(3)
    if scan:
        m1.metric("图片", scan.n_images)
        m2.metric("视频", scan.n_videos)
        m3.metric("模式", {"empty": "空", "image": "仅图片", "video": "仅视频", "mixed": "混合"}[scan.mode])
        st.info(scan.summary)
    else:
        m1.metric("图片", 0)
        m2.metric("视频", 0)
        m3.metric("模式", "空")
        input_dir.mkdir(parents=True, exist_ok=True)
        st.warning(f"目录已创建：`{input_dir}`，请放入数据。")

    st.subheader("③ 执行")
    e1, e2, e3, e4 = st.columns(4)
    do_prepare = e1.button("准备图片", use_container_width=True)
    quick_n = e2.number_input("快速测试张数", 1, 50, 4, key="quick_n")
    do_quick = e3.button("快速测试", use_container_width=True)
    do_full = e4.button("全量标注并导出", type="primary", use_container_width=True)
    confirm_full = st.checkbox("我确认要全量标注（可能较久）", value=False, key="confirm_full")
    confirm_overwrite = st.checkbox(
        "我确认清空并覆盖 YOLO / Labelme 输出目录（含可能已人工修改的 Labelme）",
        value=False,
        key="confirm_overwrite",
    )

    def _ensure_prepared(force: bool = False) -> list[Path]:
        fp = _prepare_fingerprint(input_dir, frames_dir, float(extract_fps), int(max_frames))
        cached = st.session_state.get("prepared_images") or []
        same_fp = st.session_state.get("prepared_fingerprint") == fp
        if (not force) and cached and same_fp:
            return [Path(p) for p in cached]

        input_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)
        bar = st.progress(0.0, text="准备中…")

        def _cb(i, total, video):
            if total <= 0:
                return
            name = video.name if video is not None else "完成"
            bar.progress(min(1.0, i / total), text=f"抽帧 [{i}/{total}] {name}")

        imgs, sc = prepare_images(
            input_dir,
            frames_dir,
            fps=float(extract_fps),
            max_frames_per_video=(int(max_frames) or None),
            include_existing_images=True,
            progress_callback=_cb,
        )
        bar.empty()
        st.session_state.prepared_images = [str(p) for p in imgs]
        st.session_state.prepared_scan_summary = sc.summary
        st.session_state.prepared_fingerprint = fp
        return imgs

    try:
        if do_prepare:
            imgs = _ensure_prepared(force=True)
            st.success(f"已准备 {len(imgs)} 张。{st.session_state.prepared_scan_summary}")
            if imgs:
                prev = st.columns(min(4, len(imgs)))
                for i, p in enumerate(imgs[:4]):
                    prev[i].image(str(p), caption=p.name, width="stretch")

        if do_quick or do_full:
            if not _weight_ok(model_path):
                st.error("请先准备 sam3.pt")
                st.stop()
            if do_full and not confirm_full:
                st.warning("请先勾选「我确认要全量标注」")
                st.stop()
            if do_full and not confirm_overwrite:
                st.warning("请先勾选「确认清空并覆盖输出目录」——这会删除 YOLO/Labelme 目录中的旧文件（含已改 Labelme）")
                st.stop()
            # 快速测试优先用缓存；全量也用缓存（输入未变时跳过抽帧）
            imgs = _ensure_prepared(force=False)
            if not imgs:
                st.warning("没有可标注图片。")
                st.stop()
            paths = imgs[: int(quick_n)] if do_quick else imgs
            _start_job("quick" if do_quick else "full", paths, st.session_state.class_rows, export=bool(do_full))
            st.rerun()
    except Exception as e:
        st.exception(e)

    if st.session_state.prepared_images:
        st.caption(f"缓存 {len(st.session_state.prepared_images)} 张 · {st.session_state.prepared_scan_summary}")

# ==================== REVIEW ====================
with tab_review:
    st.markdown(
        """
Labelme 审阅保存后，在这里把 JSON **转回 YOLO**（不会自动同步）。

```bash
pip install labelme
labelme data/labelme_dataset
```
"""
    )
    lm_in = st.text_input("Labelme 目录", value=str(DEFAULT_LABELME), key="review_lm")
    yolo_out = st.text_input("YOLO 输出目录", value=str(DEFAULT_REVIEWED), key="review_yolo")
    r_ratio = st.slider("训练集比例", 0.5, 0.95, 0.8, 0.05, key="review_ratio")
    r_skip = st.checkbox("跳过空标", value=False, key="review_skip")
    r_overwrite = st.checkbox("确认清空并覆盖 YOLO 输出目录", value=False, key="review_overwrite")

    if st.button("Labelme → YOLO", type="primary", use_container_width=True):
        if not r_overwrite:
            st.warning("请先勾选「确认清空并覆盖 YOLO 输出目录」")
        else:
            try:
                anns, classes = load_labelme_dir(lm_in)
                if not anns:
                    st.error("未找到 Labelme JSON")
                else:
                    anns = [a for a in anns if a.image_path.exists()]
                    yaml_path = export_yolo_dataset(
                        anns,
                        classes,
                        yolo_out,
                        train_ratio=float(r_ratio),
                        val_ratio=1.0 - float(r_ratio),
                        clear=True,
                        skip_empty=r_skip,
                        dataset_name="labelme_reviewed",
                    )
                    boxes = sum(len(a.detections) for a in anns)
                    st.success(f"完成：{len(anns)} 图 / {boxes} 框 / 类 {[c.name for c in classes]}")
                    st.code(str(yaml_path))
            except Exception as e:
                st.exception(e)

# ==================== HELP ====================
with tab_help:
    st.markdown(
        f"""
### 推荐流程
1. **快速演示** 确认环境和多类别效果  
2. 数据放入 `{DEFAULT_INPUT}`（图片或视频）  
3. **我的数据** → 快速测试 → 勾选确认后全量导出  
4. `labelme` 审阅 → **审阅回写** 转 YOLO  

### 说明
- 任务按 **每张图** 推进，点「停止任务」会在当前图结束后停  
- 输入未变化时会 **跳过重复抽帧**  
- 全量导出需确认 **清空覆盖** 输出目录  
"""
    )

if st.session_state.last_stats:
    s = st.session_state.last_stats
    st.divider()
    st.caption(f"最近一次：{s.get('images', 0)} 图 · {s.get('boxes', 0)} 框 · 空标 {s.get('empty', 0)} · {s.get('by_class', {})}")
