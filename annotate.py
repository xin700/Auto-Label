"""命令行：智能准备图片/视频 + SAM3 标注 → YOLO / Labelme。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotator import SAM3Annotator, load_classes
from src.exporter import draw_preview, export_yolo_dataset
from src.labelme_io import export_labelme_dataset
from src.media_scan import prepare_images, scan_media_dir
from src.video import extract_videos_dir, list_images


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="SAM3 自动标注并导出 YOLO / Labelme")
    parser.add_argument("-c", "--config", type=str, default="config.yaml", help="配置文件路径")
    parser.add_argument("--input", type=str, default=None, help="输入目录（图片/视频/混合，推荐）")
    parser.add_argument("--images", type=str, default=None, help="仅图片目录（兼容旧参数）")
    parser.add_argument("--videos", type=str, default=None, help="仅视频目录（兼容旧参数）")
    parser.add_argument("--frames-dir", type=str, default=None, help="抽帧输出目录")
    parser.add_argument("--fps", type=float, default=None, help="抽帧目标 fps，默认 10")
    parser.add_argument("--extract-only", action="store_true", help="只准备图片/抽帧，不标注")
    parser.add_argument("--output", type=str, default=None, help="YOLO 输出目录")
    parser.add_argument("--labelme-dir", type=str, default=None, help="Labelme 输出目录")
    parser.add_argument("--no-labelme", action="store_true", help="不导出 Labelme")
    parser.add_argument("--no-yolo", action="store_true", help="不导出 YOLO")
    parser.add_argument("--skip-empty", action="store_true", help="跳过无框图片")
    parser.add_argument("--no-clear", action="store_true", help="导出时不清空输出目录")
    parser.add_argument("--model", type=str, default=None, help="SAM3 权重路径")
    parser.add_argument("--conf", type=float, default=None, help="置信度阈值")
    parser.add_argument("--preview", type=int, default=0, help="保存预览图数量")
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 张")
    parser.add_argument("--max-frames-per-video", type=int, default=0, help="每视频最多抽 N 帧，0=不限")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise SystemExit(
            f"找不到配置文件: {cfg_path}\n"
            f"可复制: copy config.example.yaml config.yaml"
        )

    cfg = load_config(cfg_path)
    model_cfg = cfg.get("model", {})
    ds_cfg = cfg.get("dataset", {})
    classes = load_classes(cfg.get("classes", []))

    frames_dir = Path(args.frames_dir or ds_cfg.get("frames_dir", "./data/frames"))
    extract_fps = float(args.fps if args.fps is not None else ds_cfg.get("extract_fps", 10))
    max_per_video = args.max_frames_per_video or None

    # 统一输入：--input 优先；否则兼容 --images/--videos/配置
    input_dir = args.input or ds_cfg.get("images_dir") or ds_cfg.get("videos_dir")
    if args.images and not args.input:
        # 纯图片
        images = list_images(args.images)
        scan_summary = f"图片目录 {args.images}"
    elif args.videos and not args.input:
        print(f"抽帧: {args.videos} → {frames_dir} @ {extract_fps} fps")
        extract_videos_dir(args.videos, frames_dir, fps=extract_fps, max_frames_per_video=max_per_video)
        images = list_images(frames_dir)
        scan_summary = f"视频抽帧 {args.videos}"
    else:
        if not input_dir:
            input_dir = "./data/input"
        input_dir = Path(input_dir)
        print(f"智能准备: {input_dir} → 抽帧缓存 {frames_dir}")
        scan = scan_media_dir(input_dir) if input_dir.is_dir() else None
        if scan:
            print(scan.summary)
        images, sc = prepare_images(
            input_dir,
            frames_dir,
            fps=extract_fps,
            max_frames_per_video=max_per_video,
            include_existing_images=True,
        )
        scan_summary = sc.summary

    if args.extract_only:
        print(f"准备完成，共 {len(images)} 张 ({scan_summary})")
        return

    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise SystemExit("没有可标注图片，请检查输入目录")

    output_dir = Path(args.output or ds_cfg.get("output_dir", "./data/yolo_dataset"))
    labelme_dir = Path(args.labelme_dir or ds_cfg.get("labelme_dir", "./data/labelme_dataset"))
    model_path = args.model or model_cfg.get("path", "sam3.pt")
    conf = args.conf if args.conf is not None else float(model_cfg.get("conf", 0.3))
    skip_empty = args.skip_empty or bool(ds_cfg.get("skip_empty", False))
    clear = not args.no_clear

    print(f"图片数量: {len(images)}")
    print(f"类别: {[(c.name, c.prompt) for c in classes]}")
    print(f"模型: {model_path} | conf={conf}")

    annotator = SAM3Annotator(
        model_path=model_path,
        conf=conf,
        iou=float(model_cfg.get("iou", 0.7)),
        half=bool(model_cfg.get("half", True)),
        device=model_cfg.get("device", 0),
    )

    annotations = []
    pbar = tqdm(images, desc="标注中")
    for path in pbar:
        ann = annotator.annotate_image(path, classes, conf=conf)
        annotations.append(ann)
        pbar.set_postfix(boxes=len(ann.detections), file=path.name)

    if args.preview > 0:
        preview_dir = output_dir / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        step = max(1, len(annotations) // args.preview)
        picked = annotations[::step][: args.preview]
        for ann in picked:
            draw_preview(ann, preview_dir / f"{ann.image_path.stem}_preview.jpg")
        print(f"预览: {preview_dir} ({len(picked)} 张)")

    if not args.no_yolo:
        yaml_path = export_yolo_dataset(
            annotations,
            classes,
            output_dir,
            train_ratio=float(ds_cfg.get("train_ratio", 0.8)),
            val_ratio=float(ds_cfg.get("val_ratio", 0.2)),
            copy_images=bool(ds_cfg.get("copy_images", True)),
            clear=clear,
            skip_empty=skip_empty,
        )
        print(f"YOLO: {yaml_path}")

    if not args.no_labelme:
        lm = export_labelme_dataset(
            annotations,
            labelme_dir,
            classes=classes,
            copy_images=bool(ds_cfg.get("copy_images", True)),
            clear=clear,
            skip_empty=skip_empty,
        )
        print(f"Labelme: {lm}")

    total_boxes = sum(len(a.detections) for a in annotations)
    empty = sum(1 for a in annotations if not a.detections)
    print(f"完成: {len(annotations)} 张, {total_boxes} 框, 空标 {empty}")


if __name__ == "__main__":
    main()
