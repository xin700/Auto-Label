"""将 Labelme 审阅后的 JSON 转回 YOLO 检测数据集。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exporter import export_yolo_dataset
from src.labelme_io import load_labelme_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Labelme JSON → YOLO detect 数据集")
    parser.add_argument("--input", "-i", required=True, help="Labelme 目录（含 jpg+json）")
    parser.add_argument("--output", "-o", required=True, help="YOLO 输出目录")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--skip-empty", action="store_true", help="跳过无框图片")
    parser.add_argument("--no-clear", action="store_true", help="不清空输出目录")
    args = parser.parse_args()

    anns, classes = load_labelme_dir(args.input)
    anns = [a for a in anns if a.image_path.exists()]
    if not anns:
        raise SystemExit(f"未找到有效 Labelme 标注: {args.input}")
    yaml_path = export_yolo_dataset(
        anns,
        classes,
        args.output,
        train_ratio=args.train_ratio,
        val_ratio=1.0 - args.train_ratio,
        dataset_name="labelme_reviewed",
        clear=not args.no_clear,
        skip_empty=args.skip_empty,
    )
    boxes = sum(len(a.detections) for a in anns)
    print(f"完成: {len(anns)} 张 / {boxes} 框 / 类别 {[c.name for c in classes]}")
    print(f"YOLO: {yaml_path}")


if __name__ == "__main__":
    main()
