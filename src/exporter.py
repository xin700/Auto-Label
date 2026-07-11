"""将标注结果导出为 YOLO detect 数据集结构。"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import yaml

from .annotator import ClassDef, ImageAnnotations


def reset_output_dir(path: str | Path, *, keep: set[str] | None = None) -> Path:
    """清空输出目录（可选保留若干文件名），避免重复导出残留旧标签。"""
    out = Path(path)
    keep = keep or set()
    if out.exists():
        for child in out.iterdir():
            if child.name in keep:
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass
    out.mkdir(parents=True, exist_ok=True)
    return out


def _split_indices(n: int, train_ratio: float, val_ratio: float, seed: int = 42) -> tuple[list[int], list[int]]:
    idxs = list(range(n))
    random.Random(seed).shuffle(idxs)
    if n == 0:
        return [], []
    total = train_ratio + val_ratio
    if total <= 0:
        raise ValueError("train_ratio + val_ratio 必须 > 0")
    train_ratio, val_ratio = train_ratio / total, val_ratio / total
    n_train = max(1, int(round(n * train_ratio))) if n > 1 else n
    n_train = min(n_train, n - (1 if n > 1 and val_ratio > 0 else 0))
    train_idx = idxs[:n_train]
    val_idx = idxs[n_train:]
    if n > 1 and not val_idx:
        val_idx = [train_idx.pop()]
    return train_idx, val_idx


def export_yolo_dataset(
    annotations: list[ImageAnnotations],
    classes: list[ClassDef],
    output_dir: str | Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    copy_images: bool = True,
    seed: int = 42,
    dataset_name: str = "auto_label",
    clear: bool = True,
    skip_empty: bool = False,
) -> Path:
    """
    导出标准 YOLO 检测数据集::

        output_dir/
          images/train|val/
          labels/train|val/
          data.yaml
    """
    if skip_empty:
        annotations = [a for a in annotations if a.detections]

    out = Path(output_dir)
    if clear:
        reset_output_dir(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_idx, val_idx = _split_indices(len(annotations), train_ratio, val_ratio, seed=seed)
    split_map = {i: "train" for i in train_idx}
    split_map.update({i: "val" for i in val_idx})

    stats = {"train": 0, "val": 0, "boxes": 0, "empty": 0}

    for i, ann in enumerate(annotations):
        split = split_map[i]
        stem = ann.image_path.stem
        safe_name = f"{stem}_{i:06d}{ann.image_path.suffix.lower()}"
        dst_img = out / "images" / split / safe_name
        dst_lbl = out / "labels" / split / f"{Path(safe_name).stem}.txt"

        if copy_images:
            shutil.copy2(ann.image_path, dst_img)
        else:
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            try:
                dst_img.symlink_to(ann.image_path.resolve())
            except OSError:
                shutil.copy2(ann.image_path, dst_img)

        lines = ann.to_yolo_lines()
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats[split] += 1
        stats["boxes"] += len(lines)
        if not lines:
            stats["empty"] += 1

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {c.id: c.name for c in classes},
        "nc": len(classes),
    }
    yaml_path = out / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, allow_unicode=True, sort_keys=False)

    meta = {
        "dataset": dataset_name,
        "num_images": len(annotations),
        "train": stats["train"],
        "val": stats["val"],
        "total_boxes": stats["boxes"],
        "empty_labels": stats["empty"],
        "skip_empty": skip_empty,
        "classes": [{"id": c.id, "name": c.name, "prompt": c.prompt} for c in classes],
    }
    with open(out / "meta.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)

    return yaml_path


def draw_preview(ann: ImageAnnotations, save_path: str | Path | None = None):
    """绘制矩形预览图，返回 BGR ndarray。"""
    import cv2

    img = cv2.imread(str(ann.image_path))
    if img is None:
        raise FileNotFoundError(ann.image_path)
    colors = [
        (0, 165, 255),
        (0, 255, 0),
        (255, 128, 0),
        (255, 0, 255),
        (255, 255, 0),
        (128, 0, 255),
    ]
    for d in ann.detections:
        x1, y1, x2, y2 = map(int, d.xyxy)
        color = colors[d.class_id % len(colors)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{d.class_name} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), img)
    return img
