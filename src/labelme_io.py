"""Labelme 矩形标注导入/导出，便于人工二段审阅修订。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .annotator import ClassDef, Detection, ImageAnnotations
from .exporter import reset_output_dir

LABELME_VERSION = "5.5.0"


def annotation_to_labelme(ann: ImageAnnotations) -> dict:
    """单张图 → Labelme JSON（rectangle，imageData=null）。"""
    shapes = []
    for d in ann.detections:
        x1, y1, x2, y2 = d.xyxy
        shapes.append(
            {
                "label": d.class_name,
                "points": [[float(x1), float(y1)], [float(x2), float(y2)]],
                "group_id": None,
                "description": f"conf={d.conf:.4f}",
                "shape_type": "rectangle",
                "flags": {},
            }
        )
    return {
        "version": LABELME_VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": ann.image_path.name,
        "imageData": None,
        "imageHeight": int(ann.height),
        "imageWidth": int(ann.width),
    }


def export_labelme_dataset(
    annotations: list[ImageAnnotations],
    output_dir: str | Path,
    classes: list[ClassDef] | None = None,
    copy_images: bool = True,
    clear: bool = True,
    skip_empty: bool = False,
) -> Path:
    """
    导出 Labelme 工程目录（图片与同名 JSON 并排）::

        labelme_dataset/
          xxx.jpg
          xxx.json
          classes.txt
          README_labelme.txt
    """
    if skip_empty:
        annotations = [a for a in annotations if a.detections]

    out = Path(output_dir)
    if clear:
        reset_output_dir(out)
    else:
        out.mkdir(parents=True, exist_ok=True)

    for i, ann in enumerate(annotations):
        safe = f"{ann.image_path.stem}_{i:06d}{ann.image_path.suffix.lower()}"
        dst_img = out / safe
        dst_json = out / f"{Path(safe).stem}.json"

        if copy_images:
            shutil.copy2(ann.image_path, dst_img)
        else:
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            try:
                dst_img.symlink_to(ann.image_path.resolve())
            except OSError:
                shutil.copy2(ann.image_path, dst_img)

        payload = annotation_to_labelme(
            ImageAnnotations(dst_img, ann.width, ann.height, ann.detections)
        )
        payload["imagePath"] = safe
        dst_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if classes:
        (out / "classes.txt").write_text(
            "\n".join(c.name for c in classes) + "\n",
            encoding="utf-8",
        )

    readme = out / "README_labelme.txt"
    readme.write_text(
        "用 Labelme 打开本目录进行人工审阅/修订：\n"
        "  1. pip install labelme\n"
        "  2. labelme <本目录>\n"
        "  3. 检查/修改 rectangle，保存后覆盖同名 .json\n"
        "  4. 在 WebUI「审阅回写」页转 YOLO，或:\n"
        "     python scripts/labelme_to_yolo.py -i <本目录> -o <yolo目录>\n",
        encoding="utf-8",
    )
    return out


def load_labelme_json(json_path: str | Path, images_dir: str | Path | None = None) -> ImageAnnotations:
    """读取单个 Labelme JSON 为内部标注结构。"""
    json_path = Path(json_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    image_name = data.get("imagePath") or f"{json_path.stem}.jpg"
    base = Path(images_dir) if images_dir else json_path.parent
    image_path = base / image_name
    if not image_path.exists():
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            cand = json_path.with_suffix(ext)
            if cand.exists():
                image_path = cand
                break

    w = int(data.get("imageWidth") or 0)
    h = int(data.get("imageHeight") or 0)
    detections: list[Detection] = []
    name_to_id: dict[str, int] = {}

    for shape in data.get("shapes", []):
        stype = shape.get("shape_type")
        if stype not in (None, "rectangle", "polygon"):
            continue
        label = str(shape.get("label", "object"))
        if label not in name_to_id:
            name_to_id[label] = len(name_to_id)
        pts = shape.get("points") or []
        if len(pts) < 2:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        detections.append(
            Detection(
                class_id=name_to_id[label],
                class_name=label,
                xyxy=(x1, y1, x2, y2),
                conf=1.0,
            )
        )

    return ImageAnnotations(image_path, w, h, detections)


def load_labelme_dir(directory: str | Path) -> tuple[list[ImageAnnotations], list[ClassDef]]:
    """加载目录内全部 Labelme JSON，并汇总类别。"""
    root = Path(directory)
    anns = [load_labelme_json(p) for p in sorted(root.glob("*.json"))]
    # 过滤非标注辅助文件（无 shapes 且无 imagePath 的跳过已在 load 中处理）
    names: list[str] = []
    seen: set[str] = set()
    for ann in anns:
        for d in ann.detections:
            if d.class_name not in seen:
                seen.add(d.class_name)
                names.append(d.class_name)
    classes_file = root / "classes.txt"
    if classes_file.exists():
        file_names = [ln.strip() for ln in classes_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for n in names:
            if n not in file_names:
                file_names.append(n)
        names = file_names

    classes = [ClassDef(name=n, prompt=n, id=i) for i, n in enumerate(names)]
    name_to_id = {c.name: c.id for c in classes}
    for ann in anns:
        for d in ann.detections:
            d.class_id = name_to_id.get(d.class_name, 0)
    return anns, classes
