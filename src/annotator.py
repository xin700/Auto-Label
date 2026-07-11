"""SAM3 自然语言自动标注 → YOLO 检测数据集。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class ClassDef:
    """YOLO 类别：name 写入 data.yaml，prompt 发给 SAM3。"""

    name: str
    prompt: str
    id: int = 0


@dataclass
class Detection:
    class_id: int
    class_name: str
    xyxy: tuple[float, float, float, float]  # 像素坐标
    conf: float


@dataclass
class ImageAnnotations:
    image_path: Path
    width: int
    height: int
    detections: list[Detection] = field(default_factory=list)

    def to_yolo_lines(self) -> list[str]:
        """转为 YOLO detect 标签行：class x_c y_c w h（归一化）。"""
        lines: list[str] = []
        w, h = self.width, self.height
        if w <= 0 or h <= 0:
            return lines
        for d in self.detections:
            x1, y1, x2, y2 = d.xyxy
            x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
            y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1 or bh <= 1:
                continue
            xc = ((x1 + x2) / 2) / w
            yc = ((y1 + y2) / 2) / h
            nw, nh = bw / w, bh / h
            lines.append(f"{d.class_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        return lines


def list_images(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"图片目录不存在: {root}")
    files = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in IMAGE_EXTS and p.is_file()]
    return files


def load_classes(items: list[dict[str, Any]]) -> list[ClassDef]:
    classes: list[ClassDef] = []
    for i, item in enumerate(items):
        name = str(item["name"]).strip()
        prompt = str(item.get("prompt", name)).strip()
        if not name:
            raise ValueError(f"第 {i} 个类别缺少 name")
        classes.append(ClassDef(name=name, prompt=prompt or name, id=i))
    if not classes:
        raise ValueError("至少需要定义一个类别")
    return classes


class SAM3Annotator:
    """基于 Ultralytics SAM3SemanticPredictor 的文本概念标注器。"""

    def __init__(
        self,
        model_path: str = "sam3.pt",
        conf: float = 0.25,
        iou: float = 0.7,
        half: bool = True,
        device: str | int = 0,
    ) -> None:
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.half = half
        self.device = device
        self._predictor = None

    def _ensure_model(self) -> None:
        if self._predictor is not None:
            return
        from ultralytics.models.sam import SAM3SemanticPredictor

        overrides = dict(
            conf=self.conf,
            iou=self.iou,
            task="segment",
            mode="predict",
            model=self.model_path,
            quantize=16 if self.half else None,
            device=self.device,
            verbose=False,
            save=False,
            imgsz=644,  # SAM3 stride 14 对齐
        )
        self._predictor = SAM3SemanticPredictor(overrides=overrides)

    def annotate_image(
        self,
        image_path: str | Path,
        classes: list[ClassDef],
        conf: float | None = None,
    ) -> ImageAnnotations:
        """对单张图用各类别自然语言 prompt 标注，输出矩形框。"""
        self._ensure_model()
        path = Path(image_path)
        with Image.open(path) as im:
            width, height = im.size

        prompts = [c.prompt for c in classes]
        if conf is not None:
            self._predictor.args.conf = conf

        # set_image 只编码一次，再按文本概念查询全部实例
        self._predictor.set_image(str(path))
        results = self._predictor(text=prompts)

        detections: list[Detection] = []
        if not results:
            return ImageAnnotations(path, width, height, detections)

        result = results[0] if isinstance(results, list) else results
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return ImageAnnotations(path, width, height, detections)

        xyxy = boxes.xyxy
        if hasattr(xyxy, "cpu"):
            xyxy = xyxy.cpu().numpy()
        else:
            xyxy = np.asarray(xyxy)

        if boxes.conf is not None:
            confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        else:
            confs = np.ones(len(xyxy), dtype=np.float32)

        if boxes.cls is not None:
            clss = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls, dtype=int)
        else:
            clss = np.zeros(len(xyxy), dtype=int)

        for box, score, cls_idx in zip(xyxy, confs, clss):
            cls_idx = int(cls_idx)
            if cls_idx < 0 or cls_idx >= len(classes):
                continue
            c = classes[cls_idx]
            x1, y1, x2, y2 = map(float, box[:4])
            detections.append(
                Detection(
                    class_id=c.id,
                    class_name=c.name,
                    xyxy=(x1, y1, x2, y2),
                    conf=float(score),
                )
            )
        return ImageAnnotations(path, width, height, detections)

    def annotate_batch(
        self,
        image_paths: list[Path],
        classes: list[ClassDef],
        conf: float | None = None,
        progress_callback=None,
    ) -> list[ImageAnnotations]:
        out: list[ImageAnnotations] = []
        total = len(image_paths)
        for i, path in enumerate(image_paths):
            ann = self.annotate_image(path, classes, conf=conf)
            out.append(ann)
            if progress_callback:
                progress_callback(i + 1, total, path, ann)
        return out
