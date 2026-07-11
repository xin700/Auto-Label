"""不依赖 GPU/SAM3 的导出逻辑自检。"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.annotator import ClassDef, Detection, ImageAnnotations
from src.exporter import export_yolo_dataset


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        img_dir = tmp_path / "imgs"
        img_dir.mkdir()
        img_path = img_dir / "demo.jpg"
        Image.new("RGB", (200, 100), color=(30, 30, 30)).save(img_path)

        classes = [
            ClassDef(name="a", prompt="object a", id=0),
            ClassDef(name="b", prompt="object b", id=1),
        ]
        anns = [
            ImageAnnotations(
                image_path=img_path,
                width=200,
                height=100,
                detections=[
                    Detection(0, "a", (10, 10, 50, 60), 0.9),
                    Detection(1, "b", (100, 20, 180, 80), 0.8),
                ],
            )
        ]
        out = tmp_path / "yolo"
        yaml_path = export_yolo_dataset(anns, classes, out, train_ratio=1.0, val_ratio=0.0)
        assert yaml_path.exists()
        labels = list((out / "labels").rglob("*.txt"))
        assert labels, "未生成标签文件"
        content = labels[0].read_text(encoding="utf-8").strip().splitlines()
        assert len(content) == 2
        # 框1: xc=30/200=0.15, yc=35/100=0.35, w=40/200=0.2, h=50/100=0.5
        parts = content[0].split()
        assert parts[0] == "0"
        assert abs(float(parts[1]) - 0.15) < 1e-4
        assert abs(float(parts[2]) - 0.35) < 1e-4
        print("OK: YOLO export self-check passed")
        print("labels:", content)


if __name__ == "__main__":
    main()
