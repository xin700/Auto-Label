"""内置类别预设与演示资源（COCO 风格，便于上手）。"""

from __future__ import annotations

import urllib.request
from pathlib import Path

# 常用 COCO 类别：name → SAM3 英文 prompt
COCO_PRESETS: dict[str, list[dict[str, str]]] = {
    "演示：街景多人多车": [
        {"name": "person", "prompt": "a person"},
        {"name": "bus", "prompt": "a bus"},
        {"name": "car", "prompt": "a car"},
    ],
    "演示：人物与配饰": [
        {"name": "person", "prompt": "a person"},
        {"name": "tie", "prompt": "a necktie"},
    ],
    "交通常用": [
        {"name": "person", "prompt": "a person"},
        {"name": "bicycle", "prompt": "a bicycle"},
        {"name": "car", "prompt": "a car"},
        {"name": "motorcycle", "prompt": "a motorcycle"},
        {"name": "bus", "prompt": "a bus"},
        {"name": "truck", "prompt": "a truck"},
        {"name": "traffic_light", "prompt": "a traffic light"},
    ],
    "室内常用": [
        {"name": "person", "prompt": "a person"},
        {"name": "chair", "prompt": "a chair"},
        {"name": "couch", "prompt": "a couch"},
        {"name": "tv", "prompt": "a television"},
        {"name": "laptop", "prompt": "a laptop"},
        {"name": "bottle", "prompt": "a bottle"},
        {"name": "cup", "prompt": "a cup"},
    ],
    "动物常用": [
        {"name": "dog", "prompt": "a dog"},
        {"name": "cat", "prompt": "a cat"},
        {"name": "bird", "prompt": "a bird"},
        {"name": "horse", "prompt": "a horse"},
    ],
    "空白（自定义）": [
        {"name": "object", "prompt": "an object"},
    ],
}

# Ultralytics 公开示例图（与 COCO 演示类别匹配）
DEMO_IMAGES = [
    {
        "name": "bus.jpg",
        "url": "https://ultralytics.com/images/bus.jpg",
        "desc": "街景：人 + 公交车",
        "preset": "演示：街景多人多车",
    },
    {
        "name": "zidane.jpg",
        "url": "https://ultralytics.com/images/zidane.jpg",
        "desc": "人物特写：人 + 领带",
        "preset": "演示：人物与配饰",
    },
]


def ensure_demo_images(demo_dir: str | Path, timeout: int = 60) -> list[Path]:
    """下载演示图片到 data/demo（已存在则跳过）。"""
    demo_dir = Path(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for item in DEMO_IMAGES:
        dest = demo_dir / item["name"]
        if not dest.exists() or dest.stat().st_size < 1000:
            try:
                urllib.request.urlretrieve(item["url"], str(dest))
            except Exception as e:
                raise RuntimeError(f"下载演示图失败 {item['url']}: {e}") from e
        paths.append(dest)
    return paths


def preset_names() -> list[str]:
    return list(COCO_PRESETS.keys())


def get_preset(name: str) -> list[dict[str, str]]:
    rows = COCO_PRESETS.get(name) or COCO_PRESETS["空白（自定义）"]
    return [dict(r) for r in rows]
