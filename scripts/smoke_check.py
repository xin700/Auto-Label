"""启动前自检：导入、演示资源、关键文件。失败则阻止启动。"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_smoke() -> None:
    errors: list[str] = []

    required_files = [
        ROOT / "app.py",
        ROOT / "src" / "__init__.py",
        ROOT / "src" / "presets.py",
        ROOT / "src" / "media_scan.py",
        ROOT / "src" / "annotator.py",
        ROOT / "src" / "exporter.py",
        ROOT / "src" / "labelme_io.py",
        ROOT / "src" / "video.py",
        ROOT / "src" / "paths.py",
    ]
    for f in required_files:
        if not f.exists():
            errors.append(f"缺少文件: {f}")

    mods = [
        "src.presets",
        "src.media_scan",
        "src.annotator",
        "src.exporter",
        "src.labelme_io",
        "src.video",
    ]
    for name in mods:
        try:
            importlib.invalidate_caches()
            importlib.import_module(name)
        except Exception as e:
            errors.append(f"导入失败 {name}: {e}")

    try:
        from src.presets import ensure_demo_images, get_preset, preset_names
        from src.media_scan import prepare_images, scan_media_dir

        assert callable(ensure_demo_images)
        assert callable(get_preset)
        assert callable(preset_names)
        assert callable(scan_media_dir)
        assert callable(prepare_images)
        rows = get_preset("演示：街景多人多车")
        assert len(rows) >= 2
    except Exception as e:
        errors.append(f"API 检查失败: {e}")

    # app 编译
    try:
        import py_compile

        py_compile.compile(str(ROOT / "app.py"), doraise=True)
    except Exception as e:
        errors.append(f"app.py 语法错误: {e}")

    if errors:
        print("SMOKE FAIL")
        for e in errors:
            print(" -", e)
        raise SystemExit(1)

    print("SMOKE OK")


if __name__ == "__main__":
    run_smoke()
