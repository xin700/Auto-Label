"""一键启动 WebUI：检查环境 → 必要时下载权重 → 打开浏览器。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REQUIRED = [
    ("streamlit", "streamlit"),
    ("ultralytics", "ultralytics"),
    ("cv2", "opencv-python"),
    ("yaml", "PyYAML"),
    ("PIL", "Pillow"),
    ("tqdm", "tqdm"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
]


def _ensure_dirs() -> None:
    for p in (
        ROOT / "data" / "input",
        ROOT / "data" / "demo",
        ROOT / "data" / "videos",
        ROOT / "data" / "frames",
        ROOT / "data" / "raw_images",
        ROOT / "data" / "yolo_dataset",
        ROOT / "data" / "labelme_dataset",
    ):
        p.mkdir(parents=True, exist_ok=True)


def _import_ok(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


def _maybe_install_requirements(auto_install: bool) -> None:
    missing = [pip for mod, pip in REQUIRED if not _import_ok(mod)]
    if not missing:
        print("✓ Python 依赖已就绪")
        return

    print("缺少依赖:", ", ".join(missing))
    req = ROOT / "requirements.txt"
    if auto_install and req.exists():
        print("正在安装 requirements.txt …")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(req)])
        still = [pip for mod, pip in REQUIRED if not _import_ok(mod)]
        if still:
            raise SystemExit(f"安装后仍缺少: {', '.join(still)}")
        print("✓ 依赖安装完成")
    else:
        raise SystemExit(f"请先执行:\n  {sys.executable} -m pip install -r requirements.txt")


def _ensure_weight(auto_download: bool) -> None:
    weight = ROOT / "sam3.pt"
    if weight.exists() and weight.stat().st_size > 1_000_000:
        print(f"✓ 权重已就绪: {weight.name} ({weight.stat().st_size / 1e9:.2f} GB)")
        return

    print("未找到 sam3.pt")
    script = ROOT / "scripts" / "download_sam3.py"
    if auto_download and script.exists():
        print("正在从 ModelScope 下载（免申请，约 3.5GB）…")
        subprocess.check_call([sys.executable, str(script), "-o", str(weight)])
        if weight.exists():
            print("✓ 权重下载完成")
            return
    raise SystemExit(
        "请先下载权重:\n"
        "  python scripts/download_sam3.py -o sam3.pt\n"
        "或浏览器: https://www.modelscope.cn/models/facebook/sam3/files"
    )


def _suppress_streamlit_email_prompt() -> None:
    """Streamlit 首次启动会在终端要邮箱；写入用户目录 credentials 跳过。"""
    import os

    home_cfg = Path.home() / ".streamlit"
    home_cfg.mkdir(parents=True, exist_ok=True)
    cred = home_cfg / "credentials.toml"
    # 始终覆盖为空邮箱，避免卡在 Email: 交互
    cred.write_text('[general]\nemail = ""\n', encoding="utf-8")

    # 项目内也放一份（部分版本会读）
    proj = ROOT / ".streamlit"
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "credentials.toml").write_text('[general]\nemail = ""\n', encoding="utf-8")

    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 SAM3 Auto-Label WebUI")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    print("=" * 50)
    print("  SAM3 Auto-Label WebUI")
    print("=" * 50)

    _ensure_dirs()
    _suppress_streamlit_email_prompt()
    _maybe_install_requirements(auto_install=not args.skip_install)

    # 依赖就绪后再自检，避免首次安装前误报
    smoke = ROOT / "scripts" / "smoke_check.py"
    if smoke.exists():
        print("运行启动自检…")
        code = subprocess.call([sys.executable, str(smoke)], cwd=str(ROOT))
        if code != 0:
            raise SystemExit("自检失败，已阻止启动。请根据上方报错修复后再试。")

    if not args.skip_download:
        _ensure_weight(auto_download=True)
    elif not (ROOT / "sam3.pt").exists():
        print("! 跳过下载，但未找到 sam3.pt，页面内可点「自动下载权重」")

    app = ROOT / "app.py"
    if not app.exists():
        raise SystemExit(f"找不到 {app}")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.port",
        str(args.port),
        "--server.headless",
        "true" if args.no_browser else "false",
        "--browser.gatherUsageStats",
        "false",
    ]
    print(f"\n启动中 → http://localhost:{args.port}")
    print("浏览器未自动打开时请手动访问；Ctrl+C 结束\n")
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
