"""下载 SAM3 权重（无需 HuggingFace 申请）。

优先顺序:
1. ModelScope facebook/sam3（国内推荐，免申请）
2. HuggingFace 社区无门槛镜像（.pt / .safetensors 再转 .pt）
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _find_pt(directory: Path) -> Path | None:
    candidates = list(directory.rglob("sam3.pt")) + list(directory.rglob("*.pt"))
    for p in candidates:
        if p.name.lower() == "sam3.pt":
            return p
    return candidates[0] if candidates else None


def _find_safetensors(directory: Path) -> Path | None:
    for p in directory.rglob("*.safetensors"):
        if "sam3" in p.name.lower() or p.name == "model.safetensors":
            return p
    files = list(directory.rglob("*.safetensors"))
    return files[0] if files else None


def safetensors_to_pt(src: Path, dst: Path) -> Path:
    import torch
    from safetensors.torch import load_file

    print(f"转换 safetensors → pt: {src} -> {dst}")
    state = load_file(str(src))
    torch.save(state, dst)
    return dst


def download_modelscope(out_dir: Path) -> Path:
    try:
        from modelscope import snapshot_download
    except ImportError as e:
        raise RuntimeError("请先安装: pip install modelscope") from e

    print("从 ModelScope 下载 facebook/sam3 （仅 sam3.pt）…")
    local = snapshot_download(
        "facebook/sam3",
        local_dir=str(out_dir / "modelscope_sam3"),
        # Ultralytics 需要 .pt；只下这一份，避免再下 3GB+ safetensors
        allow_patterns=["sam3.pt"],
    )
    local_path = Path(local)
    pt = _find_pt(local_path)
    if pt:
        return pt
    st = _find_safetensors(local_path)
    if st:
        return safetensors_to_pt(st, out_dir / "sam3_converted.pt")
    raise FileNotFoundError(f"ModelScope 目录中未找到权重: {local_path}")


def download_hf_mirror(out_dir: Path, repo_id: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError("请先安装: pip install huggingface_hub") from e

    print(f"从 HuggingFace 镜像下载 {repo_id} …")
    local = snapshot_download(
        repo_id=repo_id,
        local_dir=str(out_dir / f"hf_{repo_id.replace('/', '_')}"),
        local_dir_use_symlinks=False,
    )
    local_path = Path(local)
    pt = _find_pt(local_path)
    if pt:
        return pt
    st = _find_safetensors(local_path)
    if st:
        return safetensors_to_pt(st, out_dir / "sam3_converted.pt")
    raise FileNotFoundError(f"镜像目录中未找到权重: {local_path}")


def download_weight(
    output: str | Path | None = None,
    source: str = "auto",
    hf_repo: str = "AEmotionStudio/sam3",
) -> Path:
    """下载 sam3.pt 到指定路径，返回最终文件路径。"""
    output = Path(output or (ROOT / "sam3.pt")).resolve()
    if output.exists() and output.stat().st_size > 1_000_000:
        return output

    cache = ROOT / ".weights_cache"
    cache.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    weight: Path | None = None
    sources = ["modelscope", "hf-mirror"] if source == "auto" else [source]

    for src in sources:
        try:
            if src == "modelscope":
                weight = download_modelscope(cache)
            else:
                weight = download_hf_mirror(cache, hf_repo)
            break
        except Exception as e:
            errors.append(f"[{src}] {e}")

    if weight is None:
        raise RuntimeError(
            "所有下载源均失败:\n- "
            + "\n- ".join(errors)
            + "\n\n手动下载:\n"
            "  ModelScope: https://www.modelscope.cn/models/facebook/sam3/files\n"
            "  HF 镜像:    https://huggingface.co/AEmotionStudio/sam3\n"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    if weight.resolve() != output.resolve():
        shutil.copy2(weight, output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 SAM3 权重（免 HF 申请）")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=str(ROOT / "sam3.pt"),
        help="最终 sam3.pt 保存路径",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "modelscope", "hf-mirror"],
        default="auto",
        help="下载源",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default="AEmotionStudio/sam3",
        help="无门槛 HF 镜像 repo（仅 --source hf-mirror / auto 回退时）",
    )
    args = parser.parse_args()

    try:
        path = download_weight(args.output, source=args.source, hf_repo=args.hf_repo)
    except Exception as e:
        raise SystemExit(str(e)) from e

    size_gb = path.stat().st_size / 1e9
    print(f"完成: {path} ({size_gb:.2f} GB)")
    print("在 config.yaml 中设置: model.path: sam3.pt")


if __name__ == "__main__":
    main()
