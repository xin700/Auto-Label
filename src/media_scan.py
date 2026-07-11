"""智能扫描输入目录：自动识别图片 / 视频并准备可标注图片列表。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .annotator import IMAGE_EXTS, list_images
from .video import VIDEO_EXTS, extract_frames, list_videos


@dataclass
class MediaScan:
    root: Path
    images: list[Path] = field(default_factory=list)
    videos: list[Path] = field(default_factory=list)

    @property
    def n_images(self) -> int:
        return len(self.images)

    @property
    def n_videos(self) -> int:
        return len(self.videos)

    @property
    def mode(self) -> str:
        if self.n_images and self.n_videos:
            return "mixed"
        if self.n_videos:
            return "video"
        if self.n_images:
            return "image"
        return "empty"

    @property
    def summary(self) -> str:
        if self.mode == "empty":
            return "未发现图片或视频"
        if self.mode == "image":
            return f"检测到 {self.n_images} 张图片（将直接标注）"
        if self.mode == "video":
            return f"检测到 {self.n_videos} 个视频（将自动抽帧）"
        return f"混合：{self.n_images} 张图片 + {self.n_videos} 个视频（图片保留，视频抽帧后合并）"


def scan_media_dir(directory: str | Path, recursive: bool = True) -> MediaScan:
    root = Path(directory)
    if not root.is_dir():
        return MediaScan(root=root)

    if recursive:
        files = [p for p in root.rglob("*") if p.is_file()]
    else:
        files = [p for p in root.iterdir() if p.is_file()]

    images = sorted(p for p in files if p.suffix.lower() in IMAGE_EXTS)
    videos = sorted(p for p in files if p.suffix.lower() in VIDEO_EXTS)
    return MediaScan(root=root, images=images, videos=videos)


def prepare_images(
    input_dir: str | Path,
    frames_dir: str | Path,
    fps: float = 10.0,
    max_frames_per_video: int | None = None,
    include_existing_images: bool = True,
    progress_callback=None,
) -> tuple[list[Path], MediaScan]:
    """
    根据目录内容自动准备待标注图片：
    - 纯图片 → 直接返回
    - 纯视频 → 抽帧到 frames_dir
    - 混合 → 保留原图 + 视频抽帧
    """
    scan = scan_media_dir(input_dir)
    if scan.mode == "empty":
        return [], scan

    if scan.mode == "image":
        return scan.images, scan

    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    collected: list[Path] = []

    if include_existing_images:
        collected.extend(scan.images)

    total_v = len(scan.videos)
    for i, video in enumerate(scan.videos):
        if progress_callback:
            progress_callback(i, total_v, video)
        sub = frames_dir / video.stem
        frames = extract_frames(
            video,
            sub,
            fps=fps,
            max_frames=max_frames_per_video,
            prefix=video.stem,
        )
        collected.extend(frames)
    if progress_callback and total_v:
        progress_callback(total_v, total_v, None)

    # 去重保序
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in collected:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique, scan
