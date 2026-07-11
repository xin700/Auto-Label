"""从视频按目标帧率抽帧。"""

from __future__ import annotations

from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv"}


def list_videos(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"视频目录不存在: {root}")
    return [p for p in sorted(root.rglob("*")) if p.suffix.lower() in VIDEO_EXTS and p.is_file()]


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    fps: float = 10.0,
    image_format: str = "jpg",
    jpeg_quality: int = 95,
    max_frames: int | None = None,
    prefix: str | None = None,
) -> list[Path]:
    """
    按目标 fps 抽帧保存为图片。

    例如源视频 30fps、目标 10fps → 每隔 3 帧取 1 帧。
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 1e-3:
        src_fps = 30.0
    # 每隔多少源帧取一帧
    step = max(1, int(round(src_fps / max(fps, 1e-3))))
    stem = prefix or video_path.stem
    ext = image_format.lstrip(".").lower()
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality] if ext in {"jpg", "jpeg"} else []

    saved: list[Path] = []
    frame_idx = 0
    kept = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            out_name = f"{stem}_f{frame_idx:06d}.{ext}"
            out_path = output_dir / out_name
            if not cv2.imwrite(str(out_path), frame, encode_params):
                cap.release()
                raise RuntimeError(f"写帧失败: {out_path}")
            saved.append(out_path)
            kept += 1
            if max_frames is not None and kept >= max_frames:
                break
        frame_idx += 1

    cap.release()
    return saved


def extract_videos_dir(
    videos_dir: str | Path,
    output_dir: str | Path,
    fps: float = 10.0,
    image_format: str = "jpg",
    max_frames_per_video: int | None = None,
    clear_output: bool = False,
) -> list[Path]:
    """批量抽取目录下所有视频帧。每个视频写入独立子目录，避免同名冲突。"""
    videos_dir = Path(videos_dir)
    output_dir = Path(output_dir)
    if clear_output and output_dir.exists():
        import shutil

        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_frames: list[Path] = []
    for video in list_videos(videos_dir):
        sub = output_dir / video.stem
        frames = extract_frames(
            video,
            sub,
            fps=fps,
            image_format=image_format,
            max_frames=max_frames_per_video,
            prefix=video.stem,
        )
        all_frames.extend(frames)
        print(f"[抽帧] {video.name}: {len(frames)} 帧 → {sub}")
    return all_frames
