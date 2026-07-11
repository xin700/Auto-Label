"""路径选择等桌面端小工具。"""

from __future__ import annotations


def pick_directory(title: str = "选择文件夹") -> str | None:
    """弹出系统文件夹选择框。无 GUI / 远程环境返回 None。"""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    try:
        path = filedialog.askdirectory(title=title, mustexist=True)
    finally:
        root.destroy()
    return path or None
