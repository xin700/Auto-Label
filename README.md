# SAM3 Auto-Label

用**自然语言**描述目标类别，经 **Meta SAM3** 自动检测并打出矩形框，导出：

- **YOLO** 检测数据集（可直接训练）
- **Labelme** 工程（人工二段审阅后再转回 YOLO）

支持：多类别、视频自动抽帧、COCO 风格演示、任务中途停止、权重一键下载。

---

## 环境要求

| 项目 | 说明 |
|------|------|
| 系统 | Windows / Linux / macOS |
| Python | 3.10+（已在 3.13 验证） |
| GPU | 建议 NVIDIA ≥8GB（开 FP16）；可用 CPU（较慢） |
| 磁盘 | 权重约 3.5GB + 你的数据空间 |

---

## 快速开始（推荐 WebUI）

### 1. 安装依赖

```bash
cd Auto-Label
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
# source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
```

> `requirements.txt` 含 Ultralytics CLIP（git 依赖）。若 `clip` 报错：
>
> ```bash
> pip uninstall clip -y
> pip install git+https://github.com/ultralytics/CLIP.git
> ```

### 2. 一键启动

**Windows：** 双击 `start_webui.bat`

或任意系统：

```bash
python launch_webui.py
```

浏览器打开：http://localhost:8501

启动脚本会：

1. 创建 `data/` 目录结构  
2. 检查并安装缺失依赖  
3. 跳过 Streamlit 邮箱提示  
4. 若无 `sam3.pt`，尝试从 ModelScope 下载（免 HuggingFace 申请）  
5. 运行启动自检后打开 WebUI  

常用参数：

```bash
python launch_webui.py --port 8501
python launch_webui.py --skip-download     # 不自动下权重（可在页面内下载）
python launch_webui.py --skip-install
python launch_webui.py --no-browser
```

### 3. 下载权重（若启动时跳过）

**方式 A — WebUI：** 左侧「模型」→ **自动下载权重**（约 3.5GB）

**方式 B — 命令行：**

```bash
python scripts/download_sam3.py -o sam3.pt
```

**方式 C — 浏览器：**  
[ModelScope facebook/sam3](https://www.modelscope.cn/models/facebook/sam3/files) → 下载 `sam3.pt` 放到项目根目录  

> 官方 HuggingFace `facebook/sam3` 需申请，国内常被拒；优先 ModelScope 或页面内下载。

---

## 使用指南（WebUI）

界面四个页签：**快速演示** | **我的数据** | **审阅回写** | **帮助**

### A. 第一次：跑通演示（强烈建议）

1. 打开 **快速演示**
2. 选类别组合（如「街景多人多车」= person / bus / car）
3. 点 **一键运行演示**
4. 查看预览框与按类统计  

演示结果写入 `data/demo_yolo`、`data/demo_labelme`，**不会**清空你的正式数据集。

### B. 标注自己的数据

1. 把 **图片和/或视频** 放进 `data/input/`（可混合），或点路径旁 **浏览…** 选任意文件夹  
2. 打开 **我的数据**  
3. **① 多类别**：用预设填充，或在表格里改 `name`（YOLO 类名）与 `prompt`（发给 SAM3 的英文短短语）  
4. **② 路径**：确认输入目录；调抽帧 fps（默认 10）  
5. 可先点 **准备图片** 看抽帧结果  
6. **快速测试**（前 N 张）→ 调左侧 `conf`  
7. 勾选：  
   - 「我确认要全量标注」  
   - 「我确认清空并覆盖 YOLO / Labelme 输出目录」  
8. 点 **全量标注并导出**  

任务按 **每张图** 推进，可点 **停止任务** / **清除任务**。  
输入未变化时会 **跳过重复抽帧**。

| 输入目录内容 | 行为 |
|-------------|------|
| 只有图片 | 直接标注 |
| 只有视频 | 按 fps 抽帧后再标 |
| 图片 + 视频 | 原图保留 + 视频抽帧合并 |

### C. Labelme 人工审阅（二段）

自动导出后：

```bash
pip install labelme
labelme data/labelme_dataset
```

| 操作 | 快捷键 |
|------|--------|
| 下一张 / 上一张 | `D` / `A` |
| 保存 | `Ctrl+S`（建议开启 Auto Save） |
| 画矩形 | Create Rectangle，标签用 `classes.txt` 里的类名 |

**注意：** Labelme 只改同目录 `.json`，**不会**自动更新 YOLO。

审阅完成后：

1. WebUI → **审阅回写** → 勾选确认覆盖 → **Labelme → YOLO**  
2. 或命令行：

```bash
python scripts/labelme_to_yolo.py -i data/labelme_dataset -o data/yolo_dataset_reviewed
```

### D. 用 YOLO 训练

```bash
yolo detect train data=data/yolo_dataset/data.yaml model=yolo11n.pt epochs=100
# 或审阅后：
yolo detect train data=data/yolo_dataset_reviewed/data.yaml model=yolo11n.pt epochs=100
```

---

## 侧边栏参数说明

| 参数 | 含义 |
|------|------|
| 权重路径 | 默认项目根目录 `sam3.pt` |
| conf | 置信度阈值；误检多就调高 |
| NMS IoU | 重叠框抑制 |
| FP16 | 省显存、加速（推荐） |
| 设备 | GPU 填 `0`；CPU 填 `cpu` |
| 跳过空标图片 | 无检出框的图不写入导出目录 |

导出会 **先清空** 对应输出目录再写入，避免旧文件残留——故全量前有二次确认。

---

## 多类别怎么写

| name（YOLO） | prompt（SAM3，建议英文） |
|--------------|-------------------------|
| person | a person |
| bus | a bus |
| hard_hat | a yellow hard hat |

内置预设：街景演示、人物配饰、交通、室内、动物等。

---

## 命令行用法（可选）

复制配置：

```bash
# Windows
copy config.example.yaml config.yaml

# Linux / macOS
cp config.example.yaml config.yaml
```

```bash
# 一个输入目录（图/视频混合）
python annotate.py -c config.example.yaml --input data/input --preview 5

# 只抽帧/准备
python annotate.py -c config.example.yaml --input data/input --extract-only

# 跳过空标；默认会清空输出目录
python annotate.py -c config.example.yaml --input data/input --skip-empty
python annotate.py -c config.example.yaml --input data/input --no-clear
```

---

## 项目结构

```text
Auto-Label/
  start_webui.bat / start_webui.sh   # 一键启动
  launch_webui.py                    # 启动入口（依赖/权重/自检）
  app.py                             # Streamlit WebUI
  annotate.py                        # CLI
  config.example.yaml                # 配置示例（可复制为 config.yaml）
  requirements.txt
  src/
    annotator.py      # SAM3 文本标注
    media_scan.py     # 智能识别图片/视频
    video.py          # 抽帧
    exporter.py       # YOLO 导出
    labelme_io.py     # Labelme 导入导出
    presets.py        # COCO 预设与演示图
    paths.py          # 文件夹浏览
  scripts/
    download_sam3.py      # 权重下载
    labelme_to_yolo.py    # 审阅后转 YOLO
    smoke_check.py        # 启动自检
  data/
    input/            # ← 放你的图片/视频
    frames/           # 抽帧缓存
    yolo_dataset/     # YOLO 输出
    labelme_dataset/  # Labelme 审阅
```

仓库**不包含** `sam3.pt` 与用户数据，首次使用需下载权重并自行放入数据。

---

## 输出格式

**YOLO**

```text
yolo_dataset/
  images/train|val/
  labels/train|val/    # 每行: class_id x_center y_center width height（0~1）
  data.yaml
  meta.yaml
```

**Labelme**

```text
labelme_dataset/
  xxx.jpg
  xxx.json             # shape_type: rectangle
  classes.txt
```

---

## 常见问题

| 现象 | 处理 |
|------|------|
| 缺权重 / 下载慢 | WebUI 点「自动下载」或 ModelScope 手动下 `sam3.pt` |
| `SimpleTokenizer` 报错 | 重装 Ultralytics CLIP（见上文） |
| 显存不足 | 保持 FP16；降低分辨率或 conf |
| 演示图下载失败 | 需能访问 ultralytics.com；或跳过演示直接标自己的数据 |
| Labelme 改完 YOLO 没变 | 必须再走「审阅回写」或 `labelme_to_yolo.py` |
| 误清空 Labelme | 全量前需勾选覆盖确认；重要审阅结果请先备份 |

---

## 许可证说明

本工具代码可按仓库许可使用。SAM3 权重遵循 Meta **SAM License**，请遵守其使用条款。
