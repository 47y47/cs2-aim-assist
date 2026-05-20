# CS2 AI Aim Assist

YOLOv11n-based head detection aim assist for Counter-Strike 2, using OBS Virtual Camera for screen capture.

## Requirements

- **Python** 3.11 (3.14 alpha has C extension incompatibilities)
- **NVIDIA GPU** with CUDA (RTX 3060+ recommended)
- **OBS Studio** with Virtual Camera plugin enabled
- **Counter-Strike 2** running at 1920x1080

## Installation

```bash
pip install opencv-python ultralytics pydirectinput pynput pyyaml
```

## Usage

1. Start OBS Studio and enable **Virtual Camera** (Tools → VirtualCam → Start)
2. In OBS, add a **Game Capture** source pointing to CS2
3. Launch CS2 and enter a game
4. Run the aim assist:

```bash
python main.py
```

Or double-click `run.bat`.

## Controls

| Key | Action |
|-----|--------|
| **Mouse5** (side button) | Hold to aim |
| **F8** | Exit program |

## How It Works

```
OBS Virtual Camera (1920x1080)
    → Center-crop to 1080x1080
    → Resize to 640x640
    → YOLOv11n FP16 inference (CUDA)
    → Target locking (IoU tracking)
    → EMA smoothing
    → Mouse movement (SendInput)
```

## Configuration

Edit `config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sensitivity_scale` | 2.0 | Model pixels → mouse counts multiplier |
| `smoothness` | 0.4 | 0=instant, 1=very slow |
| `max_step_size` | 30 | Max mouse counts per frame |
| `dead_zone` | 4 | Stop when error < N pixels |
| `conf_threshold` | 0.25 | YOLO confidence threshold |

## Model

The default model `models/cs2_head_yolov11n.pt` was trained on a CS2 head dataset using YOLOv11n. The model runs at ~15-30ms inference time on RTX 4060 Laptop GPU (FP16).

Training scripts are in `training/`.

## Project Structure

```
game_aim_assist/
├── main.py              # Entry point
├── config.py            # Config dataclasses
├── config.yaml          # User configuration
├── run.bat              # Windows launch script
├── aimbot/              # Mouse driver
├── detector/            # YOLO inference engine
├── screen_capture/      # OBS Virtual Camera capture
├── utils/               # Hotkey manager, FPS meter
├── models/              # Trained YOLO models
├── training/            # Dataset download & training scripts
└── tests/               # Camera scanning utilities
```

## Troubleshooting

**No detections:** Ensure OBS Virtual Camera is started and Game Capture source is pointing to CS2.

**Mouse not moving:** CS2 raw input may block SendInput. Try disabling raw input in CS2 settings.

**Erratic mouse movement:** Adjust `smoothness` higher (e.g., 0.6) and `sensitivity_scale` lower.

**Python segfault on import:** You're likely using Python 3.14. Switch to Python 3.11.

## License

MIT

---

# CS2 AI 自瞄辅助 — 中文说明

基于 YOLOv11n 头部检测的 CS2 AI 自瞄辅助，通过 OBS 虚拟摄像机采集画面。

## 环境要求

- **Python** 3.11（3.14 alpha 版本有 C 扩展兼容性问题，会段错误）
- **NVIDIA 显卡**，支持 CUDA（推荐 RTX 3060 及以上）
- **OBS Studio**，需开启虚拟摄像机功能
- **CS2** 运行在 1920×1080 分辨率

## 安装

```bash
pip install opencv-python ultralytics pydirectinput pynput pyyaml
```

## 使用方法

1. 启动 OBS Studio，开启**虚拟摄像机**（工具 → 虚拟摄像机 → 启动）
2. OBS 中添加**游戏采集**源，指向 CS2 窗口
3. 启动 CS2，进入游戏
4. 运行自瞄：

```bash
python main.py
```

或直接双击 `run.bat`。

## 按键说明

| 按键 | 功能 |
|------|------|
| **鼠标侧键 Mouse5**（前进键） | 按住瞄准 |
| **F8** | 退出程序 |

## 工作流程

```
OBS 虚拟摄像机 (1920×1080)
    → 中心裁剪为 1080×1080
    → 缩放至 640×640
    → YOLOv11n FP16 推理 (CUDA)
    → 目标锁定 (IoU 跟踪)
    → 指数移动平均 (EMA) 平滑
    → 鼠标移动 (SendInput 相对位移)
```

## 参数配置

编辑 `config.yaml`：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `sensitivity_scale` | 2.0 | 模型像素 → 鼠标计数倍率 |
| `smoothness` | 0.4 | 0=瞬间到位, 1=非常缓慢 |
| `max_step_size` | 30 | 每帧最大鼠标移动量 |
| `dead_zone` | 4 | 误差小于此像素值时停止移动 |
| `conf_threshold` | 0.25 | YOLO 检测置信度阈值 |

## 模型说明

默认模型 `models/cs2_head_yolov11n.pt` 使用 YOLOv11n 在 CS2 头部数据集上训练。在 RTX 4060 Laptop GPU 上推理时间约 15-30ms（FP16）。

训练脚本位于 `training/` 目录。

## 项目结构

```
game_aim_assist/
├── main.py              # 主程序入口
├── config.py            # 配置数据类
├── config.yaml          # 用户配置文件
├── run.bat              # Windows 启动脚本
├── aimbot/              # 鼠标驱动
├── detector/            # YOLO 推理引擎
├── screen_capture/      # OBS 虚拟摄像机采集
├── utils/               # 热键管理、FPS 计
├── models/              # 训练好的 YOLO 模型
├── training/            # 数据集下载与训练脚本
└── tests/               # 摄像头扫描工具
```

## 常见问题

**检测不到目标：** 确保 OBS 虚拟摄像机已启动，游戏采集源正确指向 CS2。

**鼠标不动：** CS2 的原始输入可能拦截了 SendInput。尝试在 CS2 设置中关闭原始输入。

**鼠标乱抖：** 调高 `smoothness`（如 0.6），降低 `sensitivity_scale`。

**Python 段错误：** 很可能使用了 Python 3.14。请切换到 Python 3.11。

## 许可证

MIT
