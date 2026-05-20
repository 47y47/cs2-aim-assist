"""Configuration loader from YAML."""
from dataclasses import dataclass, field
from pathlib import Path
import yaml

CONFIG_DIR = Path(__file__).parent


@dataclass
class CaptureConfig:
    obs_camera_index: int = 0
    screen_res: list = field(default_factory=lambda: [1920, 1080])
    center_crop: list = field(default_factory=lambda: [640, 640])
    target_fps: int = 60


@dataclass
class DetectionConfig:
    model_path: str = "models/cs2_head_yolov11n.pt"
    conf_threshold: float = 0.45
    iou_threshold: float = 0.45
    imgsz: int = 640
    device: str = "cuda:0"
    fp16: bool = True
    warmup_iterations: int = 10
    mask_regions: list = field(default_factory=list)


@dataclass
class AimbotConfig:
    fov_radius: int = 300
    strategy: str = "closest"
    sensitivity_scale: float = 1.0
    smoothness: float = 0.5
    max_step_size: int = 30
    dead_zone: int = 4


@dataclass
class OverlayConfig:
    fps_display: bool = True
    bbox_display: bool = True
    crosshair_color: list = field(default_factory=lambda: [0, 255, 0])
    target_color: list = field(default_factory=lambda: [0, 0, 255])
    detection_color: list = field(default_factory=lambda: [255, 255, 255])


@dataclass
class ProfilingConfig:
    show_terminal_fps: bool = True


@dataclass
class Config:
    enabled: bool = False
    aim_mode: str = "hold"
    hold_key: str = "x"
    toggle_key: str = "f2"
    exit_key: str = "f8"
    show_overlay: bool = True
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    aimbot: AimbotConfig = field(default_factory=AimbotConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)

    @classmethod
    def from_yaml(cls, path: Path = None) -> "Config":
        if path is None:
            path = CONFIG_DIR / "config.yaml"
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(
            enabled=data.get("enabled", False),
            aim_mode=data.get("aim_mode", "hold"),
            hold_key=data.get("hold_key", "x"),
            toggle_key=data.get("toggle_key", "f2"),
            exit_key=data.get("exit_key", "f8"),
            show_overlay=data.get("show_overlay", True),
            capture=CaptureConfig(**data.get("capture", {})),
            detection=DetectionConfig(**data.get("detection", {})),
            aimbot=AimbotConfig(**data.get("aimbot", {})),
            overlay=OverlayConfig(**data.get("overlay", {})),
            profiling=ProfilingConfig(**data.get("profiling", {})),
        )
