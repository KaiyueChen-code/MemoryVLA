#!/usr/bin/env python3
"""
实时预览相机图像脚本
相机设备路径与图像参数默认来自 policy/src/openpi/training/config.py → DATA_CONVERT_CONFIG
（与 00_get_data.py 一致）。

有 GUI 时：按 Q 退出。
无 GUI（opencv-python-headless 等）：自动将左右拼接图写入 --output 指定路径，
  用系统图片查看器打开该文件可刷新查看；Ctrl+C 退出。
仅测单手：python preview_cameras.py --single --hand right
"""
import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "policy" / "src"))

from utils.camera_device import V4L2Camera
from openpi.training.config import DATA_CONVERT_CONFIG, data_convert_config_to_recorder_omegaconf

# 兼容尚未配置 udev 软链接的场景：稳定路径不存在时回退到旧 video 节点。
LEGACY_CAMERA_PATHS: Dict[str, str] = {
    "left_hand": "/dev/video2",
    "right_hand": "/dev/video4",
}


def opencv_highgui_available() -> bool:
    """OpenCV 是否带 highgui（cv2.imshow 可用）。headless 或异常安装会返回 False。"""
    if not hasattr(cv2, "imshow") or not hasattr(cv2, "waitKey"):
        return False
    try:
        cv2.imshow("__vb_gui_probe__", np.zeros((8, 8, 3), dtype=np.uint8))
        cv2.waitKey(1)
        if hasattr(cv2, "destroyWindow"):
            cv2.destroyWindow("__vb_gui_probe__")
        elif hasattr(cv2, "destroyAllWindows"):
            cv2.destroyAllWindows()
        return True
    except Exception:
        try:
            if hasattr(cv2, "destroyAllWindows"):
                cv2.destroyAllWindows()
        except Exception:
            pass
        return False


def stack_frames_horizontal(
    frames: Dict[str, np.ndarray], key_order: Optional[list] = None
) -> Optional[np.ndarray]:
    """将多路帧按宽度拼接，高度对齐到最大高度。"""
    if not frames:
        return None
    order = key_order if key_order is not None else list(frames.keys())
    imgs = [frames[k] for k in order if k in frames]
    if not imgs:
        return None
    h_max = max(im.shape[0] for im in imgs)
    resized = []
    for im in imgs:
        if im.shape[0] != h_max:
            scale = h_max / float(im.shape[0])
            w = max(1, int(im.shape[1] * scale))
            resized.append(cv2.resize(im, (w, h_max)))
        else:
            resized.append(im)
    return np.hstack(resized)


class CameraConfig:
    def __init__(
        self,
        name: str,
        path: str,
        format: str,
        width: int,
        height: int,
        auto_exposure: int = 1,
        brightness: int = 0,
        gain: int = 100,
        gamma: int = 100,
        exposure: Optional[int] = None,
        auto_white_balance: int = 1,
        wb_temperature: Optional[int] = None,
    ):
        self.name = name
        self.path = path
        self.format = format
        self.width = width
        self.height = height
        self.auto_exposure = auto_exposure
        self.brightness = brightness
        self.gain = gain
        self.gamma = gamma
        self.exposure = exposure
        self.auto_white_balance = auto_white_balance
        self.wb_temperature = wb_temperature


class CameraPreview:
    """实时预览相机图像"""

    def __init__(
        self,
        *,
        config=None,
        use_gui: Optional[bool] = None,
        headless_output: Path = Path("/tmp/vb_camera_preview.jpg"),
        headless_interval: float = 0.15,
        headless_max_width: int = 2400,
        task_type: Optional[str] = None,
        single_hand_side: Optional[str] = None,
    ):
        self._config = (
            config
            if config is not None
            else data_convert_config_to_recorder_omegaconf(DATA_CONVERT_CONFIG)
        )
        self._preview_task_type = (
            task_type if task_type is not None else self._config.task.type
        )
        self._preview_single_side = (
            single_hand_side
            if single_hand_side is not None
            else getattr(self._config.task, "single_hand_side", "left")
        )
        self.cameras: Dict[str, CameraConfig] = self._load_cameras()
        self.camera_instances: Dict[str, V4L2Camera] = {}
        self.running = True
        if use_gui is None:
            self.use_gui = opencv_highgui_available()
        else:
            self.use_gui = use_gui
        self.headless_output = headless_output
        self.headless_interval = max(0.05, headless_interval)
        self.headless_max_width = headless_max_width
        self._last_headless_save = 0.0
        self._reader_threads: list[threading.Thread] = []
        self._stop_readers = threading.Event()
        self._latest_lock = threading.Lock()
        self._latest_frames: Dict[str, np.ndarray] = {}
        self._fps_lock = threading.Lock()
        self._fps_tick: Dict[str, int] = {}

    def _load_cameras(self) -> Dict[str, CameraConfig]:
        """从 config.py (DATA_CONVERT_CONFIG) 加载相机配置"""
        cam_cfg = self._config.recorder.camera
        paths_cfg = self._config.recorder.camera_paths
        task_type = self._preview_task_type
        single_side = self._preview_single_side

        settings = {
            "format": getattr(cam_cfg, "format", "MJPG"),
            "width": cam_cfg.width,
            "height": cam_cfg.height,
            "auto_exposure": getattr(cam_cfg, "auto_exposure", 1),
            "exposure": getattr(cam_cfg, "exposure", None),
            "auto_white_balance": getattr(cam_cfg, "auto_white_balance", 1),
            "wb_temperature": getattr(cam_cfg, "wb_temperature", None),
            "brightness": getattr(cam_cfg, "brightness", 0),
            "gain": getattr(cam_cfg, "gain", 100),
            "gamma": getattr(cam_cfg, "gamma", 100),
        }

        if task_type == "single":
            paths = {f"{single_side}_hand": paths_cfg[f"{single_side}_hand"]}
        else:
            paths = {
                "left_hand": paths_cfg.left_hand,
                "right_hand": paths_cfg.right_hand,
            }

        cameras = {}
        for name, path in paths.items():
            fallback = LEGACY_CAMERA_PATHS.get(name)
            resolved_path = path
            if not Path(path).exists() and fallback and Path(fallback).exists():
                print(f"[CONFIG] {name}: {path} 不存在，回退到 {fallback}")
                resolved_path = fallback
            cameras[name] = CameraConfig(name=name, path=path, **settings)
            cameras[name].path = resolved_path
            print(
                f"[CONFIG] {name}: {resolved_path} "
                f"({settings['width']}x{settings['height']}) [config.py]"
            )

        return cameras

    def _init_camera(self, config: CameraConfig) -> Optional[V4L2Camera]:
        """初始化单个相机"""
        try:
            camera = V4L2Camera(
                device_path=config.path,
                format=config.format,
                width=config.width,
                height=config.height,
            )
            camera.set_white_balance(
                auto=(config.auto_white_balance == 1), 
                temperature=config.wb_temperature
            )
            camera.set_exposure(
                auto=(config.auto_exposure == 1), 
                exposure_time=config.exposure
            )
            camera.set_brightness(brightness=config.brightness)
            camera.set_gain(config.gain)
            camera.set_gamma(gamma=config.gamma)

            print(f"[CAM] {config.name} 初始化成功: {config.width}x{config.height}")
            return camera
        except Exception as e:
            print(f"[ERROR] {config.name} 初始化失败: {e}")
            return None

    def start(self):
        """启动所有相机"""
        for name, config in self.cameras.items():
            camera = self._init_camera(config)
            if camera:
                self.camera_instances[name] = camera

        if not self.camera_instances:
            print("[ERROR] 没有可用的相机!")
            return False
        return True

    def _reader_loop(self, name: str, camera: V4L2Camera) -> None:
        """每路相机独立线程读帧，避免双目时一路解码阻塞导致另一路 V4L2 缓冲溢出、select 永久超时。"""
        fails = 0
        while not self._stop_readers.is_set():
            ret, frame = camera.read()
            if ret and frame is not None:
                fails = 0
                with self._latest_lock:
                    self._latest_frames[name] = frame
                with self._fps_lock:
                    self._fps_tick[name] = self._fps_tick.get(name, 0) + 1
            else:
                fails += 1
                time.sleep(0.02 if fails > 50 else 0.002)

    def run(self):
        """主循环：实时显示图像"""
        print("\n" + "=" * 50)
        print("  相机实时预览")
        print("=" * 50)
        if self.use_gui:
            print("  按 [Q] 退出")
        else:
            print("  无 GUI：拼接图写入", self.headless_output)
            print("  可用图片查看器打开该文件并开启自动刷新；Ctrl+C 退出")
        print("=" * 50 + "\n")

        if not self.start():
            return

        if not self.use_gui:
            print(
                "[INFO] 已检测到无 highgui（例如 opencv-python-headless），"
                "与本脚本默认用法一致：拼接图见 --output。"
                "仅当需要 cv2.imshow 弹窗时，再单独考虑完整版 opencv-python（勿与 headless 同时装）。\n"
            )

        fps_counters = {name: 0 for name in self.camera_instances}
        fps_timers = {name: time.time() for name in self.camera_instances}
        fps_values = {name: 0.0 for name in self.camera_instances}
        key_order = list(self.camera_instances.keys())
        use_reader_threads = len(self.camera_instances) > 1
        if use_reader_threads:
            print(
                "[INFO] 双目模式：每路相机使用独立读线程，避免高分辨率 MJPEG 顺序读饿死第二路。\n"
            )
            self._stop_readers.clear()
            self._latest_frames.clear()
            with self._fps_lock:
                self._fps_tick = {name: 0 for name in self.camera_instances}
            for name, camera in self.camera_instances.items():
                t = threading.Thread(
                    target=self._reader_loop,
                    args=(name, camera),
                    name=f"vb_cam_reader_{name}",
                    daemon=True,
                )
                t.start()
                self._reader_threads.append(t)

        try:
            while self.running:
                frames: Dict[str, np.ndarray] = {}
                if use_reader_threads:
                    with self._latest_lock:
                        frames = {k: v.copy() for k, v in self._latest_frames.items()}
                    now = time.time()
                    for name in self.camera_instances:
                        elapsed = now - fps_timers[name]
                        if elapsed >= 1.0:
                            with self._fps_lock:
                                tick = self._fps_tick.get(name, 0)
                                self._fps_tick[name] = 0
                            fps_values[name] = tick / elapsed if elapsed > 0 else 0.0
                            fps_timers[name] = now
                else:
                    for name, camera in self.camera_instances.items():
                        ret, frame = camera.read()
                        if ret and frame is not None:
                            frames[name] = frame
                            fps_counters[name] += 1
                            now = time.time()
                            elapsed = now - fps_timers[name]
                            if elapsed >= 1.0:
                                fps_values[name] = fps_counters[name] / elapsed
                                fps_counters[name] = 0
                                fps_timers[name] = now

                if self.use_gui:
                    # 显示图像
                    for name, frame in frames.items():
                        # 在图像上显示FPS
                        display_frame = frame.copy()
                        fps_text = f"FPS: {fps_values[name]:.1f}"
                        cv2.putText(
                            display_frame, fps_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                        )
                        
                        # 缩放显示（如果图像太大）
                        h, w = display_frame.shape[:2]
                        max_display_width = 3000
                        if w > max_display_width:
                            scale = max_display_width / w
                            display_frame = cv2.resize(
                                display_frame, 
                                (int(w * scale), int(h * scale))
                            )
                        
                        cv2.imshow(name, display_frame)

                    # 检查按键
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == ord('Q'):
                        print("\n[EXIT] 用户退出")
                        self.running = False
                else:
                    # 无 GUI：拼接后写入 JPEG
                    now = time.time()
                    if now - self._last_headless_save >= self.headless_interval and frames:
                        annotated = {}
                        for name, frame in frames.items():
                            display_frame = frame.copy()
                            fps_text = f"{name} FPS:{fps_values[name]:.1f}"
                            cv2.putText(
                                display_frame, fps_text, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
                            )
                            annotated[name] = display_frame
                        stacked = stack_frames_horizontal(annotated, key_order=key_order)
                        if stacked is not None:
                            h, w = stacked.shape[:2]
                            if w > self.headless_max_width:
                                scale = self.headless_max_width / float(w)
                                stacked = cv2.resize(
                                    stacked,
                                    (int(w * scale), max(1, int(h * scale))),
                                )
                            cv2.putText(
                                stacked,
                                "HEADLESS preview (opencv without GUI)",
                                (10, stacked.shape[0] - 16),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 165, 255),
                                2,
                            )
                            out_path = Path(self.headless_output)
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            ok = cv2.imwrite(str(out_path), stacked)
                            if ok:
                                self._last_headless_save = now
                            else:
                                print(f"[WARN] 无法写入 {out_path}")

        except KeyboardInterrupt:
            print("\n[EXIT] Ctrl+C 退出")
        finally:
            self.cleanup()

    def cleanup(self):
        """清理资源"""
        self._stop_readers.set()
        for t in self._reader_threads:
            t.join(timeout=5.0)
        self._reader_threads.clear()

        for name, camera in self.camera_instances.items():
            try:
                camera.release()
                print(f"[CAM] {name} 已释放")
            except Exception as e:
                print(f"[ERROR] 释放 {name} 失败: {e}")
        
        if getattr(self, "use_gui", False):
            try:
                if hasattr(cv2, "destroyAllWindows"):
                    cv2.destroyAllWindows()
            except Exception:
                pass
        print("[EXIT] 预览结束")


def main():
    parser = argparse.ArgumentParser(description="实时预览相机图像")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="强制无窗口模式：将拼接图写入 --output（即使已安装带 GUI 的 OpenCV）",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="强制尝试弹窗（若 OpenCV 无 highgui 则会报错）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/tmp/vb_camera_preview.jpg",
        help="无窗口模式下周期性写入的 JPEG 路径",
    )
    parser.add_argument(
        "--headless-interval",
        type=float,
        default=0.15,
        help="无窗口模式下写文件的间隔（秒）",
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="只打开一只手相机（覆盖 config.py 中的 task_type，与 --hand 配合）",
    )
    parser.add_argument(
        "--hand",
        choices=("left", "right"),
        default="left",
        help="与 --single 联用：预览左手或右手相机（默认 left）",
    )
    args = parser.parse_args()

    if args.headless and args.gui:
        print("[ERROR] 不能同时指定 --headless 与 --gui")
        return

    use_gui: Optional[bool]
    if args.headless:
        use_gui = False
    elif args.gui:
        use_gui = True
    else:
        use_gui = None

    try:
        preview = CameraPreview(
            use_gui=use_gui,
            headless_output=Path(args.output),
            headless_interval=args.headless_interval,
            task_type="single" if args.single else None,
            single_hand_side=args.hand if args.single else None,
        )
        preview.run()
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
