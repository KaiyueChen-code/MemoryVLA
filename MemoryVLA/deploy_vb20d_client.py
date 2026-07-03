#!/usr/bin/env python3
"""MemoryVLA websocket policy client for VB bimanual 20D deployment.

This client connects to the robot-side websocket bridge implemented in
`vb_robot_server/deploy_scripts/bimanual_vb_online.py`.

Deployment shape:
    robot server publishes obs_dict
        -> this client runs MemoryVLA inference
        -> this client returns an action chunk with shape (H, 20)

Use `--dry-run_zero_action` first to validate websocket/config/start/stop flow
without loading the large model.
"""

from __future__ import annotations

import argparse
import functools
import ipaddress
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import msgpack
import numpy as np
from PIL import Image
from websockets.exceptions import InvalidStatus
from websockets.sync.client import ClientConnection, connect


ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _unpack_array(obj: dict[bytes, Any]) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


_Packer = functools.partial(msgpack.Packer, default=_pack_array)
_unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


_TUNNEL_HOST_SUFFIXES = (
    "ngrok-free.dev",
    "ngrok-free.app",
    "ngrok.app",
    "ngrok.io",
    "trycloudflare.com",
    "loca.lt",
    "localtunnel.me",
    "serveo.net",
    "localhost.run",
)


def _is_local_address(host: str | None) -> bool:
    if host is None:
        return False
    normalized_host = host.rstrip(".").lower()
    if normalized_host == "localhost" or normalized_host.endswith(".local"):
        return True
    try:
        address = ipaddress.ip_address(normalized_host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private or address.is_link_local


def _is_tunnel_host(host: str | None) -> bool:
    if host is None:
        return False
    normalized_host = host.rstrip(".").lower()
    return any(
        normalized_host == suffix or normalized_host.endswith(f".{suffix}") for suffix in _TUNNEL_HOST_SUFFIXES
    )


def _to_websocket_scheme(scheme: str, host: str | None) -> str:
    if scheme in ("ws", "wss"):
        return scheme
    if scheme == "http":
        return "ws"
    if scheme == "https":
        return "wss"
    if scheme == "":
        return "wss" if _is_tunnel_host(host) else "ws"
    raise ValueError(f"Unsupported websocket address scheme: {scheme!r}")


def _build_ws_uri(address: str, port: str | int = "26421", add_port: bool | None = None) -> str:
    raw_address = str(address).strip()
    if not raw_address:
        raise ValueError("Robot websocket address must not be empty.")

    has_scheme = "://" in raw_address
    parsed = urlsplit(raw_address if has_scheme else f"//{raw_address}")
    host = parsed.hostname
    if host is None:
        raise ValueError(f"Invalid robot websocket address: {address!r}")

    specified_port = parsed.port
    scheme = _to_websocket_scheme(parsed.scheme, host)

    if add_port is None:
        should_add_port = specified_port is None and not _is_tunnel_host(host)
        if has_scheme and not _is_local_address(host):
            should_add_port = False
    else:
        should_add_port = bool(add_port) and specified_port is None

    netloc = parsed.netloc
    if should_add_port:
        netloc = f"{netloc}:{int(port)}"

    return urlunsplit((scheme, netloc, parsed.path, parsed.query, parsed.fragment))


class InterfaceClient:
    """Persistent websocket client for the VB robot bridge."""

    def __init__(
        self,
        ip: str = "127.0.0.1",
        port: str | int = "26421",
        token: str | None = None,
        add_port: bool | None = None,
    ) -> None:
        self._uri = _build_ws_uri(ip, port, add_port=add_port)
        self._token = None if token is None else str(token)
        self._packer = _Packer()
        self._ws = self._connect()
        self._expect_hello()

    def _connect(self) -> ClientConnection:
        while True:
            try:
                return connect(
                    self._uri,
                    additional_headers=self._build_headers(),
                    compression=None,
                    max_size=None,
                    ping_interval=None,
                )
            except OSError as exc:
                print(f"[client] connect to {self._uri} failed: {exc!r}")
                time.sleep(1.0)
            except InvalidStatus as exc:
                raise RuntimeError(
                    f"Robot websocket handshake rejected with status {exc.response.status_code}. "
                    "Check --token and robot token file."
                ) from exc

    def _build_headers(self) -> dict[str, str] | None:
        if self._token is None:
            return None
        return {"Authorization": f"Bearer {self._token}"}

    def _send_message(self, message: dict[str, Any]) -> None:
        self._ws.send(self._packer.pack(message))

    def _recv_message(self, timeout: float | None = None) -> dict[str, Any]:
        raw_message = self._ws.recv(timeout=timeout)
        if isinstance(raw_message, str):
            raise RuntimeError("Robot bridge expects binary websocket frames.")
        return _unpackb(raw_message)

    def _expect_hello(self) -> None:
        message = self._recv_message(timeout=10.0)
        if message.get("type") != "hello":
            raise RuntimeError(f"Unexpected initial robot bridge message: {message}")

    def send_config(self, config: dict[str, Any]) -> None:
        self._send_message({"type": "config", "config": config})

    def send_state(self, state: str) -> None:
        self._send_message({"type": "state", "state": state})

    def recv_obs(self, timeout: float | None = None) -> tuple[int, dict[str, Any]]:
        message = self._recv_message(timeout=timeout)
        if message.get("type") != "obs":
            raise RuntimeError(f"Unexpected robot bridge message while waiting for obs: {message}")
        return int(message["obs_seq"]), message["obs"]

    def send_action(self, action: np.ndarray, obs_seq: int) -> None:
        self._send_message({"type": "action", "obs_seq": int(obs_seq), "action": action})

    def close(self) -> None:
        self._ws.close()


def _to_uint8_rgb(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB image, got {arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def _make_policy_image(obs: dict[str, Any], image_mode: str = "stitched") -> Image.Image:
    if image_mode == "stitched":
        left = _to_uint8_rgb(obs["observation.images.camera0"])
        right = _to_uint8_rgb(obs["observation.images.camera1"])
        image = np.concatenate([left, right], axis=1)
    elif image_mode == "left":
        image = _to_uint8_rgb(obs["observation.images.camera0"])
    elif image_mode == "right":
        image = _to_uint8_rgb(obs["observation.images.camera1"])
    else:
        raise ValueError(f"Unsupported image_mode={image_mode!r}")
    return Image.fromarray(image, mode="RGB")


def _validate_obs(obs: dict[str, Any], expected_state_dim: int) -> None:
    for key in ("observation.images.camera0", "observation.images.camera1", "observation.state", "task"):
        if key not in obs:
            raise KeyError(f"Robot obs is missing required key: {key}")
    state = np.asarray(obs["observation.state"], dtype=np.float32).reshape(-1)
    if state.shape[0] != expected_state_dim:
        raise ValueError(f"Expected observation.state dim {expected_state_dim}, got {state.shape[0]}")
    if not np.all(np.isfinite(state)):
        raise ValueError("observation.state contains NaN or Inf")


class MemoryVLAPolicy:
    def __init__(
        self,
        checkpoint: str | Path,
        unnorm_key: str = "custom_finetuning",
        image_mode: str = "stitched",
        action_horizon: int = 8,
        cfg_scale: float = 1.5,
        use_ddim: bool = True,
        num_ddim_steps: int = 10,
        use_bf16: bool = False,
        action_model_type: str = "DiT-S",
        action_dim: int = 20,
        future_action_window_size: int = 7,
    ) -> None:
        import torch
        from vla import load_vla

        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing MemoryVLA checkpoint: {checkpoint}")

        self.unnorm_key = unnorm_key
        self.image_mode = image_mode
        self.action_horizon = int(action_horizon)
        self.cfg_scale = float(cfg_scale)
        self.use_ddim = bool(use_ddim)
        self.num_ddim_steps = int(num_ddim_steps)
        self.action_dim = int(action_dim)
        self._is_first = True

        self.vla = load_vla(
            model_id_or_path=checkpoint,
            load_for_training=False,
            action_model_type=action_model_type,
            action_dim=self.action_dim,
            future_action_window_size=future_action_window_size,
        )
        self.vla = self.vla.to("cuda").eval()
        if use_bf16:
            self.vla = self.vla.to(torch.bfloat16)
        else:
            self.vla = self.vla.to(torch.float32)

    def reset(self) -> None:
        self._is_first = True

    def infer(self, obs: dict[str, Any]) -> np.ndarray:
        image = _make_policy_image(obs, image_mode=self.image_mode)
        instruction = str(obs.get("task") or "")
        episode_first_frame = "True" if self._is_first else "False"
        self._is_first = False

        actions, _normalized_actions = self.vla.predict_action(
            image=image,
            instruction=instruction,
            unnorm_key=self.unnorm_key,
            cfg_scale=self.cfg_scale,
            use_ddim=self.use_ddim,
            num_ddim_steps=self.num_ddim_steps,
            episode_first_frame=episode_first_frame,
        )
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected MemoryVLA action dim {self.action_dim}, got {actions.shape}")
        return actions[: self.action_horizon]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MemoryVLA bimanual 20D websocket policy client.")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to MemoryVLA checkpoint .pt.")
    parser.add_argument("--unnorm_key", type=str, default="custom_finetuning")
    parser.add_argument("--image_mode", choices=["stitched", "left", "right"], default="stitched")
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--cfg_scale", type=float, default=1.5)
    parser.add_argument("--use_ddim", action="store_true", default=True)
    parser.add_argument("--num_ddim_steps", type=int, default=10)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--dry-run_zero_action", action="store_true")
    parser.add_argument("--action_model_type", choices=["DiT-S", "DiT-B", "DiT-L"], default="DiT-S")
    parser.add_argument("--action_dim", type=int, default=20)
    parser.add_argument("--future_action_window_size", type=int, default=7)

    parser.add_argument("--data_type", default="vision", choices=["vision", "vitac"])
    parser.add_argument("--language_prompt", default="Pour the black powder into the mortar and grind.")
    parser.add_argument("--control_frequency", type=float, default=5.0)
    parser.add_argument("--controller_frequency", type=float, default=80.0)
    parser.add_argument("--single_arm_mode", action="store_true")
    parser.add_argument("--no_state_obs_mode", action="store_true")

    parser.add_argument("--ip", default="127.0.0.1", help="Robot websocket host, URL, or tunnel address.")
    parser.add_argument("--port", default="26421")
    parser.add_argument("--add-port", dest="add_port", action="store_true", default=None)
    parser.add_argument("--no-add-port", dest="add_port", action="store_false")
    parser.add_argument("--token", default="123")
    parser.add_argument("--auto_start", action="store_true", help="Start immediately without pressing Enter.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    arm_num = 1 if args.single_arm_mode else 2
    action_dim = arm_num * 10
    state_dim = arm_num if args.no_state_obs_mode else (arm_num * 7 + (6 if arm_num >= 2 else 0))
    if args.action_dim != action_dim:
        raise ValueError(
            f"--action_dim={args.action_dim} is inconsistent with the robot mode action dim {action_dim}. "
            "Use 20 for bimanual mode or 10 for --single_arm_mode."
        )

    if args.dry_run_zero_action:
        policy = None
        print("[MemoryVLA client] dry-run_zero_action enabled; sending zero actions.")
    else:
        policy = MemoryVLAPolicy(
            checkpoint=args.checkpoint,
            unnorm_key=args.unnorm_key,
            image_mode=args.image_mode,
            action_horizon=args.action_horizon,
            cfg_scale=args.cfg_scale,
            use_ddim=args.use_ddim,
            num_ddim_steps=args.num_ddim_steps,
            use_bf16=args.use_bf16,
            action_model_type=args.action_model_type,
            action_dim=args.action_dim,
            future_action_window_size=args.future_action_window_size,
        )

    client = InterfaceClient(args.ip, args.port, token=args.token, add_port=args.add_port)
    config_dict = {
        "data_type": args.data_type,
        "language_prompt": args.language_prompt,
        "control_frequency": args.control_frequency,
        "controller_frequency": args.controller_frequency,
        "single_arm_mode": args.single_arm_mode,
        "no_state_obs_mode": args.no_state_obs_mode,
        "steps_per_inference": args.action_horizon,
        "action_horizon": args.action_horizon,
    }
    client.send_config(config_dict)

    print("[MemoryVLA client] connected.")
    print("  action_horizon:", args.action_horizon)
    print("  action_dim    :", action_dim)
    print("  state_dim     :", state_dim)
    print("  image_mode    :", args.image_mode)
    print("  data_type     :", args.data_type)
    print("  action_model  :", args.action_model_type)
    print("  future_window :", args.future_action_window_size)

    obs_seq, obs = client.recv_obs()
    _validate_obs(obs, expected_state_dim=state_dim)
    if policy is not None:
        print("[MemoryVLA client] warming up MemoryVLA inference...")
        policy.reset()
        warmup_start = time.monotonic()
        warmup_actions = policy.infer(obs)
        print(
            "[MemoryVLA client] warmup done: "
            f"action_shape={tuple(warmup_actions.shape)} "
            f"time_ms={(time.monotonic() - warmup_start) * 1000.0:.1f}"
        )
        policy.reset()

    if args.auto_start:
        print("[MemoryVLA client] auto_start enabled.")
    else:
        input("Press Enter to send start to robot server...")
    client.send_state("start")

    iter_idx = 0
    last_log = time.monotonic()
    try:
        while True:
            iter_idx += 1
            obs_seq, obs = client.recv_obs()
            _validate_obs(obs, expected_state_dim=state_dim)

            infer_start = time.monotonic()
            if policy is None:
                actions = np.zeros((args.action_horizon, action_dim), dtype=np.float32)
            else:
                actions = policy.infer(obs)
            infer_ms = (time.monotonic() - infer_start) * 1000.0

            if actions.shape[-1] != action_dim:
                raise ValueError(f"Expected action dim {action_dim}, got {actions.shape}")
            client.send_action(actions.astype(np.float32), obs_seq=obs_seq)

            now = time.monotonic()
            if now - last_log >= 2.0:
                print(
                    f"[MemoryVLA client] iter={iter_idx} obs_seq={obs_seq} "
                    f"action_shape={tuple(actions.shape)} infer_time_ms={infer_ms:.1f}"
                )
                last_log = now
    except KeyboardInterrupt:
        print("Interrupted; sending stop.")
        client.send_state("stop")
    finally:
        client.close()


if __name__ == "__main__":
    main()
