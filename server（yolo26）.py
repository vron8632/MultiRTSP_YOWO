#!/usr/bin/env python3
"""多路RTSP WebRTC服务器 — CUDA硬解 → YOLO检测 → NVENC硬编码 → WebRTC

   环境变量: RTSP_FPS_CAP / YOLO_MODEL_PATH / YOLO_INTERVAL / YOLO_CONF / YOLO_TTL
"""
import asyncio
import concurrent.futures
import fractions
import json
import logging
import os
import threading
import time
from urllib.parse import quote, urlparse, urlunparse

import av
from av.codec.hwaccel import HWAccel, HWDeviceType
from aiohttp import web, WSMsgType
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from ultralytics import YOLO

# ═══════════════════════════════════════════════════════════════════
# NVENC GPU硬编码猴子补丁
# ═══════════════════════════════════════════════════════════════════
import aiortc.codecs.h264 as _h264


def _mk_codec(enc, name, frame, fmt, opts):
    c = av.CodecContext.create(name, "w")
    c.width, c.height = frame.width, frame.height
    c.bit_rate = enc.target_bitrate
    c.pix_fmt = fmt
    c.framerate = fractions.Fraction(30, 1)
    c.time_base = fractions.Fraction(1, 30)
    c.options = opts
    return c


def _encode_frame(self, frame, force_keyframe):
    if self.codec and (
        frame.width != self.codec.width
        or frame.height != self.codec.height
        or abs(self.target_bitrate - self.codec.bit_rate) / self.codec.bit_rate > 0.1
    ):
        self.buffer_data = b""
        self.buffer_pts = None
        self.codec = None

    frame.pict_type = (
        av.video.frame.PictureType.I if force_keyframe
        else av.video.frame.PictureType.NONE
    )

    if self.codec is None:
        fmt = frame.format.name
        try:
            self.codec = _mk_codec(self, "h264_nvenc", frame, fmt,
                                   {"preset": "p1", "tune": "ll", "rc": "cbr", "delay": "0"})
            logging.getLogger("rtsp_webrtc").info("✓ NVENC GPU硬编码 (格式=%s)", fmt)
        except Exception as e:
            logging.getLogger("rtsp_webrtc").warning("NVENC失败(%s)，降级 libx264", e)
            self.codec = _mk_codec(self, "libx264", frame, "yuv420p",
                                   {"preset": "ultrafast", "tune": "zerolatency", "profile": "baseline"})

    data = b"".join(bytes(p) for p in self.codec.encode(frame))
    if data:
        yield from _h264.H264Encoder._split_bitstream(data)


_h264.H264Encoder._encode_frame = _encode_frame

# ═══════════════════════════════════════════════════════════════════
# 全局配置
# ═══════════════════════════════════════════════════════════════════

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rtsp_webrtc")

ROOT = os.path.dirname(os.path.abspath(__file__))
RTSP_FILE = os.path.join(ROOT, "测试摄像头地址.txt")
HW_ACCEL = HWAccel(HWDeviceType.cuda)
FPS_CAP = int(os.environ.get("RTSP_FPS_CAP", 15))

YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "yolo26n.pt")
YOLO_INTERVAL = int(os.environ.get("YOLO_INTERVAL", 6))
YOLO_CONF = float(os.environ.get("YOLO_CONF", 0.25))
YOLO_TTL = int(os.environ.get("YOLO_TTL", 18))
YOLO_MODEL = None
YOLO_LOCK = threading.Lock()

try:
    YOLO_MODEL = YOLO(YOLO_MODEL_PATH).to("cuda")
    import numpy as np
    with YOLO_LOCK:
        YOLO_MODEL(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False)
    logger.info("✓ YOLO模型已加载 (GPU, %s)", YOLO_MODEL_PATH)
except Exception as e:
    logger.warning("⚠ YOLO模型加载失败: %s", e)

logger.info("全GPU管线: CUDA硬解 → YOLO → NVENC | FPS上限:%d 检测间隔:%d帧 TTL:%d帧",
            FPS_CAP, YOLO_INTERVAL, YOLO_TTL)


# ═══════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════

def load_camera_urls(path):
    """读取RTSP地址文件，自动编码密码中的特殊字符。"""
    urls = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("rtsp://"):
                urls.append(_safe_rtsp_url(line))
    return urls


def _safe_rtsp_url(url):
    """对RTSP URL中的密码进行URL编码。"""
    p = urlparse(url)
    if not p.password:
        return url
    host = p.hostname
    if p.port:
        host += f":{p.port}"
    p = p._replace(netloc=f"{p.username}:{quote(p.password, safe='')}@{host}")
    return urlunparse(p)


# ═══════════════════════════════════════════════════════════════════
# CameraStreamTrack: GPU直通 + YOLO检测 + 框保持
# ═══════════════════════════════════════════════════════════════════

class CameraStreamTrack(VideoStreamTrack):
    kind = "video"

    def __init__(self, rtsp_url, label=""):
        super().__init__()
        self.rtsp_url = rtsp_url
        self.label = label
        self._frame_count = 0
        self._detect_count = 0
        self._fps = 0.0
        self._last_fps_update = time.monotonic()
        self._last_frame_time = 0.0
        self._state = "connecting"
        self._src_width = 0
        self._src_height = 0
        self._gpu_direct = False
        self._frame_seq = 0
        self._last_detection_frame = None
        self._last_detection_seq = -999
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._open()

    def _open(self):
        self.container = av.open(
            self.rtsp_url, hwaccel=HW_ACCEL,
            options={"rtsp_transport": "tcp"})
        self.video_stream = self.container.streams.video[0]
        self._src_width = self.video_stream.width
        self._src_height = self.video_stream.height
        self._state = "online"
        logger.info("[%s] %dx%d codec=%s",
                    self.label, self._src_width, self._src_height,
                    self.video_stream.codec_context.name)

    def _run_detection(self, frame):
        """YOLO检测: GPU帧 → rgb24 → YOLO推理 → 标注帧(yuv420p)"""
        try:
            # GPU帧转为RGB用于YOLO
            img_rgb = frame.to_ndarray(format="rgb24")
            with YOLO_LOCK:
                results = YOLO_MODEL(img_rgb, verbose=False, conf=YOLO_CONF, iou=0.45)
            # YOLO plot() 返回 BGR 格式 (OpenCV标准)
            annotated_bgr = results[0].plot()
            # 关键修复：BGR数据要用rgb24格式创建，这样PyAV会正确解释颜色通道
            out = av.VideoFrame.from_ndarray(annotated_bgr, format="rgb24")
            out = out.reformat(format="yuv420p")
            out.pts = frame.pts
            out.time_base = frame.time_base
            return out
        except Exception:
            return None

    def _decode_one_frame(self):
        for packet in self.container.demux(self.video_stream):
            try:
                for frame in packet.decode():
                    self._frame_seq += 1
                    if not self._gpu_direct:
                        self._gpu_direct = True
                        logger.info("[%s] GPU帧直通 (格式=%s)", self.label, frame.format.name)

                    if YOLO_MODEL and self._frame_seq % YOLO_INTERVAL == 0:
                        annotated = self._run_detection(frame)
                        if annotated:
                            self._detect_count += 1
                            self._last_detection_frame = annotated
                            self._last_detection_seq = self._frame_seq
                            return annotated

                    if self._last_detection_frame and self._frame_seq - self._last_detection_seq < YOLO_TTL:
                        self._last_detection_frame.pts = frame.pts
                        self._last_detection_frame.time_base = frame.time_base
                        return self._last_detection_frame

                    return frame
            except av.AVError:
                continue

    def _reconnect(self):
        try:
            self.container.close()
        except Exception:
            pass
        self._gpu_direct = False
        self._frame_seq = 0
        self._last_detection_frame = None
        self._last_detection_seq = -999
        self._open()

    async def recv(self):
        loop = asyncio.get_event_loop()
        while True:
            try:
                frame = await loop.run_in_executor(self._executor, self._decode_one_frame)
                if frame is None:
                    continue
                now = time.monotonic()
                if FPS_CAP > 0 and now - self._last_frame_time < 1.0 / FPS_CAP:
                    continue
                self._last_frame_time = now
                self._frame_count += 1
                elapsed = now - self._last_fps_update
                if elapsed >= 2.0:
                    self._fps = self._frame_count / elapsed
                    self._frame_count = 0
                    self._last_fps_update = now
                return frame
            except Exception as e:
                logger.warning("[%s] 流异常: %s，2s后重连", self.label, e)
                self._state = "reconnecting"
                await asyncio.sleep(2)
                try:
                    await loop.run_in_executor(self._executor, self._reconnect)
                except Exception as e:
                    logger.error("[%s] 重连失败: %s", self.label, e)

    def get_status(self):
        return {
            "label": self.label, "state": self._state,
            "fps": round(self._fps, 1),
            "width": self._src_width, "height": self._src_height,
            "gpu": self._gpu_direct,
        }


# ═══════════════════════════════════════════════════════════════════
# HTTP / WebSocket
# ═══════════════════════════════════════════════════════════════════

async def index(request):
    with open(os.path.join(ROOT, "index.html"), encoding="utf-8") as f:
        return web.Response(content_type="text/html", text=f.read())


async def ws_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    pc = RTCPeerConnection()
    tracks = {}

    for url in load_camera_urls(RTSP_FILE):
        label = f"cam-{urlparse(url).hostname or 'unknown'}"
        track = CameraStreamTrack(url, label=label)
        tracks[label] = track
        sender = pc.addTrack(track)
        try:
            caps = sender.getCapabilities()
            if caps and caps.codecs:
                h264 = [c for c in caps.codecs if "H264" in c.mimeType.upper()]
                if h264:
                    sender.transceiver.setCodecPreferences(h264)
        except Exception:
            pass
        logger.info("已添加 Track: %s", label)

    channel = pc.createDataChannel("status")

    @pc.on("iceconnectionstatechange")
    async def _on_ice_change():
        if pc.iceConnectionState in ("failed", "disconnected"):
            await ws.close()

    async def _broadcast():
        while True:
            await asyncio.sleep(2)
            try:
                if channel.readyState == "open":
                    channel.send(json.dumps({l: t.get_status() for l, t in tracks.items()}))
            except Exception:
                pass

    status_task = asyncio.create_task(_broadcast())

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    try:
        await ws.send_json({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})
    except Exception:
        await pc.close()
        return ws

    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                data = json.loads(msg.data)
                if "sdp" in data:
                    await pc.setRemoteDescription(
                        RTCSessionDescription(sdp=data["sdp"], type=data["type"]))
                    logger.info("WebRTC信令完成 (相机数=%d)", len(tracks))
    finally:
        logger.info("连接关闭，释放 %d 路", len(tracks))
        status_task.cancel()
        await pc.close()
    return ws


if __name__ == "__main__":
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    logger.info("监听 http://0.0.0.0:8090")
    web.run_app(app, host="0.0.0.0", port=8090)
