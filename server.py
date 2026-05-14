#!/usr/bin/env python3
"""多路RTSP WebRTC服务器 — 9路并行 + YOLO GPU检测
   HEVC/H.264 CUDA硬解 → 跳帧YOLO(GPU) → NVENC GPU硬编码 → WebRTC
   全链路GPU：解码(nv12) → 编码(h264_nvenc)，非检测帧零CPU往返
   检测帧：GPU→CPU→YOLO(GPU)→标注→yuv420p→NVENC，每N帧一次

   环境变量:
     RTSP_FPS_CAP     帧率上限（默认 15）
     YOLO_MODEL_PATH  YOLO模型路径（默认 yolo26n.pt）
     YOLO_INTERVAL    检测间隔帧数（默认 6，即~2.5次/秒 @15fps）
     YOLO_CONF        置信度阈值（默认 0.25）
     YOLO_TTL         检测框保留帧数（默认 18，约1.2秒 @15fps）
"""
import asyncio
import concurrent.futures
import fractions
import json
import logging
import os
import re
import threading
import time
from urllib.parse import quote

import av
from av.codec.hwaccel import HWAccel, HWDeviceType
from aiohttp import web, WSMsgType
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from ultralytics import YOLO

# ===================================================================
# 猴子补丁: NVENC GPU硬编码（零CPU往返）
# ===================================================================
import aiortc.codecs.h264 as _h264

def _patched__encode_frame(self, frame, force_keyframe):
    if self.codec and (
        frame.width != self.codec.width
        or frame.height != self.codec.height
        or abs(self.target_bitrate - self.codec.bit_rate) / self.codec.bit_rate > 0.1
    ):
        self.buffer_data = b""
        self.buffer_pts = None
        self.codec = None
    if force_keyframe:
        frame.pict_type = av.video.frame.PictureType.I
    else:
        frame.pict_type = av.video.frame.PictureType.NONE
    if self.codec is None:
        fmt = frame.format.name
        try:
            self.codec = av.CodecContext.create("h264_nvenc", "w")
            self.codec.width = frame.width
            self.codec.height = frame.height
            self.codec.bit_rate = self.target_bitrate
            self.codec.pix_fmt = fmt
            self.codec.framerate = fractions.Fraction(30, 1)
            self.codec.time_base = fractions.Fraction(1, 30)
            self.codec.options = {"preset": "p1", "tune": "ll", "rc": "cbr", "delay": "0"}
            logging.getLogger("rtsp_webrtc").info("✓ NVENC GPU硬编码 (格式=%s)", fmt)
        except Exception as e:
            logging.getLogger("rtsp_webrtc").warning("NVENC失败(%s)，降级 libx264 ultrafast", e)
            self.codec = av.CodecContext.create("libx264", "w")
            self.codec.width = frame.width
            self.codec.height = frame.height
            self.codec.bit_rate = self.target_bitrate
            self.codec.pix_fmt = "yuv420p"
            self.codec.framerate = fractions.Fraction(30, 1)
            self.codec.time_base = fractions.Fraction(1, 30)
            self.codec.options = {"preset": "ultrafast", "tune": "zerolatency", "profile": "baseline"}
    data_to_send = b""
    for package in self.codec.encode(frame):
        data_to_send += bytes(package)
    if data_to_send:
        yield from _h264.H264Encoder._split_bitstream(data_to_send)

_h264.H264Encoder._encode_frame = _patched__encode_frame

# ===================================================================
# 全局配置
# ===================================================================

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
    YOLO_MODEL = YOLO(YOLO_MODEL_PATH).to('cuda')
    # 预热：一次空推理初始化 CUDA context
    import numpy as np
    _dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    with YOLO_LOCK:
        YOLO_MODEL(_dummy, verbose=False)
    logger.info("✓ YOLO模型已加载 (GPU, %s)", YOLO_MODEL_PATH)
except Exception as e:
    logger.warning("⚠ YOLO模型加载失败: %s", e)
    YOLO_MODEL = None

logger.info("全GPU管线: CUDA硬解 → 跳帧YOLO(GPU) → NVENC硬编 | 帧率上限:%d | "
            "检测间隔:%d帧 | TTL:%d帧 (PyAV %s)",
            FPS_CAP, YOLO_INTERVAL, YOLO_TTL, av.__version__)


# ===================================================================
# 工具
# ===================================================================

def load_camera_urls(path):
    urls = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"rtsp://([^:]+):(.+)@([^/]+)/(.+)", line)
            if m:
                user, pwd, host, path_part = m.group(1), m.group(2), m.group(3), m.group(4)
                urls.append(f"rtsp://{user}:{quote(pwd, safe='')}@{host}/{path_part}")
            elif line.startswith("rtsp://"):
                urls.append(line)
    return urls


# ===================================================================
# CameraStreamTrack: GPU直通 + 跳帧YOLO + 框保持
# ===================================================================

class CameraStreamTrack(VideoStreamTrack):
    """RTSP → CUDA硬解 → 跳帧YOLO检测 → NVENC硬编码

    非检测帧: GPU帧(nv12) 直通 NVENC，零CPU开销
    检测帧:   GPU→CPU(rgb24) → YOLO(GPU推理) → 标注 → yuv420p → NVENC
    框保持:   非检测帧复用上次标注帧，保持视觉连贯性
    """

    kind = "video"

    def __init__(self, rtsp_url, label=""):
        super().__init__()
        self.rtsp_url = rtsp_url
        self.label = label

        # 统计
        self._frame_count = 0
        self._detect_count = 0
        self._fps = 0.0
        self._last_fps_update = time.monotonic()
        self._last_frame_time = 0.0
        self._state = "connecting"
        self._src_width = 0
        self._src_height = 0
        self._gpu_direct = False

        # 跳帧检测
        self._frame_seq = 0               # 全局帧序号
        self._last_detection_frame = None  # 上次标注帧 (av.VideoFrame)
        self._last_detection_seq = -999    # 上次检测时的帧序号

        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._open()

    # ---- 连接 ----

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

    # ---- 解码 + 跳帧检测 ----

    def _run_detection(self, frame):
        """GPU帧 → YOLO检测 → 标注帧 (av.VideoFrame yuv420p)"""
        try:
            img_rgb = frame.to_ndarray(format="rgb24")
            with YOLO_LOCK:
                results = YOLO_MODEL(img_rgb, verbose=False,
                                     conf=YOLO_CONF, iou=0.45)
            annotated = results[0].plot()
            out = av.VideoFrame.from_ndarray(annotated, format="bgr24")
            out = out.reformat(format="yuv420p")
            out.pts = frame.pts
            out.time_base = frame.time_base
            return out
        except Exception as e:
            logger.debug("[%s] YOLO检测失败: %s", self.label, e)
            return None

    def _decode_one_frame(self):
        for packet in self.container.demux(self.video_stream):
            try:
                for frame in packet.decode():
                    self._frame_seq += 1

                    if not self._gpu_direct:
                        self._gpu_direct = True
                        logger.info("[%s] GPU帧直通 (格式=%s)",
                                    self.label, frame.format.name)

                    # --- 判断是否需要检测 ---
                    need_detect = (
                        YOLO_MODEL is not None
                        and self._frame_seq % YOLO_INTERVAL == 0
                    )

                    if need_detect:
                        annotated = self._run_detection(frame)
                        if annotated is not None:
                            self._detect_count += 1
                            self._last_detection_frame = annotated
                            self._last_detection_seq = self._frame_seq
                            return annotated
                        # 检测失败，继续走非检测逻辑

                    # --- 框保持：复用上次标注帧 ---
                    if (self._last_detection_frame is not None
                            and self._frame_seq - self._last_detection_seq < YOLO_TTL):
                        self._last_detection_frame.pts = frame.pts
                        self._last_detection_frame.time_base = frame.time_base
                        return self._last_detection_frame

                    # --- 非检测帧：GPU直通（零CPU） ---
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

    # ---- 异步 recv ----

    async def recv(self):
        loop = asyncio.get_event_loop()
        while True:
            try:
                frame = await loop.run_in_executor(
                    self._executor, self._decode_one_frame)
                if frame is not None:
                    now = time.monotonic()
                    if FPS_CAP > 0:
                        if now - self._last_frame_time < 1.0 / FPS_CAP:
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


# ===================================================================
# HTTP
# ===================================================================

async def index(request):
    with open(os.path.join(ROOT, "index.html"), "r", encoding="utf-8") as f:
        return web.Response(content_type="text/html", text=f.read())


async def ws_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    pc = RTCPeerConnection()
    cameras = load_camera_urls(RTSP_FILE)
    tracks = {}

    for url in cameras:
        m = re.search(r'@([\d.]+):', url)
        label = f"cam-{m.group(1)}" if m else "cam-unknown"
        track = CameraStreamTrack(url, label=label)
        tracks[label] = track
        sender = pc.addTrack(track)
        try:
            caps = sender.getCapabilities()
            if caps and caps.codecs:
                h264 = [c for c in caps.codecs
                        if "H264" in c.mimeType.upper()]
                if h264:
                    sender.transceiver.setCodecPreferences(h264)
        except Exception:
            pass
        logger.info("已添加 Track: %s", label)

    channel = pc.createDataChannel("status")

    @pc.on("iceconnectionstatechange")
    async def on_ice():
        if pc.iceConnectionState in ("failed", "disconnected"):
            await ws.close()

    async def broadcast_status():
        while True:
            await asyncio.sleep(2)
            try:
                if channel.readyState == "open":
                    channel.send(json.dumps(
                        {l: t.get_status() for l, t in tracks.items()}))
            except Exception:
                pass

    status_task = asyncio.create_task(broadcast_status())

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    try:
        await ws.send_json({
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type})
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
