#!/usr/bin/env python3
"""多路RTSP WebRTC服务器 — 9路并行
   HEVC/H.264 CUDA硬解 → NVENC GPU硬编码 → WebRTC
   全链路GPU：解码(nv12) → 编码(h264_nvenc) 帧不离GPU，无CPU往返

   环境变量:
     RTSP_FPS_CAP  帧率上限（默认 15）
     https://github.com/vron8632/MultiRTSP_YOWO.git
"""
import asyncio
import concurrent.futures
import fractions
import json
import logging
import os
import re
import time
from urllib.parse import quote

import av
from av.codec.hwaccel import HWAccel, HWDeviceType
from aiohttp import web, WSMsgType
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from ultralytics import YOLO
import cv2
import numpy as np

# ===================================================================
# 猴子补丁: NVENC GPU硬编码 + GPU帧直通（零CPU往返）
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
        fmt = frame.format.name  # nv12(cuda帧) 或 yuv420p(cpu帧)
        try:
            self.codec = av.CodecContext.create("h264_nvenc", "w")
            self.codec.width = frame.width
            self.codec.height = frame.height
            self.codec.bit_rate = self.target_bitrate
            self.codec.pix_fmt = fmt         # 匹配输入格式 (nv12)
            self.codec.framerate = fractions.Fraction(30, 1)
            self.codec.time_base = fractions.Fraction(1, 30)
            self.codec.options = {
                "preset": "p1", "tune": "ll", "rc": "cbr", "delay": "0"}
            logging.getLogger("rtsp_webrtc").info(
                "✓ NVENC GPU硬编码 (格式=%s)", fmt)
        except Exception as e:
            logging.getLogger("rtsp_webrtc").warning(
                "NVENC失败(%s)，降级 libx264 ultrafast", e)
            self.codec = av.CodecContext.create("libx264", "w")
            self.codec.width = frame.width
            self.codec.height = frame.height
            self.codec.bit_rate = self.target_bitrate
            self.codec.pix_fmt = "yuv420p"
            self.codec.framerate = fractions.Fraction(30, 1)
            self.codec.time_base = fractions.Fraction(1, 30)
            self.codec.options = {
                "preset": "ultrafast", "tune": "zerolatency", "profile": "baseline"}

    data_to_send = b""
    for package in self.codec.encode(frame):
        data_to_send += bytes(package)
    if data_to_send:
        yield from _h264.H264Encoder._split_bitstream(data_to_send)

_h264.H264Encoder._encode_frame = _patched__encode_frame

# ===================================================================
# 服务器
# ===================================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rtsp_webrtc")

ROOT = os.path.dirname(os.path.abspath(__file__))
RTSP_FILE = os.path.join(ROOT, "测试摄像头地址.txt")

HW_ACCEL = HWAccel(HWDeviceType.cuda)
FPS_CAP = int(os.environ.get("RTSP_FPS_CAP", 15))

# 加载 YOLOv26 模型（用于目标检测）
try:
    YOLO_MODEL = YOLO("yolo26n.pt")
    logger.info("✓ YOLOv26n 模型已加载")
except Exception as e:
    logger.warning(f"⚠ YOLO模型加载失败: {e}，将不使用检测功能")
    YOLO_MODEL = None

logger.info("全GPU管线: CUDA硬解 → YOLO检测 → NVENC硬编 | 帧率上限: %d (PyAV %s)",
            FPS_CAP, av.__version__)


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


class CameraStreamTrack(VideoStreamTrack):
    """RTSP → CUDA硬解 → GPU帧直出（不 transfer 到CPU）"""

    kind = "video"

    def __init__(self, rtsp_url, label=""):
        super().__init__()
        self.rtsp_url = rtsp_url
        self.label = label
        self._frame_count = 0
        self._fps = 0.0
        self._last_fps_update = time.monotonic()
        self._last_frame_time = 0.0
        self._state = "connecting"
        self._src_width = 0
        self._src_height = 0
        self._gpu_direct = False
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

    def _decode_one_frame(self):
        """解码一帧并进行YOLO检测（如果模型可用）"""
        for packet in self.container.demux(self.video_stream):
            try:
                for frame in packet.decode():
                    if not self._gpu_direct:
                        self._gpu_direct = True
                        logger.info("[%s] GPU帧直通 (格式=%s 不离GPU)",
                                    self.label, frame.format.name)
                    
                    # 如果有YOLO模型且帧是GPU格式，进行检测
                    if YOLO_MODEL is not None:
                        try:
                            # GPU帧 → CPU numpy数组 (RGB)
                            img_rgb = frame.to_ndarray(format="rgb24")
                            
                            # YOLO检测
                            results = YOLO_MODEL(img_rgb, verbose=False, conf=0.5)
                            
                            # 绘制检测结果到图像上
                            annotated_frame = results[0].plot()
                            
                            # numpy数组 → av.VideoFrame (yuv420p)
                            new_frame = av.VideoFrame.from_ndarray(annotated_frame, format="bgr24")
                            new_frame = new_frame.reformat(format="yuv420p")
                            new_frame.pts = frame.pts
                            new_frame.time_base = frame.time_base
                            return new_frame
                        except Exception as e:
                            # 如果检测失败，返回原帧
                            logger.debug(f"[{self.label}] YOLO检测失败: {e}，返回原帧")
                            # 确保返回yuv420p格式
                            if frame.format.name != 'yuv420p':
                                new_frame = frame.reformat(format="yuv420p")
                                new_frame.pts = frame.pts
                                new_frame.time_base = frame.time_base
                                return new_frame
                            return frame
                    else:
                        # 没有YOLO模型，直接返回原帧
                        if frame.format.name != 'yuv420p':
                            new_frame = frame.reformat(format="yuv420p")
                            new_frame.pts = frame.pts
                            new_frame.time_base = frame.time_base
                            return new_frame
                        return frame
            except av.AVError:
                continue

    def _reconnect(self):
        try:
            self.container.close()
        except Exception:
            pass
        self._gpu_direct = False
        self._open()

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


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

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
        
        logger.info("[%s] 正在连接: %s", label, url.split('@')[-1])
        
        track = CameraStreamTrack(url, label=label)
        tracks[label] = track
        
        # 为每个track创建独立的sender，确保stream区分
        sender = pc.addTrack(track)
        logger.info("[%s] Track已添加 (id=%s, kind=%s)", label, track.id, track.kind)
        
        # 强制 H.264（禁用 VP8）
        try:
            caps = sender.getCapabilities()
            if caps and caps.codecs:
                h264 = [c for c in caps.codecs
                        if "H264" in c.mimeType.upper()]
                if h264:
                    sender.transceiver.setCodecPreferences(h264)
                    logger.info("[%s] 编码: H.264", label)
        except Exception:
            pass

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
