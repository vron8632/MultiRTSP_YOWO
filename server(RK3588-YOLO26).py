#!/usr/bin/env python3
"""
多路RTSP WebRTC服务器 — RK3588 (NPU + MPP硬解) 版
=====================================================

管线: RTSP → MPP硬件解码 → RKNN NPU推理(YOLO) → libx264编码 → WebRTC → 浏览器

使用方法:
  1. 创建环境: conda create -n yolo python=3.10 && conda activate yolo
  2. 安装: pip install aiohttp aiortc av opencv-python numpy rknn-toolkit2-lite2
  3. 转换模型（在x86 PC上）: python convert_rknn.py  → 生成 yolo26n.rknn
  4. 拷贝 yolo26n.rknn 到本目录
  5. 启动: python 'server(RK3588-YOLO26).py'
  6. 浏览器打开: http://<RK3588_IP>:8090

环境变量:
  RTSP_FPS_CAP    帧率上限（默认 12，RK3588建议6-12）
  YOLO_CONF       置信度阈值（默认 0.45）
  YOLO_IOU        NMS IOU阈值（默认 0.45）
  YOLO_INTERVAL   每隔N帧检测一次（默认 6）
  YOLO_TTL        检测框保持帧数（默认 18）
  CAMERA_LIMIT    摄像头数量限制（默认 0=全部）
"""
import asyncio
import concurrent.futures
import json
import logging
import os
import threading
import time
from urllib.parse import quote, urlparse, urlunparse

import av
import av.error
import fractions
import cv2
import numpy as np
from aiohttp import web, WSMsgType
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack

# ============================================================
# libx264 软编码补丁
# ============================================================
import aiortc.codecs.h264 as _h264

def _patched_encode_frame(self, frame, force_keyframe):
    if self.codec and (
        frame.width != self.codec.width
        or frame.height != self.codec.height
        or abs(self.target_bitrate - self.codec.bit_rate) / max(self.codec.bit_rate, 1) > 0.1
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
        if fmt == 'yuvj420p':
            fmt = 'yuv420p'
        try:
            c = av.CodecContext.create('libx264', 'w')
            c.width = frame.width
            c.height = frame.height
            c.bit_rate = self.target_bitrate
            c.pix_fmt = fmt
            c.framerate = fractions.Fraction(30, 1)
            c.time_base = fractions.Fraction(1, 30)
            c.options = {'preset': 'ultrafast', 'tune': 'zerolatency', 'profile': 'baseline'}
            self.codec = c
        except Exception as e:
            logger.error('libx264初始化失败: %s', e)
            return

    data = b"".join(bytes(p) for p in self.codec.encode(frame))
    if data:
        yield from _h264.H264Encoder._split_bitstream(data)

_h264.H264Encoder._encode_frame = _patched_encode_frame

# ============================================================
# 推理引擎: RKNN NPU (首选) / ONNX Runtime CPU (备选)
# ============================================================
try:
    from rknnlite.api import RKNNLite as _RKNNLite
    _HAS_RKNN = True
except ImportError:
    _HAS_RKNN = False

try:
    import onnxruntime as _ort
    _HAS_ONNX = True
except ImportError:
    _HAS_ONNX = False

# ============================================================
# 全局配置
# ============================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rtsp_webrtc")

ROOT = os.path.dirname(os.path.abspath(__file__))
RTSP_FILE = os.path.join(ROOT, "测试摄像头地址.txt")
FPS_CAP = int(os.environ.get("RTSP_FPS_CAP", 10))
CAMERA_LIMIT = int(os.environ.get("CAMERA_LIMIT", 0))  # 0=全部

YOLO_MODEL_PATH = os.path.join(ROOT, "yolo26n.rknn")
YOLO_ONNX_PATH = os.path.join(ROOT, "yolo26n.onnx")
YOLO_CONF = float(os.environ.get("YOLO_CONF", 0.45))
YOLO_IOU = float(os.environ.get("YOLO_IOU", 0.45))
YOLO_INTERVAL = int(os.environ.get("YOLO_INTERVAL", 6))
YOLO_TTL = int(os.environ.get("YOLO_TTL", 18))

RKNN_ENGINE = None
RKNN_LOCK = threading.Lock()

ONNX_SESSION = None
ONNX_LOCK = threading.Lock()
_INFERENCE_MODE = None  # 'rknn', 'onnx', or None

# COCO 80类名称
COCO_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
    'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# ============================================================
# RKNN 初始化
# ============================================================
def init_rknn():
    global RKNN_ENGINE
    if not _HAS_RKNN:
        logger.warning("⚠ rknnlite 未安装，YOLO检测将禁用")
        return False
    if not os.path.exists(YOLO_MODEL_PATH):
        logger.warning("⚠ RKNN模型不存在: %s\n  请先运行 python convert_rknn.py 生成模型", YOLO_MODEL_PATH)
        return False
    try:
        rknn = _RKNNLite()
        ret = rknn.load_rknn(YOLO_MODEL_PATH)
        if ret != 0:
            logger.error("RKNN load_rknn 失败: %d", ret)
            return False
        # 使用所有3个NPU核心
        ret = rknn.init_runtime(core_mask=_RKNNLite.NPU_CORE_0_1_2)
        if ret != 0:
            logger.error("RKNN init_runtime 失败: %d", ret)
            return False
        RKNN_ENGINE = rknn
        logger.info("✓ RKNN模型加载成功 (3核NPU, %s)", YOLO_MODEL_PATH)
        return True
    except Exception as e:
        logger.warning("⚠ RKNN初始化失败: %s", e)
        return False

_DETECTOR = None  # 统一检测接口: rknn_detect 或 onnx_detect

def init_onnx():
    """初始化 ONNX Runtime 备选推理引擎"""
    global ONNX_SESSION, _INFERENCE_MODE
    if not _HAS_ONNX:
        return False
    if not os.path.exists(YOLO_ONNX_PATH):
        logger.warning("⚠ ONNX模型不存在: %s", YOLO_ONNX_PATH)
        return False
    try:
        # RK3588 CPU 优化配置
        opts = _ort.SessionOptions()
        opts.graph_optimization_level = _ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 2
        ONNX_SESSION = _ort.InferenceSession(YOLO_ONNX_PATH, opts)
        _INFERENCE_MODE = 'onnx'
        logger.info("✓ ONNX Runtime 加载成功 (CPU, 4线程)")
        return True
    except Exception as e:
        logger.warning("⚠ ONNX Runtime初始化失败: %s", e)
        return False



# ============================================================
# YOLO 后处理工具
# ============================================================
def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """保持宽高比的resize + padding"""
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw //= 2
    dh //= 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, dh, new_shape[0] - new_unpad[1] - dh,
                             dw, new_shape[1] - new_unpad[0] - dw,
                             cv2.BORDER_CONSTANT, value=color)
    return img, (r, dw, dh)


def xywh2xyxy(x):
    """[cx, cy, w, h] → [x1, y1, x2, y2]"""
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def nms(boxes, scores, iou_thr):
    """Non-Maximum Suppression (单类别）"""
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (area_i + area_o - inter + 1e-7)
        order = order[1:][iou <= iou_thr]
    return keep


def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad):
    """将缩放后的坐标映射回原图"""
    gain = ratio_pad[0]
    pad = ratio_pad[1]
    boxes[..., [0, 2]] -= pad[0]
    boxes[..., [1, 3]] -= pad[1]
    boxes[..., :4] /= gain
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, img0_shape[1])
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, img0_shape[0])
    return boxes


# 预计算RKNN模型的grid解码参数（YOLO 8400 = 80*80 + 40*40 + 20*20）
# 预计算8400个anchor网格 (cx, cy, stride)
_ANCHORS = np.zeros((8400, 3), dtype=np.float32)
idx = 0
for stride, feat_size in [(8, 80), (16, 40), (32, 20)]:
    for cy in range(feat_size):
        for cx in range(feat_size):
            _ANCHORS[idx] = [(cx + 0.5), (cy + 0.5), stride]
            idx += 1


def rknn_detect(img_bgr):
    """RKNN NPU推理 → raw检测头(4,8400)+(80,8400) → decode+NMS → 返回检测框列表"""
    global RKNN_ENGINE
    if RKNN_ENGINE is None:
        return []

    h0, w0 = img_bgr.shape[:2]
    # 1. 预处理: NHWC + [0,1] (PC端 convert_model.py 确认的格式)
    img, (ratio, dw, dh) = letterbox(img_bgr)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_input = (img_rgb.astype(np.float32) / 255.0)[None]  # (1,640,640,3) NHWC

    # 2. NPU推理
    with RKNN_LOCK:
        outputs = RKNN_ENGINE.inference(inputs=[img_input])

    boxes_raw = outputs[0][0]  # (4, 8400)
    scores_raw = outputs[1][0]  # (80, 8400)

    # 3. scores → sigmoid
    scores = 1.0 / (1.0 + np.exp(-scores_raw))
    max_scores = scores.max(axis=0)  # (8400,)
    max_cls = scores.argmax(axis=0)  # (8400,)

    # 4. 置信度筛选
    mask = max_scores >= YOLO_CONF
    if not mask.any():
        return []

    bx = boxes_raw[:, mask]
    sc = max_scores[mask]
    cl = max_cls[mask]
    an = _ANCHORS[mask]  # (N, 3)  cx, cy, stride

    # 5. ltrb距离解码: x1 = (anchor_cx - l) * stride  (l不过sigmoid!)
    l, t, r, b = bx[0], bx[1], bx[2], bx[3]
    x1 = (an[:, 0] - l) * an[:, 2]
    y1 = (an[:, 1] - t) * an[:, 2]
    x2 = (an[:, 0] + r) * an[:, 2]
    y2 = (an[:, 1] + b) * an[:, 2]

    # 6. NMS
    dets = np.column_stack([x1, y1, x2, y2, sc, cl])
    order = dets[:, 4].argsort()[::-1]
    dets = dets[order]

    keep_mask = np.ones(len(dets), dtype=bool)
    for i in range(len(dets)):
        if not keep_mask[i]:
            continue
        # 与后续框计算IoU
        xx1 = np.maximum(dets[i, 0], dets[i+1:, 0])
        yy1 = np.maximum(dets[i, 1], dets[i+1:, 1])
        xx2 = np.minimum(dets[i, 2], dets[i+1:, 2])
        yy2 = np.minimum(dets[i, 3], dets[i+1:, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (dets[i, 2] - dets[i, 0]) * (dets[i, 3] - dets[i, 1])
        area_j = (dets[i+1:, 2] - dets[i+1:, 0]) * (dets[i+1:, 3] - dets[i+1:, 1])
        iou = inter / (area_i + area_j - inter + 1e-7)
        keep_mask[i+1:] &= iou < YOLO_IOU

    keep = dets[keep_mask]

    # 7. 缩放到原图
    final = []
    for d in keep:
        bx2 = np.array([
            ((d[0] - dw) / ratio).clip(0, w0),
            ((d[1] - dh) / ratio).clip(0, h0),
            ((d[2] - dw) / ratio).clip(0, w0),
            ((d[3] - dh) / ratio).clip(0, h0),
        ])
        final.append((bx2, float(d[4]), int(d[5])))

    return final


def onnx_detect(img_bgr):
    """ONNX Runtime CPU推理 → 解析模型自带NMS输出 → 返回检测框列表"""
    global ONNX_SESSION
    if ONNX_SESSION is None:
        return []

    h0, w0 = img_bgr.shape[:2]
    # 1. 预处理
    img, (ratio, dw, dh) = letterbox(img_bgr)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_input = img_rgb.astype(np.float32) / 255.0
    img_input = np.transpose(img_input, (2, 0, 1))[None]

    # 2. CPU推理
    with ONNX_LOCK:
        ort_inputs = {ONNX_SESSION.get_inputs()[0].name: img_input}
        outputs = ONNX_SESSION.run(None, ort_inputs)

    # 3. 解析 output0 输出 (模型自带NMS)
    # output0 shape: [1, 300, 6] → [x1,y1,x2,y2,conf,cls_id]
    dets = outputs[0][0]  # [300, 6]
    mask = dets[:, 4] >= YOLO_CONF
    dets = dets[mask]
    if len(dets) == 0:
        return []

    boxes = dets[:, :4]  # 已经是 [x1,y1,x2,y2] 格式
    scores = dets[:, 4]
    class_ids = dets[:, 5].astype(int)

    # 4. 缩放到原图坐标 (letterbox逆变换)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dw) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dh) / ratio
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0)

    return list(zip(boxes, scores, class_ids))


def draw_detections(img_bgr, detections):
    """在图像上绘制检测框和标签"""
    for box, score, cls_id in detections:
        x1, y1, x2, y2 = map(int, box)
        label = f"{COCO_NAMES[cls_id]} {score:.2f}" if cls_id < len(COCO_NAMES) else f"cls{cls_id} {score:.2f}"
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_bgr, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return img_bgr


# ============================================================
# 工具函数
# ============================================================
def load_camera_urls(path):
    """读取RTSP地址，限制数量"""
    urls = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("rtsp://"):
                urls.append(_safe_rtsp_url(line))
    if CAMERA_LIMIT > 0 and len(urls) > CAMERA_LIMIT:
        logger.info("⚠ 摄像头限制: %d → %d 路", len(urls), CAMERA_LIMIT)
        urls = urls[:CAMERA_LIMIT]
    return urls


def _safe_rtsp_url(url):
    """对RTSP URL中的密码进行URL编码"""
    p = urlparse(url)
    if not p.password:
        return url
    host = p.hostname
    if p.port:
        host += f":{p.port}"
    p = p._replace(netloc=f"{p.username}:{quote(p.password, safe='')}@{host}")
    return urlunparse(p)


# ============================================================
# CameraStreamTrack — RK3588 版
# 管线: MPP硬解(或CPU软解) → YOLO RKNN NPU检测 → libx264编码
# ============================================================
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
        self._hw_accel = False
        self._frame_seq = 0
        self._last_detection_frame = None
        self._last_detection_seq = -999
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._open()

    def _open(self):
        """打开RTSP流，尝试MPP硬解"""
        try:
            # 先尝试 MPP 硬件解码（用options传参）
            self.container = av.open(
                self.rtsp_url,
                options={"rtsp_transport": "tcp", "hwaccel": "rkmpp"},
            )
            self._hw_accel = True
            logger.info("[%s] ✓ MPP硬件解码", self.label)
        except Exception as e:
            # 降级为软件解码
            logger.info("[%s] MPP硬解不可用(%s)，使用CPU软解", self.label, e)
            self.container = av.open(
                self.rtsp_url,
                options={"rtsp_transport": "tcp"},
            )
            self._hw_accel = False

        self.video_stream = self.container.streams.video[0]
        self._src_width = self.video_stream.width
        self._src_height = self.video_stream.height
        self._state = "online"
        logger.info("[%s] %dx%d codec=%s %s",
                    self.label, self._src_width, self._src_height,
                    self.video_stream.codec_context.name,
                    "HW" if self._hw_accel else "SW")

    def _run_detection(self, frame):
        """推理检测: 帧 → BGR → (NPU/CPU)推理 → 绘制 → YUV420P"""
        try:
            img_bgr = frame.to_ndarray(format="bgr24")
            detections = _DETECTOR(img_bgr) if _DETECTOR else []
            logger.debug("[%s] 检测到 %d 个目标", self.label, len(detections))
            if detections:
                img_bgr = draw_detections(img_bgr, detections)
            out = av.VideoFrame.from_ndarray(img_bgr, format="bgr24")
            out = out.reformat(format="yuv420p")
            out.pts = frame.pts
            out.time_base = frame.time_base
            return out
        except Exception as e:
            logger.warning("[%s] 检测异常: %s", self.label, e)
            return None

    def _decode_one_frame(self):
        for packet in self.container.demux(self.video_stream):
            try:
                for frame in packet.decode():
                    self._frame_seq += 1

                    # YOLO检测帧 (NPU/CPU)
                    if _INFERENCE_MODE and self._frame_seq % YOLO_INTERVAL == 0:
                        annotated = self._run_detection(frame)
                        if annotated:
                            self._detect_count += 1
                            self._last_detection_frame = annotated
                            self._last_detection_seq = self._frame_seq
                            return annotated

                    # 复用最近的检测框
                    if self._last_detection_frame and self._frame_seq - self._last_detection_seq < YOLO_TTL:
                        self._last_detection_frame.pts = frame.pts
                        self._last_detection_frame.time_base = frame.time_base
                        return self._last_detection_frame

                    # 非检测帧也统一转yuv420p（保证编码器格式一致）
                    return frame.reformat(format="yuv420p")
            except Exception:
                continue
        return None

    def _reconnect(self):
        try:
            self.container.close()
        except Exception:
            pass
        self._hw_accel = False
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
                    await asyncio.sleep(0.1)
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
                except Exception as exc:
                    logger.error("[%s] 重连失败: %s", self.label, exc)

    def get_status(self):
        return {
            "label": self.label,
            "state": self._state,
            "fps": round(self._fps, 1),
            "width": self._src_width,
            "height": self._src_height,
            "gpu": self._hw_accel,  # 前端用 gpu 字段显示 HW/SW
            "detect": self._detect_count > 0,
        }


# ============================================================
# HTTP / WebSocket
# ============================================================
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


# ============================================================
# 入口
# ============================================================

# 按优先级初始化推理引擎
if init_rknn():
    _INFERENCE_MODE = 'rknn'
    _DETECTOR = rknn_detect
elif init_onnx():
    _INFERENCE_MODE = 'onnx'
    _DETECTOR = onnx_detect
else:
    logger.warning("⚠ 无可用推理引擎，视频将无YOLO检测框")

if _INFERENCE_MODE == 'rknn':
    logger.info("RK3588管线: MPP硬解 → RKNN(NPU)检测 → libx264编码 | FPS上限:%d 检测:%d帧/次",
                FPS_CAP, YOLO_INTERVAL)
if __name__ == "__main__":
    # 打印RK3588检测状态
    if _INFERENCE_MODE == 'rknn':
        logger.info("✅ AI推理: RKNN NPU (3核)")
    elif _INFERENCE_MODE == 'onnx':
        logger.info("✅ AI推理: ONNX Runtime CPU (4线程)")
    else:
        logger.warning("⚠ AI推理: 禁用 (无可用模型)")

    total = len(load_camera_urls(RTSP_FILE))
    logger.info("📷 摄像头: %d 路", total)
    logger.info("🌐 监听 http://0.0.0.0:8090")

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    web.run_app(app, host="0.0.0.0", port=8090)
