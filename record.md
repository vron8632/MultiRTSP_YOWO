# RTSP Multi-Stream WebRTC Viewer — 开发记录

## v0.1 — 单路原型 (2026-05-13)
- 单路 RTSP → PyAV CUDA 硬解 → aiortc WebRTC → 浏览器
- 基础 index.html 单 `<video>` 全屏

## v0.2 — 9路扩展 (2026-05-13)
- 9 路 CameraStreamTrack，单 RTCPeerConnection 多 track
- 3×3 CSS Grid 监控墙布局 (安防中心暗色风格)
- DataChannel 推送 FPS/状态，点击全屏，断线重连

## v0.3 — GPU硬解修复 (2026-05-13)
- **根因**: PyAV 14.x `hwaccel` 是独立参数非 option 字符串
- 修复: `HWAccel(HWDeviceType.cuda)` 启用 GPU 硬解 (nv12)
- ThreadPoolExecutor 将 demux/decode 移出事件循环

## v0.4 — NVENC GPU硬编码 (2026-05-13)
- 猴子补丁 aiortc H264Encoder → `h264_nvenc` 替代 `libx264`
- nvidia-patch 解除 NVENC 会话数限制
- 全链路 GPU: 解码(nv12) → 编码(h264_nvenc) 零CPU往返
- 帧率上限 15fps (`RTSP_FPS_CAP`)

## v0.5 — YOLO GPU检测优化 (2026-05-14)
- **YOLO GPU推理**: `.to('cuda')` 模型加载 + fp16 自动半精度
- **跳帧检测**: 每 N 帧检测一次 (`YOLO_INTERVAL=6`, 默认 ~2.5次/秒)
- **框保持**: 非检测帧复用上次标注帧 (`YOLO_TTL=18`, ~1.2秒)
- **线程安全**: `threading.Lock()` 保护共享模型
- **模型预热**: 启动时 dummy 推理初始化 CUDA context
- 非检测帧: GPU nv12 直通 NVENC (零CPU)

### 环境变量
| 变量 | 默认 | 说明 |
|------|------|------|
| `RTSP_FPS_CAP` | 15 | 输出帧率上限 |
| `YOLO_MODEL_PATH` | yolo26n.pt | 模型文件路径 |
| `YOLO_INTERVAL` | 6 | 每 N 帧检测一次 |
| `YOLO_CONF` | 0.25 | 置信度阈值 |
| `YOLO_TTL` | 18 | 检测框保留帧数 |

### 管线架构
```
非检测帧: RTSP → CUDA解码(nv12 GPU) → NVENC编码 → WebRTC (零CPU)
检测帧:   RTSP → CUDA解码 → to_ndarray → YOLO(GPU) → 标注 → yuv420p → NVENC
          ↑ 仅每 YOLO_INTERVAL 帧触发一次
```
