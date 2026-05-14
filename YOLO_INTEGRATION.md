# RTSP + YOLOv26 目标检测系统

## 功能说明

本系统在多路RTSP视频流管线中集成了YOLOv26目标检测功能，实时在视频画面上绘制检测框并显示到网页。

### 处理流程

```
RTSP视频流 
    ↓
CUDA硬解码 (GPU)
    ↓
帧格式转换 (GPU → CPU RGB)
    ↓
YOLOv26 目标检测
    ↓
绘制检测框和标签
    ↓
格式转换 (BGR → YUV420P)
    ↓
NVENC硬编码 (GPU)
    ↓
WebRTC传输
    ↓
浏览器显示（带检测框）
```

## 技术特点

### ✅ 已实现
- **YOLOv26n 轻量级模型**：快速推理，适合实时检测
- **自动降级机制**：如果YOLO检测失败，自动返回原视频帧
- **置信度阈值**：默认0.5，可调整
- **多路支持**：9路摄像头同时进行YOLO检测

### ⚙️ 配置参数

在 `server.py` 中可以调整：

```python
# YOLO检测置信度阈值（第173行）
results = YOLO_MODEL(img_rgb, verbose=False, conf=0.5)  # 修改conf值

# 帧率限制（第94行）
FPS_CAP = int(os.environ.get("RTSP_FPS_CAP", 15))  # 默认15fps

# 或使用环境变量
export RTSP_FPS_CAP=10  # 降低帧率以减少CPU负载
```

## 性能影响

### 资源占用
- **CPU**: 每路约增加10-20%（YOLO推理在CPU上）
- **GPU**: 仅用于解码和编码，YOLO使用CPU
- **内存**: 每路约增加200-300MB

### 优化建议
1. **降低帧率**：设置 `RTSP_FPS_CAP=10` 或更低
2. **减少并发路数**：从9路降到4-6路
3. **使用更轻量的模型**：YOLOv26n已经是最小版本
4. **提高置信度阈值**：减少检测数量，加快推理速度

## 使用方法

### 1. 启动服务器
```bash
cd /home/oyp/Projects/003_Action/rtsp_multi
python server.py
```

### 2. 访问网页
打开浏览器访问：`http://localhost:8090`

### 3. 观察效果
- 每个摄像头画面会显示YOLO检测到的物体
- 检测框带有类别标签和置信度
- 右上角显示实时FPS

## 故障排除

### Q1: YOLO模型加载失败
**现象**：日志显示 "⚠ YOLO模型加载失败"

**解决**：
```bash
# 检查模型文件是否存在
ls -lh yolo26n.pt

# 重新下载模型
pip install --upgrade ultralytics
```

### Q2: 检测速度慢/卡顿
**现象**：视频播放不流畅，FPS很低

**解决**：
```bash
# 降低帧率
export RTSP_FPS_CAP=8
python server.py

# 或减少摄像头数量（编辑 测试摄像头地址.txt）
```

### Q3: 检测不到物体
**现象**：画面中没有检测框

**可能原因**：
1. 置信度阈值太高 → 降低 `conf` 值到 0.3
2. 物体太小或太远 → 调整摄像头角度
3. 光线太暗 → 改善照明条件

### Q4: CPU占用过高
**现象**：CPU达到100%

**解决**：
```bash
# 方法1: 降低帧率
export RTSP_FPS_CAP=5

# 方法2: 减少摄像头数量
# 编辑 测试摄像头地址.txt，注释掉部分摄像头

# 方法3: 暂时禁用YOLO检测
# 在 server.py 中注释掉 YOLO_MODEL 加载代码
```

## 自定义检测

### 修改检测类别
编辑 `server.py` 第173行附近：

```python
# 只检测特定类别（例如人和车）
results = YOLO_MODEL(img_rgb, verbose=False, conf=0.5, classes=[0, 2])
# 0=person, 2=car, 详见 COCO 数据集类别
```

### 修改检测框样式
YOLO的 `plot()` 方法支持自定义：

```python
annotated_frame = results[0].plot(
    conf=True,           # 显示置信度
    line_width=2,        # 线条宽度
    font_size=10,        # 字体大小
    color=(255, 0, 0),   # 固定颜色（BGR格式）
)
```

## 日志说明

正常运行时的日志示例：
```
INFO:rtsp_webrtc:✓ YOLOv26n 模型已加载
INFO:rtsp_webrtc:全GPU管线: CUDA硬解 → YOLO检测 → NVENC硬编 | 帧率上限: 15
INFO:rtsp_webrtc:[cam-172.16.1.20] 正在连接: 172.16.1.20:554/...
INFO:rtsp_webrtc:[cam-172.16.1.20] 1920x1080 codec=hevc
INFO:rtsp_webrtc:[cam-172.16.1.20] GPU帧直通 (格式=nv12 不离GPU)
```

调试模式（查看检测详情）：
```python
# 在 server.py 开头添加
logging.getLogger("rtsp_webrtc").setLevel(logging.DEBUG)
```

## 未来优化方向

1. **GPU加速YOLO**：使用TensorRT或ONNX Runtime在GPU上推理
2. **跳帧检测**：每隔N帧检测一次，中间帧复用结果
3. **ROI区域检测**：只对感兴趣区域进行检测
4. **异步检测**：检测与视频流解耦，避免阻塞
5. **模型量化**：使用INT8量化加速推理

---

**开发者**: csu·pan  
**最后更新**: 2026-05-14
