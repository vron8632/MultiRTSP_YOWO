#!/bin/bash
# RTSP + YOLOv26 快速启动脚本

echo "=========================================="
echo "  RTSP多路视频流 + YOLOv26目标检测系统"
echo "=========================================="
echo ""

# 检查模型文件
if [ ! -f "yolo26n.pt" ]; then
    echo "❌ 错误: 未找到YOLO模型文件 yolo26n.pt"
    exit 1
fi

# 检查摄像头配置文件
if [ ! -f "测试摄像头地址.txt" ]; then
    echo "❌ 错误: 未找到摄像头配置文件"
    exit 1
fi

echo "✓ YOLO模型: yolo26n.pt (5.3MB)"
echo "✓ 摄像头配置: 测试摄像头地址.txt"
echo ""

# 设置帧率（可选）
export RTSP_FPS_CAP=${1:-15}
echo "⚙️  帧率限制: ${RTSP_FPS_CAP} FPS"
echo ""

echo "正在启动服务器..."
echo "访问地址: http://localhost:8090"
echo ""
echo "按 Ctrl+C 停止服务器"
echo "=========================================="
echo ""

# 启动服务器
python server.py
