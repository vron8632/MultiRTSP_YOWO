#!/usr/bin/env python3
"""
yolo26n.pt → yolo26n.rknn (RK3588 NPU)
==============================================
关键修正: 去除 NMS 层（NPU 不支持），输出 raw 检测头，
在 RK3588 的 CPU 上做 decode + NMS 后处理。

ONNX 输出:  boxes=(1,4,8400), scores=(1,80,8400)
          8400 = 80*80 + 40*40 + 20*20 (3个尺度)

用法:
  pip install rknn-toolkit2==2.3.2 ultralytics onnx onnxruntime onnxscript
  python convert_model.py

产出: yolo26n.rknn
"""
import os, sys
import torch
import torch.nn as nn
from ultralytics import YOLO
from rknn.api import RKNN

PT_MODEL = "yolo26n.pt"
ONNX_OUT = "yolo26n_raw.onnx"
RKNN_OUT = "yolo26n.rknn"
IMG_SIZE = (640, 640)

# ============================================================
# Step 1: 导出无 NMS 的 ONNX（backbone + neck + detect convs）
# ============================================================
def export_onnx_raw():
    print(f"[1/3] 导出无 NMS 的 ONNX → {ONNX_OUT}")

    model = YOLO(PT_MODEL)
    m = model.model       # DetectionModel
    m.eval()
    detect = m.model[-1]  # Detect head

    class RawDetect(nn.Module):
        """Backbone(0..22) + 检测头 convs, 无 NMS"""
        def __init__(self, backbone_seq, detect_head):
            super().__init__()
            self.seq = backbone_seq  # nn.Sequential([0..22])
            self.nl = detect_head.nl
            self.cv2 = detect_head.cv2
            self.cv3 = detect_head.cv3
            self.reg_max = detect_head.reg_max
            self.nc = detect_head.nc

        def forward(self, x):
            # ---- backbone + neck (同 _predict_once) ----
            y = []
            for layer in self.seq:
                if layer.f != -1:
                    x = y[layer.f] if isinstance(layer.f, int) else [
                        x if j == -1 else y[j] for j in layer.f
                    ]
                x = layer(x)
                y.append(x)

            feats = [y[16], y[19], y[22]]  # 3 scale features

            # ---- 检测头 convs (cv2: box, cv3: cls) ----
            bs = feats[0].shape[0]
            boxes = torch.cat([
                self.cv2[i](feats[i]).view(bs, 4 * self.reg_max, -1)
                for i in range(self.nl)
            ], dim=-1)
            scores = torch.cat([
                self.cv3[i](feats[i]).view(bs, self.nc, -1)
                for i in range(self.nl)
            ], dim=-1)

            return boxes, scores

    wrapped = RawDetect(m.model[:23], detect)
    wrapped.eval()

    dummy = torch.randn(1, 3, *IMG_SIZE)
    torch.onnx.export(
        wrapped, dummy, ONNX_OUT,
        opset_version=12,
        input_names=["images"],
        output_names=["boxes", "scores"],
    )

    # 验证输出
    with torch.no_grad():
        b, s = wrapped(dummy)
    print(f"  boxes : {list(b.shape)}  值范围=[{b.min():.4f}, {b.max():.4f}]")
    print(f"  scores: {list(s.shape)}  值范围=[{s.min():.4f}, {s.max():.4f}]")
    print(f"  ✓ ONNX: {os.path.getsize(ONNX_OUT)/1024/1024:.1f} MB")


# ============================================================
# Step 2: ONNX → RKNN
# ============================================================
def onnx_to_rknn():
    print(f"[2/3] 转换 RKNN → {RKNN_OUT}")

    rknn = RKNN(verbose=False)
    ret = rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[1, 1, 1]],   # 不做归一化，输入 [0,1] float32
        target_platform="rk3588",
        quant_img_RGB2BGR=False,
    )
    assert ret == 0, f"config failed: {ret}"

    ret = rknn.load_onnx(model=ONNX_OUT)
    assert ret == 0, f"load_onnx failed: {ret}"

    ret = rknn.build(do_quantization=False)
    assert ret == 0, f"build failed: {ret}"

    ret = rknn.export_rknn(RKNN_OUT)
    assert ret == 0, f"export failed: {ret}"
    print(f"  ✓ RKNN: {os.path.getsize(RKNN_OUT)/1024/1024:.1f} MB")

    # ---- PC 端推理验证（与 ONNX 对比） ----
    print("\n[验证] PC 端推理...")
    rknn.init_runtime()
    import cv2, numpy as np
    import onnxruntime as ort

    img = cv2.imread("bus.jpg")
    x = cv2.resize(img, (640, 640))
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0  # [0,1]

    # RKNN 推理
    out = rknn.inference(inputs=[x[None]])  # NHWC
    print(f"  RKNN 输出数量: {len(out)}")
    for i, o in enumerate(out):
        print(f"  输出[{i}]: shape={list(o.shape)}  值范围=[{o.min():.4f}, {o.max():.4f}]")

    # ONNX 对比
    s = ort.InferenceSession(ONNX_OUT)
    onnx_out = s.run(None, {"images": np.transpose(x, (2,0,1))[None]})  # NCHW
    diff_b = np.abs(out[0] - onnx_out[0]).max()
    diff_s = np.abs(out[1] - onnx_out[1]).max()
    print(f"  ONNX对比: boxes_diff={diff_b:.4f}  scores_diff={diff_s:.4f}")
    if diff_b < 1.0 and diff_s < 1.0:
        print("  ✅ RKNN 与 ONNX 数值一致，转换正确！")
    else:
        print("  ⚠️ 有差异（应 < 1.0 才算通过）")

    rknn.release()


# ============================================================
# Step 3: 提示
# ============================================================
def print_guide():
    print()
    print("=" * 62)
    print("  转换完成！RK3588 后处理参考 (C/Python):")
    print("=" * 62)
    print("""
  RKNN 输出: boxes=(1,4,8400), scores=(1,80,8400)
  RKNN 输入: [0,1] float32 NHWC (RGB, 非BGR)

  8400 个 anchor = 80×80 + 40×40 + 20×20

  1. scores → sigmoid, 取每个 anchor 最高分类 + 得分

  2. 生成 anchor 网格 (offset=0.5):
       尺度 0 (stride=8):  (80×80)  cx = (col+0.5)*8,  cy=(row+0.5)*8
       尺度 1 (stride=16): (40×40)  cx = (col+0.5)*16, cy=(row+0.5)*16
       尺度 2 (stride=32): (20×20)  cx = (col+0.5)*32, cy=(row+0.5)*32

  3. boxes 解码 (ltrb 距离格式 → xywh):
       l,t,r,b = box[0], box[1], box[2], box[3]
       x1 = (anchor_cx - l) * stride
       y1 = (anchor_cy - t) * stride
       x2 = (anchor_cx + r) * stride
       y2 = (anchor_cy + b) * stride
       cx_dec = (x1 + x2) / 2
       cy_dec = (y1 + y2) / 2
       w_dec  = x2 - x1
       h_dec  = y2 - y1

  4. 阈值过滤 → NMS

  完整 Python 后处理参考见后。
""")


# ============================================================
# 完整后处理 Python 实现 (可在 RK3588 上直接使用)
# ============================================================
POST_PROCESS_CODE = r'''
import numpy as np

def postprocess(boxes, scores, conf_thres=0.45, iou_thres=0.45):
    """
    boxes:  (1, 4, 8400)  np.float32  raw distance predictions
    scores: (1, 80, 8400) np.float32  raw class logits (before sigmoid)
    return: list of dicts [{"box": [x1,y1,x2,y2], "conf": float, "cls": int}, ...]
    
    注意: 输出坐标在 [0,640] 范围内（对应 640x640 输入图像）
    """
    boxes = boxes[0]   # (4, 8400)
    scores = scores[0] # (80, 8400)
    nc = scores.shape[0]

    # sigmoid
    scores = 1 / (1 + np.exp(-scores))

    # max class per anchor
    max_scores = scores.max(axis=0)     # (8400,)
    max_cls = scores.argmax(axis=0)     # (8400,)

    # filter by confidence
    mask = max_scores > conf_thres
    if not mask.any():
        return []

    boxes = boxes[:, mask]
    max_scores = max_scores[mask]
    max_cls = max_cls[mask]
    n_anchors = boxes.shape[1]

    # Generate anchor grids for 3 scales
    strides = [8, 16, 32]
    feat_sizes = [(80, 80), (40, 40), (20, 20)]
    anchors = []  # list of (x, y, stride)
    for s, (h, w) in zip(strides, feat_sizes):
        for cy in range(h):
            for cx in range(w):
                anchors.append(((cx + 0.5), (cy + 0.5), s))

    # Filter anchors to match mask
    anchors = [a for a, m in zip(anchors, mask[0]) if m] if len(anchors) == 8400 else None
    # Actually simpler: reconstruct indices from mask
    # Let's do full decode:

    # Build all anchors first
    all_anchors = []
    for s, (h, w) in zip(strides, feat_sizes):
        for cy in range(h):
            for cx in range(w):
                all_anchors.append(((cx + 0.5), (cy + 0.5), s))
    all_anchors = np.array(all_anchors, dtype=np.float32)  # (8400, 3)  cx, cy, stride

    # Mask anchors
    valid_anchors = all_anchors[mask[0]] if len(mask.shape) > 1 else all_anchors[mask]
    ax, ay, strides_arr = valid_anchors[:, 0], valid_anchors[:, 1], valid_anchors[:, 2]

    # Decode boxes (ltrb → xywh)
    l, t, r, b = boxes[0], boxes[1], boxes[2], boxes[3]
    x1 = (ax - l) * strides_arr
    y1 = (ay - t) * strides_arr
    x2 = (ax + r) * strides_arr
    y2 = (ay + b) * strides_arr

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    # Convert to xyxy
    x1_out = cx - w / 2
    y1_out = cy - h / 2
    x2_out = cx + w / 2
    y2_out = cy + h / 2

    # NMS
    dets = []
    for i in range(len(valid_anchors)):
        dets.append([x1_out[i], y1_out[i], x2_out[i], y2_out[i],
                     max_scores[i], max_cls[i]])

    if len(dets) == 0:
        return []

    dets = np.array(dets)
    # Sort by confidence
    order = dets[:, 4].argsort()[::-1]
    dets = dets[order]

    keep = []
    while len(dets) > 0:
        keep.append(dets[0])
        if len(dets) == 1:
            break
        # Compute IoU
        xx1 = np.maximum(dets[0, 0], dets[1:, 0])
        yy1 = np.maximum(dets[0, 1], dets[1:, 1])
        xx2 = np.minimum(dets[0, 2], dets[1:, 2])
        yy2 = np.minimum(dets[0, 3], dets[1:, 3])
        w_iou = np.maximum(0, xx2 - xx1)
        h_iou = np.maximum(0, yy2 - yy1)
        inter = w_iou * h_iou
        area1 = (dets[0, 2] - dets[0, 0]) * (dets[0, 3] - dets[0, 1])
        area2 = (dets[1:, 2] - dets[1:, 0]) * (dets[1:, 3] - dets[1:, 1])
        iou = inter / (area1 + area2 - inter + 1e-6)
        dets = dets[1:][iou < iou_thres]

    result = []
    for d in keep:
        result.append({
            "box": [float(d[0]), float(d[1]), float(d[2]), float(d[3])],
            "conf": float(d[4]),
            "cls": int(d[5]),
        })
    return result
'''


# ============================================================
if __name__ == "__main__":
    export_onnx_raw()
    onnx_to_rknn()
    print_guide()
    print("=" * 62)
    print(f"产出: {RKNN_OUT} ({os.path.getsize(RKNN_OUT)/1024/1024:.1f} MB)")
    print("复制到 RK3588 后，使用 postprocess() 函数解码 boxes+scores。")
    print("=" * 62)
