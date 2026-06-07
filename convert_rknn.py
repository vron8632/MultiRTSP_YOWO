#!/usr/bin/env python3
"""
将 yolo26n.pt (Ultralytics) → yolo26n.rknn (RK3588 NPU)
修正版: 去除 NMS 层，输出 raw 检测头 (boxes + scores)，NMS 在后处理中做

使用方法:
  python convert_rknn.py

输出:
  yolo26n.rknn  — 包含 backbone + neck + 检测 head convs
  ONNX 输出: boxes=(1,4,8400), scores=(1,80,8400)

后处理参考 (C/RKNN SDK):
  1. 对 scores 做 sigmoid
  2. 生成 anchor 网格 (80x80 + 40x40 + 20x20)
  3. boxes = (boxes - 0.5) * stride + anchor_xy  (reg_max=1)
  4. NMS
"""
import os
import sys

# ---------- 配置 ----------
PT_MODEL = "yolo26n.pt"
ONNX_OUT = "yolo26n_raw.onnx"
RKNN_OUT = "yolo26n.rknn"
IMG_SIZE = (640, 640)

# ---------- Step 1: PT → 无NMS的ONNX ----------
def pt_to_onnx_raw():
    print(f"[1/3] 导出无 NMS 的 ONNX: {ONNX_OUT}")
    import torch
    from ultralytics import YOLO

    model = YOLO(PT_MODEL)
    m = model.model       # DetectionModel
    m.eval()
    detect = m.model[-1]  # Detect head

    class ModelWithoutNMS(torch.nn.Module):
        """Backbone + neck + detect head convs, 无 NMS 后处理"""
        def __init__(self, raw_model, detect_head):
            super().__init__()
            self.model = raw_model   # Sequential([0..22])
            self.detect = detect_head

        def forward(self, x):
            # ---- backbone + neck (同原始 _predict_once) ----
            y = []
            for layer in self.model:
                if layer.f != -1:
                    x = y[layer.f] if isinstance(layer.f, int) else [
                        x if j == -1 else y[j] for j in layer.f
                    ]
                x = layer(x)   # x 逐层更新
                y.append(x)

            # y[16], y[19], y[22] are the 3 scale features
            feats = [y[16], y[19], y[22]]

            # ---- detect head convs (forward_head) ----
            bs = feats[0].shape[0]
            boxes = torch.cat([
                self.detect.cv2[i](feats[i]).view(bs, 4 * self.detect.reg_max, -1)
                for i in range(self.detect.nl)
            ], dim=-1)
            scores = torch.cat([
                self.detect.cv3[i](feats[i]).view(bs, self.detect.nc, -1)
                for i in range(self.detect.nl)
            ], dim=-1)

            return boxes, scores

    wrapped = ModelWithoutNMS(m.model[:23], detect)
    wrapped.eval()

    dummy = torch.randn(1, 3, *IMG_SIZE)
    torch.onnx.export(
        wrapped,
        dummy,
        ONNX_OUT,
        opset_version=12,
        input_names=["images"],
        output_names=["boxes", "scores"],
    )

    # 验证输出
    with torch.no_grad():
        boxes, scores = wrapped(dummy)
    print(f"  boxes  shape: {boxes.shape}")
    print(f"  scores shape: {scores.shape}")
    print(f"  ✓ ONNX: {ONNX_OUT} ({os.path.getsize(ONNX_OUT)/1024/1024:.1f} MB)")
    return ONNX_OUT


# ---------- Step 2: ONNX → RKNN ----------
def onnx_to_rknn(onnx_path):
    print(f"[2/3] 转换 RKNN: {onnx_path} → {RKNN_OUT}")
    from rknn.api import RKNN

    rknn = RKNN(verbose=False)

    ret = rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform="rk3588",
        quant_img_RGB2BGR=False,
    )
    if ret != 0:
        print(f"❌ config 失败: {ret}")
        sys.exit(1)

    # 不要指定 outputs，让 RKN 自动识别所有输出
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print(f"❌ load_onnx 失败: {ret}")
        sys.exit(1)

    ret = rknn.build(do_quantization=False)  # FP16
    if ret != 0:
        print(f"❌ build 失败: {ret}")
        sys.exit(1)

    ret = rknn.export_rknn(RKNN_OUT)
    if ret != 0:
        print(f"❌ export 失败: {ret}")
        sys.exit(1)

    rknn.release()
    print(f"✓ RKNN: {RKNN_OUT}")


# ---------- Step 3: 验证 ----------
def verify_rknn():
    size_mb = os.path.getsize(RKNN_OUT) / 1024 / 1024
    print(f"[3/3] ✓ {RKNN_OUT} ({size_mb:.1f} MB)")
    print()
    print("=" * 55)
    print("  转换完成！后处理说明 (RK3588 端):")
    print("=" * 55)
    print("  RKNN 输出: boxes=(1,4,8400), scores=(1,80,8400)")
    print()
    print("  1. scores → sigmoid → 取每个 anchor 的最高分 + 对应类别")
    print("  2. 生成 anchor 网格 (3 个尺度: 80x80, 40x40, 20x20)")
    print("  3. boxes 解码 (reg_max=1):")
    print("       cx = (box[0] - 0.5 + anchor_x) * stride")
    print("       cy = (box[1] - 0.5 + anchor_y) * stride")
    print("       w  = box[2] * stride")
    print("       h  = box[3] * stride")
    print("  4. 阈值过滤 + NMS")
    print()


# ---------- 主流程 ----------
if __name__ == "__main__":
    if not os.path.exists(PT_MODEL):
        print(f"❌ 未找到 {PT_MODEL}")
        sys.exit(1)

    onnx_path = pt_to_onnx_raw()
    onnx_to_rknn(onnx_path)
    verify_rknn()
