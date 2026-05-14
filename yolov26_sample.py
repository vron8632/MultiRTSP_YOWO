# -*- coding:utf-8 -*-
# 开发人员 : csu·pan-_-||
# 开发时间 : 2026/5/14 下午1:32
# 文件名称 : yolov26_sample.py
# 开发工具 : PyCharm
# 功能描述 : Use a trained YOLO26n model to run predictions on images.
# 注意: OpenCV 4.8.1 与 Ultralytics 存在兼容性问题，需要特殊处理

from ultralytics import YOLO
import urllib.request
import os
import numpy as np

# Load a model
model = YOLO("yolo26n.pt")         # load an official model
# model = YOLO("path/to/best.pt")    # load a custom model

# Predict with the model
# 方案1: 使用本地图片（推荐）
image_path = "bus.jpg"
# 加载预训练的YOLO26模型
model = YOLO("yolo26n.pt")

# 使用模型对图像执行对象检测
results = model(source=image_path, save=True)

results[0].show()  # Display results
# Access the results
for result in results:
    xywh = result.boxes.xywh       # center-x, center-y, width, height
    xywhn = result.boxes.xywhn     # normalized
    xyxy = result.boxes.xyxy       # top-left-x, top-left-y, bottom-right-x, bottom-right-y
    xyxyn = result.boxes.xyxyn     # normalized
    names = [result.names[cls.item()] for cls in result.boxes.cls.int()]     # class name of each box
    confs = result.boxes.conf      # confidence score of each box