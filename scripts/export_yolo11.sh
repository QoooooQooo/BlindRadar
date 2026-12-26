#!/usr/bin/env bash
# 可选升级脚本：将检测模型从内置的 YOLOv3Int8LUT 升级为更快的 YOLO11n Core ML（含 NMS）
# 用法：bash scripts/export_yolo11.sh
set -euo pipefail

echo ">>> 创建临时虚拟环境并安装 ultralytics + coremltools..."
python3 -m venv .venv_export
source .venv_export/bin/activate
pip install --upgrade pip
pip install ultralytics coremltools

echo ">>> 导出 yolo11n.mlpackage (nms=True, 适配 Apple Neural Engine)..."
python3 -c '
from ultralytics import YOLO
model = YOLO("yolo11n.pt")
model.export(format="coreml", nms=True, half=True)
'

echo ">>> 拷贝到 BlindRadar/Models/yolo11n.mlpackage..."
rm -rf BlindRadar/Models/yolo11n.mlpackage
mv yolo11n.mlpackage BlindRadar/Models/yolo11n.mlpackage
rm -f yolo11n.pt

echo ""
echo "✅ 导出完成！请在 Xcode 左侧项目导航栏将 BlindRadar/Models/yolo11n.mlpackage 拖入 BlindRadar Target。"
echo "   ObjectDetectorEngine 会自动优先加载 yolo11n，无需修改任何 Swift 代码！"
