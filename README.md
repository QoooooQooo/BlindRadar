# BlindRadar（盲人雷达）— iPhone 17 Pro 端侧毫秒级视觉辅助原型

专为视障人士打造的 **100% 离线、毫秒级响应** iOS 原生视觉辅助原型，解决通用视觉大模型 App“原地转圈漏报、延迟 3~4 秒”的核心痛点。

## 核心架构（快慢双通道）

1. **快通道（15~35ms / 30~60 FPS，零队列积压）**：
   * **ARKit + LiDAR 深度同步**：在 iPhone 17 Pro 上同步获取相机画面与平滑激光雷达深度图（`smoothedSceneDepth`）。
   * **Core ML NPU 极速目标检测**：内置 Apple 官方 `ObjectDetector.mlmodel`（YOLOv3Int8LUT，80 类物体），直接跑在 Neural Engine 上，并带 EMA 平滑与 0.65s 抗模糊保持窗口。
   * **倒车雷达式声效 + CoreHaptics 震动**：首次扫到目标瞬间响起锁定双音 + 强震动；随后离目标越近嘀嘀声越急促，越对准正中音调越高。
   * **3 分钟滚动视觉记忆**：即便目标此刻不在视野中，也会提示“刚才几十秒前在视野里出现过”。
2. **按需慢通道（绝不拖慢实时扫描）**：
   * **Apple Vision 离线 OCR**：说“读文字”或“上面写的什么”，约 80ms 离线朗读中英文标签/药盒文字。
   * **混合场景问答**：说“我在哪里 / 眼前有什么”，默认使用 100% 离线的 `LocalSpatialQAProvider`（融合 NPU 物体 + LiDAR 距离 + OCR + 空间记忆），同时已内置 `MLXFastVLMProvider`（接入 Apple MLX Swift 后即自动升级为离线 **Qwen2.5-VL 3B / FastVLM**）。
3. **未来硬件扩展**：
   * 已抽象 `FrameSource` 协议，后续接入防水 **ESP32-S3（OpenGlass 协议）** 外置蓝牙摄像头时，只需新增一个 `ESP32BLECameraEngine` 实现即可无缝切换。

---

## Xcode 装好后，3 分钟跑在你的 iPhone 17 Pro 上（无需花 \$99 开发者账号）

### 第 1 步：打开工程
双击打开 `BlindRadar.xcodeproj`。

### 第 2 步：用免费 Apple ID 自动签名
1. 点击左侧蓝色工程图标 **BlindRadar** → 选中 TARGETS 下的 **BlindRadar** → 切换到 **Signing & Capabilities** 标签。
2. 勾选 **Automatically manage signing**。
3. 在 **Team** 下拉菜单选择你自己的 Apple ID（如果还没登录，点击 `Add Account...` 登录你的普通 Apple ID）。
4. 把 **Bundle Identifier** 改成全球唯一的名字（例如 `com.你的名字.BlindRadar`）。

### 第 3 步：连接 iPhone 17 Pro 并运行
1. 用数据线将 iPhone 17 Pro 连接到 Mac，在手机上点“信任此电脑”。
2. 在手机 **设置 → 隐私与安全性 → 开发者模式** 中开启开发者模式（若尚未开启，按提示重启一次）。
3. 在 Xcode 顶部设备栏选择你的 **iPhone 17 Pro**，按 **`Cmd + R`** 编译安装。
4. 首次安装后，如提示“未受信任的开发者”，到手机 **设置 → 通用 → VPN与设备管理** 中点击信任你的 Apple ID 即可打开。

---

## 闭眼测试推荐流程

1. 打开 App，授权摄像头、麦克风与语音识别（顶部 HUD 会实时显示 `NPU xx ms · xx FPS · LiDAR开启`）。
2. 把杯子放在桌上任意位置，背对或侧对桌子。
3. **点击屏幕任意位置**，说出：**“我的杯子找不到了”**（或直接点底部绿色“找杯子”按钮）。
4. 原地慢慢转身扫描，感受镜头扫过杯子的瞬间：**立刻响起清脆“叮-咚”锁定音 + 震动 + 语音报方位与 LiDAR 距离**，随后像倒车雷达一样引导你伸手摸到杯子。
5. 试试对准房间说：**“眼前有什么”** 或对准书本/药盒说：**“读一下文字”**。

---

## 进阶升级（可选）

### 升级 1：换更轻更准的 YOLO11n Core ML 模型
运行项目自带的一键导出脚本：
```bash
bash scripts/export_yolo11.sh
```
然后将生成的 `BlindRadar/Models/yolo11n.mlpackage` 拖入 Xcode 工程，`ObjectDetectorEngine` 会自动优先加载它，无需改代码。

### 升级 2：开启 Apple MLX 本地大模型（Qwen2.5-VL 3B / FastVLM）
在 Xcode 菜单选择 **File → Add Package Dependencies...**，输入：
```text
https://github.com/ml-explore/mlx-swift-lm
```
勾选添加 **`MLXVLM`** 和 **`MLXLMCommon`** 到 `BlindRadar` Target，并在 **Signing & Capabilities** 点击 `+ Capability` 添加 **Increased Memory Limit**。项目内的 `MLXFastVLMProvider.swift` 会通过 `#if canImport(MLXVLM)` 自动激活！
