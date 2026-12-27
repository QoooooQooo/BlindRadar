# BlindRadar（盲人雷达）

**100% 离线运行的 iOS 视障辅助视觉导航与寻物 App** — 专为无网/弱网环境（电梯轿厢、地下车库、地铁站台、高铁/飞机客舱、医院放射科等）及日常居家、酒店、公共场所设计，全部视觉识别、OCR 与测距均在 iPhone 本地完成，零云端依赖、零隐私泄露。

## 核心架构

### 1. 双引擎协同（全部端侧离线）
- **高速纯视觉找物引擎 — Google `OWL-ViT v2`（Apple CoreML ANE · 640×640 iOS 18 原生 Flash Attention FP16）**
  - 100% 全图无裁切、零自回归、零 YOLO；iPhone 17 Pro 实测 **~4.5 FPS（~220ms/帧）**，权重仅 171 MB；
  - 离线预编译 **180 大类 · 1,409 个中文口语别名 · 552 维查询向量**（仅 1.1 MB），覆盖居家百件、酒店客房、机场/火车站/地铁/客舱、写字楼/图书馆、商场/超市/餐厅、医院/银行及弱网死角，并用硬负样本压制相似误报（如剃须刀 vs 遥控器、鞋盒 vs 鞋子）。
- **深度理解与读字引擎 — `Qwen3-VL-2B-Instruct-4bit`（Apple MLX，含本地魔改 `Packages/mlx-swift-lm`）**
  - 与 `OWL-v2` 常驻共存（总占 ~1.83 GB，免费 3 GB 内存上限下仍余 >1.1 GB），按需触发，绝不拖慢实时寻物；
  - 搭配苹果原生 **1440px Vision OCR**，`temperature = 0.0` 确定性零随机输出，杜绝重复播报与示例泄漏幻觉。

### 2. 物理隔离的两大场景入口（支持调试模式 & 盲人纯净 4 键模式）
- **`🧭 全景导览`**：先判环境（`居家/酒店` · `交通/客舱` · `写字楼/图书馆` · `商场/超市/餐厅` · `医院/银行` · `车库/电梯/通道` · `室外/公园`，支持自动识别与顶部一键锁定），严禁无关材质废话，优先播报通道障碍、门牌/登机口/检票口/楼层索引/商铺招牌与方向。
- **`🔍 精细识物 / 读字`**：960px 超清 + 1440px OCR，专注近距离精准辨析相似物品（空调遥控器 vs 电视遥控器 vs 电动剃须刀、水杯材质）与读药盒/包装/疏散图/告示牌文字。

### 3. ARKit + LiDAR 实时测距与盲人无障碍体验
- **4+ FPS 实时眼见为实**：禁用跨房间历史 ARKit 锚点防漂移误导；当前镜头锁定目标后由 ARKit + LiDAR 提供精准米级物理距离、60 FPS 光流防抖追踪、触觉震动微调与 12 秒防走过提醒；
- **盲人无障碍底线**：兼容 iOS 原生 VoiceOver（双指双击 Magic Tap / 双指画 Z 急停）、默认 A2DP 3D 立体声 + AirPods 头部追踪听声辨位、时钟方位引导（如“2点钟方向，1.2米”）、支持 iPhone 操作按钮与快捷指令盲操。

## 目录结构
- `BlindRadar/` — iOS SwiftUI / ARKit / CoreML / MLX 主工程源码
- `Packages/mlx-swift-lm/` — 本地魔改版 `mlx-swift-lm`（原生 Metal GatedDelta 寄存器融合 Shader、零掩码 ViT Flash Attention、末 Token Prefill Logits、混合模型 KV 量化修复）
- `scripts/owlv2/` — 离线导出脚本：
  - `export_owlv2_fast640.py`：将 `google/owlv2-base-patch16-ensemble` 导出为 iOS 18 原生 Flash Attention FP16 CoreML 模型
  - `build_master_vocab.py`：离线编码 180 大类 / 1,409 中文口语别名至 `owlv2_queries.bin` + `owlv2_vocab.json`

## 分支说明
- `main`：完整稳定基线（180 类离线词表 + 7 大场景全景导览 + 精细识物 + 4.5 FPS OWL-v2）
- `perf/metal4-inferrax-accel`：参考 `inferrax` 架构的推理引擎提速分支（砍掉 33 次 GPU→CPU 同步、缓存 ViT 位置编码与 RoPE、放宽 `eval` 流水线打断、32px 零二次缩放、64MB 温热 Metal 缓冲池）
