import Foundation
import CoreGraphics

/// 本地视觉大模型选项（全部通过 Apple MLX 在 iPhone 17 Pro 离线运行）
enum SceneQAModelKind: String, CaseIterable, Identifiable {
    case mlxLFM3VL2B = "LiquidAI/LFM3-VL-2B-MLX-4bit"
    case mlxQwen3VL2B = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
    case mlxQwen35_08B = "mlx-community/Qwen3.5-0.8B-4bit"
    case mlxFastVLM05B = "mlx-community/FastVLM-0.5B-bf16"
    case mlxQwen25VL3B = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"

    var id: String { rawValue }

    var shortTitle: String {
        switch self {
        case .mlxLFM3VL2B: return "LFM3-VL·2B"
        case .mlxQwen35_08B: return "Qwen3.5·0.8B"
        case .mlxQwen3VL2B: return "Qwen3-VL·2B"
        case .mlxFastVLM05B: return "FastVLM·0.5B"
        case .mlxQwen25VL3B: return "Qwen2.5·3B"
        }
    }

    var displayName: String {
        switch self {
        case .mlxLFM3VL2B: return "Liquid LFM3-VL-2B 强招牌/箭头眼 (4-bit)"
        case .mlxQwen35_08B: return "Qwen3.5-0.8B 极速快筛眼 (4-bit)"
        case .mlxQwen3VL2B: return "Qwen3-VL-2B 材质精判眼 (4-bit)"
        case .mlxFastVLM05B: return "Apple FastVLM-0.5B（极速首字）"
        case .mlxQwen25VL3B: return "Qwen2.5-VL-3B 中文强版 (4-bit)"
        }
    }

    var sizeHint: String {
        switch self {
        case .mlxLFM3VL2B: return "约 1.50 GB · 混合架构超省显存，招牌/箭头/路标极强"
        case .mlxQwen35_08B: return "约 620 MB · L1 极速快筛，快 2~3 倍、最省内存"
        case .mlxQwen3VL2B: return "约 1.7 GB · L2 精判材质/插口/细节"
        case .mlxFastVLM05B: return "约 1.1 GB · 苹果自研极速视觉编码器"
        case .mlxQwen25VL3B: return "约 2.9 GB · 3B 深度理解"
        }
    }

    /// mlx-swift-lm 中使用 Qwen3VLProcessor 的模型需补做 sRGB Gamma 校正；
    /// LFM3VLProcessor 内置 inSRGBToneCurveSpace，无需重复校正。
    var needsQwen3SRGBWorkaround: Bool {
        self == .mlxQwen3VL2B || self == .mlxQwen35_08B
    }

    /// 2B+ 强视觉精判模型（用于全景导览、指示牌读箭头、精细识物与目标验真）
    var isStrong2BOrLarger: Bool {
        self == .mlxLFM3VL2B || self == .mlxQwen3VL2B || self == .mlxQwen25VL3B
    }
}

/// VLM 下载/加载状态
enum VLMDownloadState: Equatable {
    case sdkNotInstalled
    case notDownloaded
    case cachedOnDisk(sizeMB: Int)
    case downloading(progress: Double, detail: String)
    case loadingIntoMemory
    case ready
    case failed(String)

    var isDownloading: Bool {
        if case .downloading = self { return true }
        if case .loadingIntoMemory = self { return true }
        return false
    }

    var shortBadge: String {
        switch self {
        case .sdkNotInstalled: return "缺少 MLX 包"
        case .notDownloaded: return "未下载"
        case .cachedOnDisk(let mb): return "已缓存 \(mb)MB"
        case .downloading(let p, _): return "下载中 \(Int(p * 100))%"
        case .loadingIntoMemory: return "加载中..."
        case .ready: return "已就绪"
        case .failed: return "下载失败"
        }
    }
}

/// 视觉大模型图像输入分辨率档次（速度 vs 材质/插口细节清晰度）
enum ScanTier: String, CaseIterable, Identifiable {
    case fast = "fast"
    case balanced = "balanced"
    case fine = "fine"

    var id: String { rawValue }

    var shortTitle: String {
        switch self {
        case .fast: return "🚀 极速 320px"
        case .balanced: return "⚖️ 均衡 480px"
        case .fine: return "🔬 高清 768px"
        }
    }

    var imageLongSide: CGFloat {
        switch self {
        case .fast: return 320
        case .balanced: return 480
        case .fine: return 768
        }
    }

    var voiceDescription: String {
        switch self {
        case .fast: return "已切到极速档，320像素扫视最快。"
        case .balanced: return "已切到均衡档，480像素兼顾速度与细节。"
        case .fine: return "已切到高清档，768像素看清地面体重秤、插口与小字。"
        }
    }
}

/// 端侧实时寻物全图分辨率档位（100% 完整全画面无裁切，绝不漏掉边缘物品）
enum SearchResolutionPreset: String, CaseIterable, Identifiable {
    case full512 = "512_full"
    case full768 = "768_full"
    case full960 = "960_full"
    case full1500 = "1500_full"

    var id: String { rawValue }

    var shortTitle: String {
        switch self {
        case .full512: return "⚡512全图"
        case .full768: return "🚀768全图"
        case .full960: return "📐960全图"
        case .full1500: return "🔬1500全图"
        }
    }

    var targetLongSide: CGFloat {
        switch self {
        case .full512: return 512
        case .full768: return 768
        case .full960: return 960
        case .full1500: return 1472
        }
    }

    var detailDescription: String {
        switch self {
        case .full512: return "512px 极速全图（288×512，3GB 免费账号最稳最快）"
        case .full768: return "768px 高清全图（448×768，默认防闪退且 >1 FPS）"
        case .full960: return "960px 超清全图（544×960，3GB 免费账号物理极限）"
        case .full1500: return "1500px 极限全图（832×1472，需付费解锁 6GB+ 内存，不足自动保命降档）"
        }
    }
}

/// 场景环境分类（全面覆盖居家酒店、公共生活场景与弱网/断网离线死角，默认自动判断也可一键锁定）
enum SceneEnvironmentMode: String, CaseIterable, Identifiable {
    case auto = "auto"
    case homeHotel = "home_hotel"
    case transitHub = "transit_hub"
    case officeLibrary = "office_library"
    case mall = "mall"
    case hospitalBank = "hospital_bank"
    case offlineDeadZone = "offline_deadzone"
    case outdoor = "outdoor"

    var id: String { rawValue }

    var shortTitle: String {
        switch self {
        case .auto: return "🌐自动场景"
        case .homeHotel: return "🏠居家/酒店"
        case .transitHub: return "🚆交通/客舱"
        case .officeLibrary: return "🏢写字楼/图书馆"
        case .mall: return "🛍️商场/超市/餐厅"
        case .hospitalBank: return "🏥医院/银行"
        case .offlineDeadZone: return "🅿️车库/电梯/通道"
        case .outdoor: return "🛣️室外/公园"
        }
    }

    var voiceTitle: String {
        switch self {
        case .auto: return "自动识别全场景"
        case .homeHotel: return "居家与酒店房间模式"
        case .transitHub: return "机场车站与车厢客舱模式"
        case .officeLibrary: return "写字楼与图书馆模式"
        case .mall: return "商场超市与餐厅模式"
        case .hospitalBank: return "医院与银行大厅模式"
        case .offlineDeadZone: return "地下车库电梯与无信号通道模式"
        case .outdoor: return "室外道路与公园步道模式"
        }
    }
}

/// 物理隔离的视觉强模型理解模式 + 自动巡航事件模式 + 自由语音问答
enum SceneInspectMode: Equatable {
    /// 按钮 1【单次看前方 / 全景导览】：单点触发一次完整场景播报
    case panoramicGuide(environment: SceneEnvironmentMode)
    /// 按钮 2【实时巡航（事件驱动）】：1.8秒周期静默巡检，有新障碍/门牌/指引牌/路口才用极简口语播报，无事输出“无”保持静音
    case eventCruise(environment: SceneEnvironmentMode)
    /// 指示牌/路牌专项读图：结合 1440px OCR 与视觉箭头方向（← → ↑）完整播报所有目的地与牌子自身方位
    case signboardRead
    /// 按钮 3【精细识物/读文字】：用强模型(2B) + 1440px OCR 精细区分相似物（空调/电视遥控器、剃须刀、水杯材质）与读包装文字
    case closeUpDetail
    /// 自由语音提问
    case voiceQuestion
}

/// 用户的固定语音系统指令分类
enum VoiceIntent: Equatable {
    /// 【最高优先级】停 / 停止 / 取消 / 找到了 / 闭嘴
    case stopAll
    /// 室外/楼道实测语音意见与报错记录（如“记录问题：刚才电梯牌没报出来”）
    case recordFieldFeedback(note: String)
    /// 确认详细朗读刚才主动询问的长告示牌（如“好的” / “念吧” / “详细读”）
    case confirmReadPendingNotice
    /// 纠正当前错框（如“不是这个” / “认错了” / “换一个”）
    case rejectCurrentTarget
    /// 开启实时安全巡航（独立于单次看前方）
    case startOutdoorCruise
    /// 空间建图：连续场景扫描 + 批量把画面中所有物品绑定到 ARKit 3D 锚点
    case startSceneMapping
    /// 清空旧空间并重新扫描建图（当房间物品大面积变动时）
    case rescanSceneMapping
    /// 手动持久化保存当前房间的 ARWorldMap + 3D 物品锚点图谱
    case saveSpatialMap
    /// 播报已绑定的 3D 空间锚点物品清单（如“空间里有什么”、“扫描了什么”）
    case listSpatialCatalog
    /// 找XX：优先查已绑定的 3D 锚点直导，未命中则实时视觉寻物 + 避障
    case findObject(targetName: String)
    /// 找物指令未命中有效居家词库（如“找什么”、“找东西”）→ 礼貌反问，绝不瞎搜
    case clarifySearchTarget
    /// 查最近 10 分钟时空记忆（如“刚才有没有看到剪刀”、“两分钟内有没有水杯”）
    case recallMemory(targetName: String)
    /// 读XX：离线原图高清 OCR + 大模型整理
    case readContent(subject: String?)
    /// 看XX：单次视觉大模型精准识图（只报一次，不废话重复）
    case lookAt(question: String)
    /// 环境变化播报开关
    case startLiveNarration
    /// 开灯 / 关灯
    case setTorch(enabled: Bool)
    /// 切换视觉清晰度档次（极速 / 均衡 / 高清）
    case setScanTier(ScanTier)
}
