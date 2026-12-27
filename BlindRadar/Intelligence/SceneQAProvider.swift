import Foundation
import CoreVideo

/// 视觉大模型问答上下文（纯 VLM + 三区 LiDAR 障碍测距 + 持续寻物目标）
struct SceneQAContext {
    let question: String
    /// 若正在持续寻找某个物品，传入目标名称，触发“目标方位 + 障碍物距离 + 危险警示”专用导航模式
    let searchTarget: String?
    let currentFrame: CVPixelBuffer?
    /// iPhone Pro LiDAR 实测三区（左 / 正前 / 右）障碍距离
    let zoneDepth: LiDARZoneDepth
    let ocrLines: [String]
    /// 当前用户的视觉分辨率档次（320 / 480 / 768）
    let scanTier: ScanTier
    /// 物理隔离的理解模式（全景导览 / 精细识物读字 / 自由问答）
    let inspectMode: SceneInspectMode

    init(
        question: String,
        searchTarget: String?,
        currentFrame: CVPixelBuffer?,
        zoneDepth: LiDARZoneDepth,
        ocrLines: [String],
        scanTier: ScanTier,
        inspectMode: SceneInspectMode = .voiceQuestion
    ) {
        self.question = question
        self.searchTarget = searchTarget
        self.currentFrame = currentFrame
        self.zoneDepth = zoneDepth
        self.ocrLines = ocrLines
        self.scanTier = scanTier
        self.inspectMode = inspectMode
    }
}

/// 统一的场景问答提供者协议（支持流式边生成边分句朗读）
protocol SceneQAProvider: AnyObject {
    var providerName: String { get }
    var isAvailable: Bool { get }
    func answer(
        context: SceneQAContext,
        onStreamText: ((String) -> Void)?,
        onSentenceReady: ((String) -> Void)?
    ) async -> String
}
