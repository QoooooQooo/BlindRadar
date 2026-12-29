import Foundation
import SwiftUI
import ARKit
import CoreVideo
import Vision
import Combine
import MediaPlayer
import simd

/// 盲人居家寻物 & 识图体验版编排器（Qwen3-VL-2B 原生 2D 视觉锁框 + 60FPS 光流追踪 + 触觉微调震动 + 空间磁滞防乱跳）：
/// 1. 屏幕实时可视化锁框（TargetLockOverlayView）：一眼看清模型锁定的到底是不是垃圾桶/水杯/开关/插座！
/// 2. Qwen3-VL-2B 原生 bbox_2d 精准定位（大幅降误报）→ 一旦锁定立刻移交苹果原生 60FPS VNTrackObjectRequest + LiDAR 框内实测距离！
/// 3. 空间磁滞（Hysteresis）+ 沉稳低频播报（冷却 ≥ 4.0s）：
///    - 已经在镜头正中舒适区时，明确提示“目标在镜头内，正前 X.X 米”，绝不向左向右乱跳！
///    - 锁定后改由【触觉震动】引导手腕微调对准与靠近（偏边柔震、对准正中清脆强震），彻底解放听觉！
///    - 走过目标时由 ARKit 3D 锚点 0.01ms 喊转身（“走过了，向右转，0.9米”）。
@MainActor
final class BlindRadarViewModel: ObservableObject {

    // MARK: - 模型状态（默认主力 Qwen3.5-0.8B 1500px 极速寻物实测 + 可随时切 2B）
    @Published var selectedQAModel: SceneQAModelKind = .mlxQwen35_08B
    @Published var vlmStates: [SceneQAModelKind: VLMDownloadState] = [:]
    @Published var activeDownloadingVLM: SceneQAModelKind? = nil
    @Published var isDualCascadeActive: Bool = false
    @Published var scanTier: ScanTier = .fine
    @Published var searchResPreset: SearchResolutionPreset = .full1500
    @Published var lastInferenceMs: Int = 0
    @Published var rollingFPS: Double = 0
    @Published var lastInputDimsText: String = ""
    @Published var liveAvailableMemoryMB: Int = 0
    /// 纯 Vision Transformer 开放词表检测引擎（Google OWL-ViT v2 CoreML ANE）：零 YOLO、零自回归，与 Qwen3-VL-2B 共存随时切换！
    @Published var isOWLv2Ready: Bool = false
    @Published var owlv2StatusText: String = "未安装 OWL-v2"
    @Published var useOWLv2FastDetector: Bool = true
    /// 全景导览环境模式（默认自动区分 室内房间 / 建筑内部 / 室外户外，也可一键手动锁定）
    @Published var preferredSceneEnvironment: SceneEnvironmentMode = .auto
    /// 最近一次全景导览自动判定出的环境标签（如“室内房间”“建筑内部”“室外户外”）
    @Published var detectedEnvironmentBadge: String? = nil
    /// 强模型精判开关（仅在点击「全景导览」「精细识物/读字」或语音问细节时启用 Qwen3-VL-2B，绝不在高速寻物时偷偷切模型！）
    @Published var useStrong2BForInspection: Bool = true
    @Published var isSceneChangeNarrationEnabled: Bool = false
    /// 物理独立于“单次看前方”的【实时安全巡航】模式（1.8秒事件驱动 + 60Hz 来车TTC/坑沟跌落/悬空撞头，有事才播、无事闭嘴！）
    @Published var isOutdoorCruiseEnabled: Bool = false
    /// 测试期全量留存图片（默认开启；关闭切换为日常 10 分钟滚动自动清理）
    @Published var isTestRetentionMode: Bool = ScanDebugLogger.shared.isTestRetentionMode {
        didSet { ScanDebugLogger.shared.isTestRetentionMode = isTestRetentionMode }
    }
    @Published var fieldFeedbackCount: Int = 0
    @Published var cloudQueuedVectors: Int = CloudVectorSyncClient.shared.pendingCount
    @Published var isSceneMappingEnabled: Bool = false
    @Published var isAnsweringScene: Bool = false
    @Published var useChinaMirror: Bool = false {
        didSet { mlxQA.useChinaMirror = useChinaMirror }
    }
    @Published var isShowingModelManager: Bool = false

    // MARK: - 视觉锁框 & 找物 & 20分钟时空记忆与持久化 3D 锚点状态
    @Published var activeSearchTarget: String? = nil
    @Published var lockedVisualTarget: LockedVisualTarget? = nil
    @Published var rejectedVisualCandidate: RejectedVisualCandidate? = nil
    @Published var showARAnchors: Bool = false
    @Published var show3DMesh: Bool = false
    @Published var rememberedAnchors: [SpatialMemoryBuffer.RememberedObject] = []
    @Published var captionCards: [SpatialMemoryBuffer.SpatialCaptionCard] = []
    @Published var voxelNodes: [SpatialMemoryBuffer.SpatialVoxelNode] = []
    @Published var inspectedZoneCard: SpatialMemoryBuffer.SpatialCaptionCard? = nil
    @Published var inspectedVoxelNode: SpatialMemoryBuffer.SpatialVoxelNode? = nil
    @Published var guidedAnchorObject: SpatialMemoryBuffer.RememberedObject? = nil
    @Published var anchorGuidanceBanner: String? = nil
    @Published var roomMapStatusBadge: String? = nil
    @Published var suggestRescanBanner: Bool = false
    @Published var memoryKeyframeCount: Int = 0
    @Published var cameraWorldPos = SIMD3<Float>(0, 0, 0)
    @Published var cameraYawDeg: Float = 0
    @Published var cameraPitchDeg: Float = 0
    @Published var detectedFloorY: Float? = nil
    @Published var isRecordingDataset: Bool = false
    @Published var recordedDatasetFrames: Int = 0
    @Published var avgVoxelStdDevM: Float = 0
    @Published var latestCameraTransform: simd_float4x4 = matrix_identity_float4x4
    @Published var minimapUserPosXZ = SIMD2<Float>(0, 0)
    @Published var minimapUserFwdXZ = SIMD2<Float>(0, -1)
    @Published var minimapTrailXZ: [SIMD2<Float>] = []
    @Published var minimapKeyframePositionsXZ: [SIMD2<Float>] = []
    @Published var isListening: Bool = false
    @Published var liveTranscript: String = ""
    @Published var assistantMessage: String = "正在静默加载 Qwen3.5-0.8B 1500px 极速引擎..."

    // MARK: - 盲人安全与 LiDAR 三区状态
    @Published var zoneDepth = LiDARZoneDepth(leftMeters: nil, centerMeters: nil, rightMeters: nil)
    @Published var hasLiDAR: Bool = false
    @Published var isCollisionShieldEnabled: Bool = true
    @Published var collisionAlertText: String? = nil
    @Published var isAutoTorchEnabled: Bool = true
    @Published var isTorchActive: Bool = false
    @Published var cameraCoachHint: String? = nil
    @Published var isSoundEffectsOn: Bool = true {
        didSet { radarEngine.isEnabled = isSoundEffectsOn }
    }
    /// Phase 2: 盲人低认知负荷时钟方位引导（默认开启：如“2点钟方向”，关闭切回精准度数）
    @Published var useClockFaceGuidance: Bool = true {
        didSet { RadarGuidanceEngine.useClockFaceGuidance = useClockFaceGuidance }
    }
    /// Phase 2: 开发者调试模式（默认开启便于核对 AR 坐标/帧率/采集；关闭立即进入极简固定 4 键盲人纯净 VoiceOver 界面！）
    @Published var isDebugModeEnabled: Bool = true
    /// Phase 2: 自定义播报语速（0.42~0.65，熟手盲人常偏好 0.54~0.60）
    @Published var speechRate: Float = 0.50 {
        didSet { speechEngine.speechRate = speechRate }
    }
    /// Phase 2: 是否允许语音指令切到蓝牙耳机麦（开启会在说话时临时降级为 HFP 单声道，默认关闭保持全时 A2DP 3D 立体声！）
    @Published var preferBluetoothMic: Bool = false {
        didSet {
            BlindRadarAudioSession.preferBluetoothMic = preferBluetoothMic
            BlindRadarAudioSession.configure(forVoiceListening: false)
        }
    }
    @Published var isVolumeKeyBlindControlEnabled: Bool = false {
        didSet {
            if isVolumeKeyBlindControlEnabled {
                volumeController.start()
            } else {
                volumeController.stop()
            }
        }
    }

    // MARK: - 底层引擎
    let cameraEngine = ARCameraEngine()
    private let ocrEngine = TextOCREngine()
    private let radarEngine = RadarGuidanceEngine()
    private let speechEngine = SpeechFeedbackEngine()
    private let voiceEngine = VoiceCommandEngine()
    private let volumeController = VolumeButtonController()
    private let mlxQA = MLXFastVLMProvider()
    private let owlv2Detector = OWLv2CoreMLDetector()
    private let cloudQA = CloudVLMProvider()
    private let spatialMemory = SpatialMemoryBuffer()
    private let datasetRecorder = DatasetRecorder()

    /// Phase 0 (F10): 合并 ARKit 后台队列到主线程的帧派发，避免主线程瞬时繁忙时积压多帧 ARFrame 卡死相机池
    private final class FrameDispatchGate {
        private let lock = NSLock()
        private var pending = false
        func tryAcquire() -> Bool {
            lock.lock()
            defer { lock.unlock() }
            if pending { return false }
            pending = true
            return true
        }
        func release() {
            lock.lock()
            pending = false
            lock.unlock()
        }
    }
    private let frameDispatchGate = FrameDispatchGate()

    // MARK: - 60FPS Vision 光流追踪器（零 YOLO，专门接力 Qwen3-VL-2B 的精确锁定框）
    private let trackQueue = DispatchQueue(label: "com.jack.blindradar.visionTrack", qos: .userInteractive)
    private var sequenceHandler = VNSequenceRequestHandler()
    private var lastTrackedObservation: VNDetectedObjectObservation?
    private var isTrackBusy = false
    private var lastTrackFrameTime: CFAbsoluteTime = 0
    private var lockedLabel: String = ""
    private var smoothedNormRect: CGRect?
    private var smoothedDistance: Float?

    // MARK: - 空间磁滞防乱跳 & 沉稳播报门控
    private enum StableHorizontalZone: String {
        case left = "偏左"
        case center = "在镜头正前方"
        case right = "偏右"
    }
    private var stableHorizontalZone: StableHorizontalZone = .center
    private var latestPacket: CameraFramePacket?
    private var liveLoopTask: Task<Void, Never>?
    private var lastSelfCheckTime: Date = .distantPast
    private var lastEmergencyVoiceTime: Date = .distantPast
    private var lastCoachSpeechTime: Date = .distantPast
    private var darkFrameStreak: Int = 0
    private var brightFrameStreak: Int = 0
    private var occludedFrameStreak: Int = 0
    private var hasAnnouncedLock: Bool = false
    /// 标记当前是否正在播报“未找到/疑似发现/核对误报/已排除”等非确认语音；一旦 2B 精确确认真目标立即强制截断并播报“已确认找到”！
    private var isSpeakingNonLockStatus: Bool = false
    private var lastSuspectedVoiceTime: Date = .distantPast
    /// 2帧出生防抖 + 3帧丢失宽限 + 同点 6.5 秒播报去重（彻底根治多疑似目标横跳与不停复读“已找到”）
    private var suspectCandidateRect: CGRect? = nil
    private var suspectCandidateStreak: Int = 0
    private var lockedConsecutiveMisses: Int = 0
    private var lastConfirmedAnnouncementPos: SIMD3<Float>? = nil
    private var lastConfirmedAnnouncementTime: Date = .distantPast
    private var lastVoiceUpdateTime: Date = .distantPast
    private var lastVoiceSpokenDist: Float? = nil
    private var lastVoiceSpokenZone: StableHorizontalZone? = nil
    private var lastSearchMissRemindTime: Date = .distantPast
    private var lastSceneAnnouncedForward: SIMD3<Float>? = nil
    private var lastSpokenContentNorm: String = ""
    private var lastSpokenContentTime: Date = .distantPast
    private var lastTargetWorldPos: SIMD3<Float>? = nil
    private var lastTargetSeenTime: Date = .distantPast
    private var lastTurnBackAlertTime: Date = .distantPast
    @Published var lastDynamicResTag: String = "动态自适应"
    private var lastDynamicForward: SIMD3<Float>? = nil
    private var lastDynamicTime: CFAbsoluteTime = 0
    private var currentAngularSpeedDegPerSec: Float = 0
    private var lastHDScanForward: SIMD3<Float>? = nil
    private var lastQwenVerifyTime: Date = .distantPast
    private var lastMapScanForward: SIMD3<Float>? = nil
    private var lastMapScanPosition: SIMD3<Float>? = nil
    private var lastMapVoiceSummaryTime: Date = .distantPast
    private var lastAutoSaveMapTime: Date = .distantPast
    private var lastAnchorGuideVoiceTime: Date = .distantPast
    private var guidedAnchorFacingMissCount: Int = 0
    private var staleAnchorsDetectedCount: Int = 0
    private var hasAnnouncedRelocalizedMap: Bool = false
    /// 本次寻物正在直导的窄区域文字卡 ID + 具体命中子区（左侧/正前/右侧，严格使用该子区独立的深度挂钩 3D 坐标！）
    private var guidedCaptionCardID: UUID? = nil
    private var guidedVoxelNodeID: UUID? = nil
    private var guidedCaptionZone: String = "正前"
    private var guidedTargetPitchDegrees: Float? = nil
    /// 本次寻物已经查过的重叠大区域/体素 ID
    private var triedCaptionCardIDsForCurrentSearch: Set<UUID> = []
    private var triedVoxelIDsForCurrentSearch: Set<UUID> = []
    /// 静止零推理省电门控：记录上次未命中的相机朝向与位置，静止不动时彻底休眠 GPU（省电降热 70%+）！
    private var lastMissScanForward: SIMD3<Float>? = nil
    private var lastMissScanPosition: SIMD3<Float>? = nil
    /// Khronos 遮挡提示冷却时间
    private var lastOcclusionHintTime: Date = .distantPast
    /// 实时硬件温控档位（nominal / fair / serious / critical）
    private var isThermalPowerSaverActive: Bool {
        let s = ProcessInfo.processInfo.thermalState
        return s == .serious || s == .critical
    }
    /// 本次寻物已被特写验真明确排除的 3D 误报位置黑名单（避免下一秒又重复框到同一个塑料袋/饮料瓶！）
    private var rejectedWorldPositionsForCurrentSearch: [SIMD3<Float>] = []
    /// 最近一次 OWL-v2 命中的 512 维特征向量与得分（用于 2B 纠错或“不是这个”时异步上传 Cloudflare 聚合云！）
    private var lastOwlEmbedding: [Float] = []
    private var lastOwlScore: Float = 0
    private var lastOwlNegScore: Float = 0
    /// 60Hz LiDAR 双向靠近 TTC、跌落坑沟与悬空撞头防抖追踪器
    private var prevCenterLiDARDist: Float? = nil
    private var prevCenterLiDARTime: CFAbsoluteTime = 0
    private var closingThreatStreak: Int = 0
    private var dropoffHazardStreak: Int = 0
    private var overheadHazardStreak: Int = 0
    private var lastDropoffAlertTime: Date = .distantPast
    private var lastOverheadAlertTime: Date = .distantPast
    private var lastVehicleTTCAlertTime: Date = .distantPast
    /// OWL-v2 5~18m 远距来车/电动车单目框宽膨胀率 TTC 追踪
    private var prevThreatWidthByLabel: [String: (width: CGFloat, ts: CFAbsoluteTime, streak: Int)] = [:]
    /// 1.8 秒自动巡航 15 秒同类事件去重冷却表 + 移动触发门控 + 待确认长告示牌缓存
    private var cruiseRecentPhrases: [String: Date] = [:]
    private var lastCruiseVLMForward: SIMD3<Float>? = nil
    private var lastCruiseVLMPosition: SIMD3<Float>? = nil
    private var lastCruiseVLMTime: Date = .distantPast
    private var lastSpokenAnnouncementForFeedback: String = ""
    private var lastCruiseOCRStrings: [String] = []
    private var pendingLongNoticeOCR: [String] = []
    private var pendingLongNoticeTime: Date = .distantPast
    private var downhillSlopeStreak: Int = 0
    private var lastDownhillAlertTime: Date = .distantPast

    private var memoryWarningObserver: NSObjectProtocol?
    private var intentActionObserver: NSObjectProtocol?

    init() {
        self.hasLiDAR = cameraEngine.isLiDARSupported
        self.vlmStates = mlxQA.modelStates
        self.isOWLv2Ready = owlv2Detector.isReady
        self.owlv2StatusText = owlv2Detector.statusDescription
        owlv2Detector.onReadyStateChanged = { [weak self] ready, desc in
            Task { @MainActor in
                self?.isOWLv2Ready = ready
                self?.owlv2StatusText = desc
                if ready {
                    self?.assistantMessage = "🦉 OWL-v2 纯视觉 Transformer 已就绪（与 \(self?.selectedQAModel.shortTitle ?? "Qwen") 并行共存）"
                }
            }
        }
        RadarGuidanceEngine.useClockFaceGuidance = self.useClockFaceGuidance
        speechEngine.speechRate = self.speechRate
        setupBindings()
        setupHeadphoneRemoteCommands()
        intentActionObserver = NotificationCenter.default.addObserver(
            forName: BlindRadarIntentBus.didReceiveActionNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.consumePendingSystemIntent()
            }
        }
        memoryWarningObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            guard let self = self else { return }
            self.mlxQA.releaseMemoryCache()
            if self.show3DMesh {
                self.show3DMesh = false
                self.cameraEngine.setMeshReconstruction(enabled: false)
            }
            self.assistantMessage = "🛡️ 收到系统内存预警，已自动清理显存缓存并关闭 3D 网格防闪退"
        }
    }

    deinit {
        if let obs = memoryWarningObserver {
            NotificationCenter.default.removeObserver(obs)
        }
        if let obs = intentActionObserver {
            NotificationCenter.default.removeObserver(obs)
        }
    }

    // MARK: - 生命周期

    func start() {
        UIApplication.shared.isIdleTimerDisabled = true
        cameraEngine.start()
        radarEngine.start()
        syncMemoryHUD()
        roomMapStatusBadge = nil
        if isVolumeKeyBlindControlEnabled {
            volumeController.start()
        }

        // 最优端侧黄金搭档：OWL-v2(171MB ANE) 专职 4.5 FPS 找物，2B 强模型（LFM3-VL-2B / Qwen3-VL-2B）常驻专职全景导览、招牌箭头读图与精细识物。
        // 优先恢复用户上次手动选择的强模型，方便 LFM3-VL-2B 与 Qwen3-VL-2B 一键 A/B 对比；磁盘无 2B 则回退 0.8B。
        let savedStrongRaw = UserDefaults.standard.string(forKey: "BlindRadar.preferredStrongModel")
        let savedStrong = savedStrongRaw.flatMap { SceneQAModelKind(rawValue: $0) }
        if let savedStrong, case .cachedOnDisk = vlmState(for: savedStrong) {
            selectedQAModel = savedStrong
            downloadAndLoadVLM(savedStrong)
        } else if useStrong2BForInspection && useOWLv2FastDetector,
           case .cachedOnDisk = vlmState(for: .mlxLFM3VL2B) {
            selectedQAModel = .mlxLFM3VL2B
            downloadAndLoadVLM(.mlxLFM3VL2B)
        } else if useStrong2BForInspection && useOWLv2FastDetector,
           case .cachedOnDisk = vlmState(for: .mlxQwen3VL2B) {
            selectedQAModel = .mlxQwen3VL2B
            downloadAndLoadVLM(.mlxQwen3VL2B)
        } else if case .cachedOnDisk = vlmState(for: .mlxQwen35_08B) {
            selectedQAModel = .mlxQwen35_08B
            downloadAndLoadVLM(.mlxQwen35_08B)
        } else if case .cachedOnDisk = vlmState(for: .mlxLFM3VL2B) {
            selectedQAModel = .mlxLFM3VL2B
            downloadAndLoadVLM(.mlxLFM3VL2B)
        } else if case .cachedOnDisk = vlmState(for: .mlxQwen3VL2B) {
            selectedQAModel = .mlxQwen3VL2B
            downloadAndLoadVLM(.mlxQwen3VL2B)
        } else if let cached = SceneQAModelKind.allCases.first(where: {
            if case .cachedOnDisk = vlmState(for: $0) { return true }
            return false
        }) {
            selectedQAModel = cached
            downloadAndLoadVLM(cached)
        }

        voiceEngine.requestAuthorization { [weak self] granted in
            guard let self = self else { return }
            if !granted {
                self.assistantMessage = "请在系统设置中允许麦克风和语音识别权限"
            }
        }
        consumePendingSystemIntent()
    }

    /// Phase 2: 蓝牙/AirPods 耳机播放暂停键免看屏盲操（单击开关语音聆听或停止当前寻物）
    private func setupHeadphoneRemoteCommands() {
        let center = MPRemoteCommandCenter.shared()
        center.togglePlayPauseCommand.isEnabled = true
        center.togglePlayPauseCommand.addTarget { [weak self] _ in
            Task { @MainActor in
                self?.handleMagicTap()
            }
            return .success
        }
    }

    /// Phase 2: VoiceOver 原生双指双击魔术手势（Magic Tap）与耳机按键统一入口
    func handleMagicTap() {
        if isListening {
            voiceEngine.stopListening()
        } else if activeSearchTarget != nil || isSceneChangeNarrationEnabled || isSceneMappingEnabled {
            stopAll()
        } else {
            toggleVoiceListening()
        }
    }

    /// 消费来自 iPhone 侧边操作按钮（Action Button）或 Siri 快捷指令的免看屏动作
    private func consumePendingSystemIntent() {
        guard let action = BlindRadarIntentBus.shared.consumePendingAction() else { return }
        switch action {
        case .startVoiceListening:
            toggleVoiceListening()
        case .findObject(let target):
            startSearch(targetChinese: target)
        case .readText:
            readVisibleText()
        case .lookAhead:
            describeCurrentScene()
        case .stopAll:
            stopAll()
        }
    }

    func stop() {
        UIApplication.shared.isIdleTimerDisabled = false
        if isRecordingDataset {
            _ = datasetRecorder.stopSession()
            isRecordingDataset = false
        }
        stopLiveLoop()
        volumeController.stop()
        voiceEngine.stopListening()
        radarEngine.stop()
        cameraEngine.stop()
        speechEngine.stop()
    }

    /// Phase 0 (P0.8): 切换原始无标注居家数据集采集（2FPS 1280px JPEG + 6DoF 位姿/内参/floorY JSON + 深度）
    func toggleDatasetRecording() {
        if isRecordingDataset {
            let res = datasetRecorder.stopSession()
            isRecordingDataset = false
            recordedDatasetFrames = res.frameCount
            radarEngine.playSwitchCue()
            let folder = res.folderName ?? "Dataset"
            assistantMessage = "📦 采集已停止：共保存 \(res.frameCount) 帧到 文件/盲人雷达/Dataset/\(folder)"
            speechEngine.speak("采集结束，已保存\(res.frameCount)帧原始数据。", interrupt: true)
        } else {
            guard let sid = datasetRecorder.startSession() else {
                assistantMessage = "⚠️ 手机剩余存储不足（需 >= 800MB），无法开始数据集采集"
                return
            }
            isRecordingDataset = true
            recordedDatasetFrames = 0
            radarEngine.playLockChime()
            assistantMessage = "📸 原始数据集采集中（2FPS · 1280px+深度+位姿）：\(sid)"
            speechEngine.speak("开始采集原始画面，请缓慢走遍房间各个角落。", interrupt: true)
        }
    }

    // MARK: - 模型管理

    func vlmState(for kind: SceneQAModelKind) -> VLMDownloadState {
        vlmStates[kind] ?? mlxQA.state(for: kind)
    }

    func cycleSearchResPreset() {
        let all = SearchResolutionPreset.allCases
        guard let idx = all.firstIndex(of: searchResPreset) else { return }
        searchResPreset = all[(idx + 1) % all.count]
        radarEngine.playSwitchCue()
        assistantMessage = "📐 已切寻物分辨率：\(searchResPreset.detailDescription)"
    }

    func toggleOWLv2FastDetector() {
        guard isOWLv2Ready else {
            owlv2Detector.loadIfAvailableAsync()
            assistantMessage = "⚠️ OWL-v2 模型尚未就绪（\(owlv2StatusText)），继续使用 \(selectedQAModel.shortTitle)"
            return
        }
        useOWLv2FastDetector.toggle()
        rollingFPS = 0
        lastInferenceMs = 0
        radarEngine.playSwitchCue()
        assistantMessage = useOWLv2FastDetector
            ? "🦉 已开启 OWL-v2 纯视觉 Transformer 寻物（CoreML ANE 零自回归，Qwen 专职全景导览与精细识物）"
            : "🧠 已切回 \(selectedQAModel.shortTitle) 全图寻物（方便同机对比 FPS 与准度）"
    }

    func cycleSceneEnvironmentMode() {
        let all = SceneEnvironmentMode.allCases
        guard let idx = all.firstIndex(of: preferredSceneEnvironment) else { return }
        preferredSceneEnvironment = all[(idx + 1) % all.count]
        detectedEnvironmentBadge = (preferredSceneEnvironment == .auto) ? nil : preferredSceneEnvironment.shortTitle
        radarEngine.playSwitchCue()
        assistantMessage = "🧭 全景导览场景已切为：\(preferredSceneEnvironment.voiceTitle)"
        speechEngine.speak(preferredSceneEnvironment.voiceTitle, interrupt: true)
    }

    func toggleStrong2BForInspection() {
        useStrong2BForInspection.toggle()
        radarEngine.playSwitchCue()
        if useStrong2BForInspection {
            assistantMessage = "💎 已开启 2B 强模型精判（仅点击全景导览 / 精细识物时启用，不影响高速寻物）"
            speechEngine.speak("强模型精判已开。", interrupt: true)
        } else {
            assistantMessage = "⚡ 已关闭强模型精判，全景导览与精细识物跟随当前模型（\(selectedQAModel.shortTitle)）"
            speechEngine.speak("已关闭强模型自动精判。", interrupt: true)
        }
    }

    func selectOrLoadVLM(_ kind: SceneQAModelKind) {
        selectedQAModel = kind
        mlxQA.selectedModel = kind
        if kind.isStrong2BOrLarger {
            UserDefaults.standard.set(kind.rawValue, forKey: "BlindRadar.preferredStrongModel")
        }
        let st = vlmState(for: kind)
        switch st {
        case .ready:
            radarEngine.playSwitchCue()
            assistantMessage = "已切到 \(kind.shortTitle)（安静待命中）"
        case .cachedOnDisk:
            downloadAndLoadVLM(kind)
        case .notDownloaded, .failed:
            isShowingModelManager = true
        default:
            break
        }
    }

    func downloadAndLoadVLM(_ kind: SceneQAModelKind, keepPeer: Bool = false, makePrimary: Bool = true) {
        if makePrimary {
            selectedQAModel = kind
            if kind.isStrong2BOrLarger {
                UserDefaults.standard.set(kind.rawValue, forKey: "BlindRadar.preferredStrongModel")
            }
        }
        mlxQA.useChinaMirror = useChinaMirror
        mlxQA.downloadAndLoad(kind, keepPeerForCascade: keepPeer, makePrimary: makePrimary)
    }

    func cancelVLMDownload() {
        mlxQA.cancelCurrentDownload()
        activeDownloadingVLM = nil
    }

    func clearVLMCache(_ kind: SceneQAModelKind) {
        mlxQA.clearCache(for: kind)
        isDualCascadeActive = mlxQA.isDualCascadeActive
    }

    func refreshVLMCacheStatus() {
        mlxQA.refreshDiskCacheStates()
        isDualCascadeActive = mlxQA.isDualCascadeActive
    }

    // MARK: - 空间扫描建图（批量绑定所有物品 3D 锚点 + 持久化复用 + 物品变动重扫）

    func toggleSceneMapping() {
        if isSceneMappingEnabled {
            isSceneMappingEnabled = false
            stopLiveLoop()
            saveSpatialRoomMap(announce: false)
            let views = spatialMemory.captionCardCount
            assistantMessage = "🗺️ 空间文字建图已结束，共记住 \(views) 个视角详细描述。现在可直接说“找大桶水/找抽纸/找垃圾桶”文字秒搜指路！"
            speechEngine.speak("扫描结束，已记住\(views)个视角的空间文字解说，现在可以直接找东西了。", interrupt: true)
            return
        }

        guard ensureAnyVLMReadyOrPrompt() else { return }

        stopLiveLoop()
        // 3D 网格线框仅用于调试透视，开始高清建图前自动关闭释放 Metal 显存，彻底杜绝双占内存被 Jetsam 强杀！
        if show3DMesh {
            show3DMesh = false
            cameraEngine.setMeshReconstruction(enabled: false)
        }
        isSceneMappingEnabled = true
        showARAnchors = true
        suggestRescanBanner = false
        lastMapScanForward = nil
        lastMapScanPosition = nil
        lastMapVoiceSummaryTime = .distantPast
        radarEngine.playSwitchCue()
        syncMemoryHUD()
        assistantMessage = "🗺️ 高清精细 3D 建图已开：请缓慢环视，每转一点听到提示后停稳 3 秒，我会自动做等效 1536px 精细物品定位..."
        speechEngine.speak("开始高清精细三维建图，请慢慢转动，听到提示时拿稳停一下，我会把远处鞋子等小物品都精确定位入库。", interrupt: true)
        startLiveLoop()
    }

    func rescanSceneFromScratch() {
        guard ensureAnyVLMReadyOrPrompt() else { return }

        stopLiveLoop()
        let oldIDs = spatialMemory.clearAllObjects(deletePersisted: true)
        cameraEngine.removeWorldAnchors(ids: oldIDs)
        cameraEngine.restartFreshSession()
        staleAnchorsDetectedCount = 0
        suggestRescanBanner = false
        hasAnnouncedRelocalizedMap = false
        roomMapStatusBadge = "🔄 已清空旧空间，正在重新建图..."
        syncMemoryHUD()

        isSceneMappingEnabled = true
        showARAnchors = true
        lastMapScanForward = nil
        lastMapScanPosition = nil
        lastMapVoiceSummaryTime = .distantPast
        radarEngine.playSwitchCue()
        assistantMessage = "🔄 已清空旧空间锚点！请缓慢环视房间重新扫描绑定所有物品..."
        speechEngine.speak("已清空旧锚点，开始重新扫描整个空间，请缓慢转动镜头。", interrupt: true)
        startLiveLoop()
    }

    func saveSpatialRoomMap(announce: Bool = true) {
        spatialMemory.savePersistedObjects()
        cameraEngine.saveCurrentWorldMap { [weak self] ok, detail in
            guard let self = self else { return }
            self.lastAutoSaveMapTime = Date()
            if ok {
                self.roomMapStatusBadge = "💾 空间已持久化（\(self.spatialMemory.objectCount)锚）"
                if announce {
                    self.radarEngine.playLockChime()
                    self.assistantMessage = "💾 \(detail)"
                    self.speechEngine.speak("空间锚点已保存，下次进入这个房间可直接复用。", interrupt: true)
                }
            } else if announce {
                self.assistantMessage = "⚠️ \(detail)"
                self.speechEngine.speak(detail, interrupt: true)
            }
        }
    }

    func announceSpatialCatalog() {
        syncMemoryHUD()
        let summary = spatialMemory.catalogSummaryText()
        assistantMessage = "📋 \(summary)"
        speechEngine.speak(summary, interrupt: true)
    }

    /// 调试模式点击某个 ARKit 空间大锚点（或在区域条点击）→ 弹出该大区域的完整中文文字解说卡！
    func inspectZoneCard(byID id: UUID) {
        if let card = spatialMemory.allCaptionCardsSnapshot().first(where: { $0.id == id }) {
            inspectedZoneCard = card
            radarEngine.playSwitchCue()
        }
    }

    func deleteZoneCard(_ card: SpatialMemoryBuffer.SpatialCaptionCard) {
        spatialMemory.removeCaptionCard(id: card.id)
        if let arID = spatialMemory.removeObject(id: card.id) {
            cameraEngine.removeWorldAnchors(ids: [arID])
        }
        if inspectedZoneCard?.id == card.id {
            inspectedZoneCard = nil
        }
        syncMemoryHUD()
    }

    func deleteVoxelNode(_ node: SpatialMemoryBuffer.SpatialVoxelNode) {
        spatialMemory.removeVoxelNode(id: node.id)
        if inspectedVoxelNode?.id == node.id {
            inspectedVoxelNode = nil
        }
        syncMemoryHUD()
    }

    private func runSceneMappingStep(packet: CameraFramePacket) async {
        // 镜头转动太快时跳过，避免拖影误标
        guard currentAngularSpeedDegPerSec <= 14.0 else {
            lastDynamicResTag = "建图等待稳镜"
            return
        }

        let fwd = Self.forwardVector(from: packet.cameraTransform)
        let pos = SIMD3<Float>(packet.cameraTransform.columns.3.x, packet.cameraTransform.columns.3.y, packet.cameraTransform.columns.3.z)

        if let prevFwd = lastMapScanForward, let prevPos = lastMapScanPosition {
            let turnedDeg = Self.angleDegrees(between: prevFwd, and: fwd)
            let movedM = simd_distance(prevPos, pos)
            // 高清多切片精细建图：每转 22° 或移动 0.55m 停稳拍一张完整高清大图做精细定位！
            guard turnedDeg >= 22.0 || movedM >= 0.55 else { return }
        }

        // 同步瞬间冻结【1080×1920 完整高清竖屏原图 + 240KB 深度快照】，立即归还 ARFrame，彻底零位姿错帧、零缓冲池卡死！
        guard let frozenCG = mlxQA.detachFullPortraitCGImage(from: packet.pixelBuffer) else { return }
        let frozenDepth = ARCameraEngine.FrozenDepthSnapshot(packet: packet)

        lastMapScanForward = fwd
        lastMapScanPosition = pos
        let availMB = mlxQA.availableMemoryMB
        let thermalHot = isThermalPowerSaverActive
        let lowMem = availMB < 460
        let captionSide: CGFloat = (lowMem || thermalHot) ? 384 : 512
        let tileSide: CGFloat = (lowMem || thermalHot) ? 480 : 608
        mlxQA.releaseMemoryCache()

        // 语音沉稳提示用户停稳 2~3 秒（不催促，给精细高清切片充足扫描时间！）
        radarEngine.playSwitchCue()
        assistantMessage = "📸 已锁定高清原图，正在等效 1536px 精细定位中景与远处地面物品，请稍停..."
        if !speechEngine.isSpeaking {
            speechEngine.speak("请拿稳停一下，正在高清扫描这片区域。", interrupt: false)
        }

        // 采样五路高度层深度（左/中/右 + 高处/地面）并【在 await 之前同步冻结五路 3D 射线坐标！】
        // 彻底修复致命 Bug：此前把 raycastSurfaceWorldPosition 写在 await 之后，一旦用户在扫描那 2 秒内转身，
        // 射线就会打在转身后的新方向墙面上，把 A 方向的物品全钉飘到 B 方向！
        let surfaceZones = ARCameraEngine.sampleTightZoneDepths(
            in: packet.depthMap,
            confidenceMap: packet.confidenceMap
        )
        let heightLayers = ARCameraEngine.sampleHeightLayerDepths(
            in: packet.depthMap,
            confidenceMap: packet.confidenceMap
        )

        let fallbackSurface = surfaceZones.centerMeters ?? surfaceZones.leftMeters ?? surfaceZones.rightMeters ?? 2.2
        let centerAnchorPos = cameraEngine.raycastSurfaceWorldPosition(
            portraitNormX: 0.50,
            portraitNormY: 0.50,
            packet: packet,
            fallbackSurfaceDepth: surfaceZones.centerMeters ?? fallbackSurface
        ) ?? (pos + fwd * (surfaceZones.centerMeters ?? fallbackSurface))

        let leftAnchorPos = cameraEngine.raycastSurfaceWorldPosition(
            portraitNormX: 0.26,
            portraitNormY: 0.50,
            packet: packet,
            fallbackSurfaceDepth: surfaceZones.leftMeters ?? fallbackSurface
        ) ?? centerAnchorPos

        let rightAnchorPos = cameraEngine.raycastSurfaceWorldPosition(
            portraitNormX: 0.74,
            portraitNormY: 0.50,
            packet: packet,
            fallbackSurfaceDepth: surfaceZones.rightMeters ?? fallbackSurface
        ) ?? centerAnchorPos

        let highAnchorPos = cameraEngine.raycastSurfaceWorldPosition(
            portraitNormX: 0.50,
            portraitNormY: 0.24,
            packet: packet,
            fallbackSurfaceDepth: heightLayers.highMeters ?? fallbackSurface
        ) ?? (centerAnchorPos + SIMD3<Float>(0, 0.55, 0))

        let floorAnchorPos = cameraEngine.raycastSurfaceWorldPosition(
            portraitNormX: 0.50,
            portraitNormY: 0.78,
            packet: packet,
            fallbackSurfaceDepth: heightLayers.floorMeters ?? fallbackSurface
        ) ?? (centerAnchorPos + SIMD3<Float>(0, -0.65, 0))

        // 第一步：宏观 5 层空间描述（左/中/右/高处/地面），建立整体大件骨架与空间文字记忆
        lastDynamicResTag = "📝 1/4 宏观5层(\(Int(captionSide))px)"
        isAnsweringScene = true
        let captionRes = await mlxQA.describeSpatialZoneCaption(
            frozenPortraitCG: frozenCG,
            imageLongSide: captionSide
        )
        isAnsweringScene = false

        guard isSceneMappingEnabled, !isListening else { return }

        if let res = captionRes {
            let voxelInputs: [(pos: SIMD3<Float>, text: String, hint: String?)] = [
                (leftAnchorPos, res.leftText, nil),
                (centerAnchorPos, res.centerText, nil),
                (rightAnchorPos, res.rightText, nil),
                (highAnchorPos, res.highText, "高处"),
                (floorAnchorPos, res.floorText, "地面")
            ]
            for item in voxelInputs where !item.text.isEmpty {
                spatialMemory.upsertVoxelObservation(
                    worldPos: item.pos,
                    text: item.text,
                    heightHint: item.hint,
                    isVerified: false
                )
            }

            let shortHint: String = {
                let firstZone = [res.centerText, res.leftText, res.rightText, res.floorText, res.highText].first(where: { !$0.isEmpty }) ?? "空间"
                let firstClause = firstZone.components(separatedBy: CharacterSet(charactersIn: "，,、；;。")).first ?? firstZone
                return String(firstClause.prefix(5))
            }()

            let candidateID = UUID()
            let rawARID = cameraEngine.addWorldAnchor(at: centerAnchorPos, objectID: candidateID, name: shortHint)
            let saved = spatialMemory.recordCaptionCard(
                cameraTransform: packet.cameraTransform,
                pitchDegrees: packet.pitchDegrees,
                surfaceAnchorPos: centerAnchorPos,
                leftAnchorPos: leftAnchorPos,
                rightAnchorPos: rightAnchorPos,
                arAnchorID: rawARID,
                leftText: res.leftText,
                centerText: res.centerText,
                rightText: res.rightText,
                fullText: res.fullText,
                zoneDepth: surfaceZones
            )
            if let obsoleteAR = saved.obsoleteARAnchorID {
                cameraEngine.removeWorldAnchors(ids: [obsoleteAR])
            }
            let zoneLabel = "区域\(saved.card.zoneIndex)·\(shortHint)"
            let rec = spatialMemory.recordObject(
                name: saved.card.zoneTitle,
                detailLabel: zoneLabel,
                worldPosition: saved.card.anchorPosition,
                arAnchorID: saved.card.arAnchorID,
                preferredID: saved.card.id
            )
            if let obsoleteObjAR = rec.obsoleteARAnchorID, obsoleteObjAR != saved.card.arAnchorID {
                cameraEngine.removeWorldAnchors(ids: [obsoleteObjAR])
            }
        }

        // 第二步：从同一张冻结 1080×1920 高清原图切出【等效 1536px 精细瓦片】，逐个定位细小/远景物品（如远处鞋子、开关、水杯）并精确钉入 3D 坐标！
        let fineTiles: [(tag: String, rect: CGRect, isFloor: Bool)] = (thermalHot || lowMem)
            ? [
                ("中景高清", CGRect(x: 0.08, y: 0.16, width: 0.84, height: 0.48), false),
                ("地面远景", CGRect(x: 0.08, y: 0.48, width: 0.84, height: 0.48), true)
            ]
            : [
                ("2/4 中景高清", CGRect(x: 0.08, y: 0.15, width: 0.84, height: 0.48), false),
                ("3/4 地面左1536", CGRect(x: 0.04, y: 0.48, width: 0.50, height: 0.48), true),
                ("4/4 地面右1536", CGRect(x: 0.46, y: 0.48, width: 0.50, height: 0.48), true)
            ]

        var allFineBoxes: [MLXFastVLMProvider.ScannedObjectBox] = []
        for tile in fineTiles {
            guard isSceneMappingEnabled, !isListening else { return }
            if mlxQA.availableMemoryMB < 300 {
                mlxQA.releaseMemoryCache()
                break
            }
            lastDynamicResTag = "🔬 \(tile.tag)"
            isAnsweringScene = true
            let tileRes = await mlxQA.scanObjectsInFrozenRegion(
                frozenPortraitCG: frozenCG,
                regionRect: tile.rect,
                imageLongSide: tileSide,
                isFloorBand: tile.isFloor
            )
            isAnsweringScene = false
            mlxQA.releaseMemoryCache()
            guard isSceneMappingEnabled, !isListening else { return }

            if let objs = tileRes?.objects {
                for box in objs {
                    let isDup = allFineBoxes.contains { prev in
                        prev.label == box.label
                            && abs(prev.normalizedRect.midX - box.normalizedRect.midX) < 0.09
                            && abs(prev.normalizedRect.midY - box.normalizedRect.midY) < 0.09
                    }
                    if !isDup { allFineBoxes.append(box) }
                }
            }
        }

        // 将所有精细识别到的物品，严格用冻结深度快照（+ 远景地面求交兜底）精确反投影到真 3D 坐标与原生 ARAnchor！
        var pinnedNames: [String] = []
        var debugAnns: [ScanDebugLogger.BoxAnnotation] = []
        for box in allFineBoxes {
            let vBox = CGRect(
                x: box.normalizedRect.minX,
                y: 1.0 - box.normalizedRect.maxY,
                width: box.normalizedRect.width,
                height: box.normalizedRect.height
            )
            let isLikelyFloor = box.normalizedRect.midY >= 0.50
            if let hit = frozenDepth.exactWorldPosition(for: vBox, allowFloorRayFallback: isLikelyFloor) {
                let objID = UUID()
                let arID = cameraEngine.addWorldAnchor(at: hit.worldPos, objectID: objID, name: box.label)
                let vox = spatialMemory.upsertVoxelObservation(
                    worldPos: hit.worldPos,
                    text: box.label,
                    heightHint: isLikelyFloor ? "地面" : nil,
                    isVerified: !hit.isEstimatedFar,
                    arAnchorID: arID
                )
                let rec = spatialMemory.recordObject(
                    name: box.label,
                    detailLabel: box.label,
                    worldPosition: vox?.worldPosition ?? hit.worldPos,
                    arAnchorID: arID,
                    preferredID: objID
                )
                if let obsolete = rec.obsoleteARAnchorID {
                    cameraEngine.removeWorldAnchors(ids: [obsolete])
                }
                if !pinnedNames.contains(box.label) {
                    pinnedNames.append(box.label)
                }
                debugAnns.append(.init(
                    normalizedRect: box.normalizedRect,
                    label: String(format: "%@ %.1fm%@", box.label, hit.depth, hit.isEstimatedFar ? "远" : ""),
                    accepted: true
                ))
            } else {
                debugAnns.append(.init(normalizedRect: box.normalizedRect, label: "\(box.label)(无深度)", accepted: false))
            }
        }

        let imgFile = ScanDebugLogger.shared.saveAnnotatedSnapshot(
            pixelBuffer: packet.pixelBuffer,
            boxes: debugAnns,
            tag: "fine3d"
        )
        ScanDebugLogger.shared.logEvent(type: "scene_fine_3d_map", details: [
            "pinnedObjects": pinnedNames,
            "pinnedCount": pinnedNames.count,
            "totalVoxels": spatialMemory.voxelCount,
            "captionLeft": captionRes?.leftText ?? "",
            "captionCenter": captionRes?.centerText ?? "",
            "captionRight": captionRes?.rightText ?? "",
            "captionFloor": captionRes?.floorText ?? "",
            "imageFile": imgFile
        ])

        syncMemoryHUD()
        radarEngine.playLockChime()
        let itemSummary = pinnedNames.isEmpty
            ? "已完成当前视角空间记录"
            : "已精细定位：\(pinnedNames.prefix(5).joined(separator: "、"))"
        assistantMessage = "✅ \(itemSummary)（共 \(spatialMemory.voxelCount) 个3D体素格）· 请慢慢转到下一个方向"
        lastMapVoiceSummaryTime = Date()
        speechEngine.speak("\(itemSummary)。请慢慢转到下一个方向。", interrupt: true)

        let now = Date()
        if now.timeIntervalSince(lastAutoSaveMapTime) >= 8.0,
           (cameraEngine.lastWorldMappingStatus == .mapped || cameraEngine.lastWorldMappingStatus == .extending) {
            saveSpatialRoomMap(announce: false)
        }
    }

    // MARK: - 换视角播报 & 精准视觉锁框寻物循环

    /// 独立入口【实时安全巡航】：与“单次看前方(全景导览)”彻底物理分离！
    /// 1.8 秒自动事件驱动巡检（酒店门牌/大堂电梯指引牌/障碍/路口 + 迎面来车 TTC + 坑沟下台阶 + 悬空撞头），有新事件才简短播报，通道畅通保持静音！
    func toggleOutdoorCruise() {
        if isOutdoorCruiseEnabled {
            stopLiveLoop()
            speechEngine.stop()
            assistantMessage = "⏹ 实时巡航已停，切回安静待命。"
            speechEngine.speak("实时巡航已关闭。", interrupt: true)
            return
        }

        stopLiveLoop()
        clearVisualLock()
        activeSearchTarget = nil
        isSceneChangeNarrationEnabled = false
        isSceneMappingEnabled = false
        cruiseRecentPhrases.removeAll()
        prevThreatWidthByLabel.removeAll()
        lastCruiseVLMForward = nil
        lastCruiseVLMPosition = nil
        lastCruiseVLMTime = .distantPast
        isOutdoorCruiseEnabled = true
        radarEngine.playSwitchCue()
        assistantMessage = "🚶 实时安全巡航已开（1.8秒静默扫描：有障碍/来车/坑沟/门牌电梯才播报，无事保持静音）"
        speechEngine.speak("实时巡航已开启，有危险或关键牌子会提醒你，平时保持静音。", interrupt: true)
        startLiveLoop()
    }

    /// 室外/酒店楼道测试专用：语音记录意见或报错（自动保存转写 + 当下高清图 + 深度 + 最近一次播报，绝不被自动清理！）
    func recordFieldFeedbackNote(_ transcript: String) {
        let pkt = latestPacket
        let envTag = detectedEnvironmentBadge ?? preferredSceneEnvironment.shortTitle
        let lastSpoken = lastSpokenAnnouncementForFeedback.isEmpty ? assistantMessage : lastSpokenAnnouncementForFeedback
        let imgName = ScanDebugLogger.shared.logFieldFeedback(
            transcript: transcript,
            lastAnnouncement: lastSpoken,
            ocrLines: lastCruiseOCRStrings,
            envBadge: envTag,
            zoneDepth: zoneDepth,
            pitchDeg: cameraPitchDeg,
            pixelBuffer: pkt?.pixelBuffer
        )
        fieldFeedbackCount += 1
        radarEngine.playLockChime()
        assistantMessage = "📝 已永久记录第 \(fieldFeedbackCount) 条实测反馈（\(imgName)）：\(transcript)"
        speechEngine.speak("已记录。", interrupt: true)
    }

    /// 语音说“不是这个 / 认错了 / 换一个”：秒排当前错框坐标 + 后台 2B 核对真身并静默上传 512 维向量至 Cloudflare！
    func rejectCurrentLockedTarget() {
        guard let target = activeSearchTarget else {
            speechEngine.speak("当前没有正在锁定的目标。", interrupt: true)
            return
        }
        if let pos = lastTargetWorldPos {
            rejectedWorldPositionsForCurrentSearch.append(pos)
        }
        let savedRect = lockedVisualTarget?.normalizedRect
        let savedEmbed = lastOwlEmbedding
        let savedScore = lastOwlScore
        let savedNeg = lastOwlNegScore
        let savedDist = lockedVisualTarget?.distanceMeters
        let savedPacket = latestPacket
        clearVisualLock()
        lastTargetWorldPos = nil
        radarEngine.playSwitchCue()
        assistantMessage = "⏭️ 已排除当前误报，继续寻找真正的「\(target)」..."
        isSpeakingNonLockStatus = true
        speechEngine.speak("已排除，继续找\(target)。", interrupt: true)

        // 后台异步让 2B 验出真身并把 512 维特征送往 Cloudflare 多端聚合库
        if let rect = savedRect, let pb = savedPacket?.pixelBuffer, savedEmbed.count == 512 {
            let envTag = detectedEnvironmentBadge ?? preferredSceneEnvironment.shortTitle
            Task {
                if let verify = await self.mlxQA.verifyCroppedCandidate(target: target, normalizedRect: rect, pixelBuffer: pb) {
                    let trueLabel = ChineseObjectMap.extractBestHouseholdLabel(fromDescription: verify.unbiasedDescription)
                        ?? verify.unbiasedDescription
                    CloudVectorSyncClient.shared.enqueueCorrection(
                        wrongTarget: target,
                        trueLabel: trueLabel,
                        sceneEnv: envTag,
                        owlScore: savedScore,
                        negScore: savedNeg,
                        distM: savedDist,
                        embedding512: savedEmbed
                    )
                    self.cloudQueuedVectors = CloudVectorSyncClient.shared.pendingCount
                }
            }
        }
    }

    func toggleSceneChangeNarration() {
        if isSceneChangeNarrationEnabled {
            stopLiveLoop()
            speechEngine.stop()
            assistantMessage = "已切回安静待命模式。"
            speechEngine.speak("已静音待命。", interrupt: true)
            return
        }

        guard ensureAnyVLMReadyOrPrompt() else { return }

        clearVisualLock()
        activeSearchTarget = nil
        lastSceneAnnouncedForward = nil
        isSceneChangeNarrationEnabled = true
        radarEngine.playSwitchCue()
        assistantMessage = "👁 换视角播报已开（静止时保持安静，转身才播报一次）"
        speechEngine.speak("换视角播报已开。", interrupt: true)
        startLiveLoop()
    }

    private func startLiveLoop() {
        liveLoopTask?.cancel()
        liveLoopTask = Task { [weak self] in
            while let self = self, (self.isOutdoorCruiseEnabled || self.isSceneChangeNarrationEnabled || self.activeSearchTarget != nil || self.isSceneMappingEnabled), !Task.isCancelled {
                if !self.hasAnyModelReady && !(self.useOWLv2FastDetector && self.isOWLv2Ready && (self.activeSearchTarget != nil || self.isOutdoorCruiseEnabled)) {
                    try? await Task.sleep(nanoseconds: 350_000_000)
                    continue
                }
                if self.isListening || self.isAnsweringScene {
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    continue
                }
                guard let packet = self.latestPacket else {
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    continue
                }

                if self.isSceneMappingEnabled {
                    await self.runSceneMappingStep(packet: packet)
                    let mapSleep: UInt64 = self.isThermalPowerSaverActive ? 1_200_000_000 : 650_000_000
                    try? await Task.sleep(nanoseconds: mapSleep)
                } else if self.isOutdoorCruiseEnabled {
                    await self.runOutdoorCruiseStep(packet: packet)
                    let cruiseSleep: UInt64 = self.isThermalPowerSaverActive ? 2_200_000_000 : 1_550_000_000
                    try? await Task.sleep(nanoseconds: cruiseSleep)
                } else if let target = self.activeSearchTarget {
                    await self.runGroundingAndVerifyStep(target: target, packet: packet)
                    // 0.8B / OWL-v2 极速满帧直驱：砍掉此前 600ms 人为休眠，让 GPU/ANE 背靠背满速冲击高 FPS！
                    let isTurbo08 = (self.selectedQAModel == .mlxQwen35_08B) || (self.useOWLv2FastDetector && self.isOWLv2Ready)
                    let sleepNs: UInt64
                    if self.lockedVisualTarget != nil {
                        sleepNs = isTurbo08
                            ? (self.isThermalPowerSaverActive ? 600_000_000 : 250_000_000)
                            : (self.isThermalPowerSaverActive ? 2_000_000_000 : 1_150_000_000)
                    } else if isTurbo08 {
                        sleepNs = self.isThermalPowerSaverActive ? 180_000_000 : 25_000_000
                    } else if self.guidedAnchorObject != nil {
                        sleepNs = self.isThermalPowerSaverActive ? 800_000_000 : 350_000_000
                    } else {
                        sleepNs = self.isThermalPowerSaverActive ? 1_150_000_000 : 600_000_000
                    }
                    try? await Task.sleep(nanoseconds: sleepNs)
                } else if self.isSceneChangeNarrationEnabled {
                    await self.runSceneChangeStep(packet: packet)
                    try? await Task.sleep(nanoseconds: 850_000_000)
                }
            }
        }
    }

    /// Qwen3-VL-2B 原生 bbox_2d 精准锁框步骤：
    /// - 锁定成功：立刻在屏幕上画出绿框 + 初始化 60FPS Vision 追踪 + 框内 LiDAR 精准测距 + 锚定 3D 世界坐标
    /// - 锁定后：由触觉震动实时微调引导，语音保持沉稳克制（绝不向左向右乱跳！）
    private func runGroundingAndVerifyStep(target: String, packet: CameraFramePacket) async {
        // 【静止零推理省电休眠门控（降耗电降发热 70%+！）】：
        // 如果当前未锁定目标，且刚刚扫过这个几乎一模一样的静止画面并确认没找到（转角 < 8° 且位移 < 0.14m），
        // 彻底跳过 GPU 推理，静默待机等你真正转动镜头再瞬时唤醒！
        let fwdNow = Self.forwardVector(from: packet.cameraTransform)
        let posNow = SIMD3<Float>(packet.cameraTransform.columns.3.x, packet.cameraTransform.columns.3.y, packet.cameraTransform.columns.3.z)
        let isUsingOWLv2 = useOWLv2FastDetector && isOWLv2Ready && owlv2Detector.supports(target: target)
        let isTurbo08 = (selectedQAModel == .mlxQwen35_08B) || isUsingOWLv2
        if !isTurbo08,
           lockedVisualTarget == nil,
           guidedAnchorObject == nil,
           let prevMissFwd = lastMissScanForward,
           let prevMissPos = lastMissScanPosition {
            let movedDeg = Self.angleDegrees(between: prevMissFwd, and: fwdNow)
            let movedDist = simd_distance(prevMissPos, posNow)
            if movedDeg < 8.0 && movedDist < 0.14 {
                lastDynamicResTag = "💤 静止省电休眠"
                return
            }
        }

        // 实时视觉优先铁律（4+ FPS OWL-v2 时代）：
        // 绝不用历史 ARKit 锚点拦截当前镜头视觉检测！只要当前镜头看到真实目标，立刻锁定并覆盖一切旧坐标。
        let fwd = fwdNow
        let angleSinceLastHD: Float
        if let prevHD = lastHDScanForward {
            angleSinceLastHD = Self.angleDegrees(between: prevHD, and: fwd)
        } else {
            angleSinceLastHD = 999
        }

        let isNavDriftCorrectionMode = (lockedVisualTarget != nil) || (guidedAnchorObject != nil)
        let availMB = mlxQA.availableMemoryMB
        var projectedROI: CGRect? = nil
        var dynamicSide: CGFloat = 320

        func clampedROI(centerX: CGFloat, centerY: CGFloat, width: CGFloat, height: CGFloat) -> CGRect {
            let w = min(1.0, max(0.24, width))
            let h = min(1.0, max(0.24, height))
            let x = max(0.0, min(1.0 - w, centerX - w * 0.5))
            let y = max(0.0, min(1.0 - h, centerY - h * 0.5))
            return CGRect(x: x, y: y, width: w, height: h)
        }

        if isTurbo08 {
            // 100% 完整全图零裁切 + 本地魔改 mlx-swift-lm 底层 Flash Attention 零掩码 & 末 Token Logits 补丁！
            // 补丁已将 1500全图 峰值内存砍掉 >2.2GB（1.65GB 废掩码→0MB，611MB 废 logits→0.5MB，ViT 逐层释放），
            // 免费 3GB 账号也能直接硬跑 1500全图（仅在极端 <480MB 时保命降档）！
            projectedROI = nil
            liveAvailableMemoryMB = availMB
            let reqSide = searchResPreset.targetLongSide
            if reqSide >= 1400 && availMB < 480 {
                mlxQA.releaseMemoryCache()
                dynamicSide = 960
                lastDynamicResTag = "🛡️极低内存960全图"
            } else if availMB < 340 {
                mlxQA.releaseMemoryCache()
                dynamicSide = 512
                lastDynamicResTag = "🛡️极低内存512全图"
            } else {
                dynamicSide = reqSide
                lastDynamicResTag = searchResPreset.shortTitle
            }
        } else if let locked = lockedVisualTarget {
            let d = locked.distanceMeters ?? 1.2
            if d >= 1.6 {
                // 远距追踪纠偏：围绕当前追踪框裁 44%×46% 局部 ROI，用 384px 极速推理（等效 ~870px 清晰度，绝不丢远处鞋子！）
                let spanW = max(0.38, min(0.62, locked.normalizedRect.width * 2.8))
                let spanH = max(0.40, min(0.62, locked.normalizedRect.height * 2.8))
                projectedROI = clampedROI(centerX: locked.normalizedRect.midX, centerY: locked.normalizedRect.midY, width: spanW, height: spanH)
                dynamicSide = 384
                lastDynamicResTag = "🎯 远距ROI 384px纠偏"
            } else {
                dynamicSide = 320
                lastDynamicResTag = "⚡ 近距320px纠偏"
            }
        } else if let guided = guidedAnchorObject {
            if let proj = ARCameraEngine.projectWorldToPortraitNormalized(worldPos: guided.worldPosition, packet: packet) {
                let d = proj.depthZ
                if d >= 2.2 {
                    // 远处已建图物体（如 2.5~5m 鞋子）：第一次用紧框 34%×36% @ 448px（等效 ~1320px！），若上次偏了一点自动放宽到 54%×54% @ 512px！
                    let widen = (guidedAnchorFacingMissCount >= 1)
                    let roiW: CGFloat = widen ? 0.54 : 0.34
                    let roiH: CGFloat = widen ? 0.54 : 0.36
                    projectedROI = clampedROI(centerX: proj.point.x, centerY: proj.point.y, width: roiW, height: roiH)
                    dynamicSide = (availMB < 380 || isThermalPowerSaverActive) ? 384 : (widen ? 512 : 448)
                    lastDynamicResTag = widen ? "🎯 宽ROI 512px纠偏" : "🎯 3D投影448px(等效1350px)"
                } else if d >= 1.25 {
                    projectedROI = clampedROI(centerX: proj.point.x, centerY: proj.point.y, width: 0.52, height: 0.52)
                    dynamicSide = (availMB < 380 || isThermalPowerSaverActive) ? 320 : 416
                    lastDynamicResTag = "🎯 中距ROI 416px纠偏"
                } else {
                    dynamicSide = 320
                    lastDynamicResTag = "⚡ 近距320px极速纠偏"
                }
            } else {
                dynamicSide = 384
                lastDynamicResTag = "⚡ 寻路384px纠偏"
            }
        } else if availMB < 380 || isThermalPowerSaverActive {
            mlxQA.releaseMemoryCache()
            dynamicSide = 384
            lastDynamicResTag = isThermalPowerSaverActive ? "🌡️温控省电384px" : "保命384px·余\(availMB)M"
        } else if currentAngularSpeedDegPerSec <= 10.0 || angleSinceLastHD >= 22.0 {
            mlxQA.releaseMemoryCache()
            dynamicSide = 576
            lastHDScanForward = fwd
            lastDynamicResTag = angleSinceLastHD >= 22.0 ? "新视角576px高清" : "静止576px高清"
        } else {
            dynamicSide = 320
            lastDynamicResTag = "移动320px快扫"
        }

        isAnsweringScene = true
        var groundRes: MLXFastVLMProvider.GroundedTargetResult?
        var owlDirectHighConf = false
        if isUsingOWLv2 {
            liveAvailableMemoryMB = availMB
            lastDynamicResTag = "🦉OWL-v2·实时全图"
            if let owlHit = await owlv2Detector.detectTarget(target: target, pixelBuffer: packet.pixelBuffer) {
                let isHit = owlHit.score > 0 && owlHit.normalizedRect.width > 0
                owlDirectHighConf = isHit && (owlHit.score >= 0.22)
                if isHit {
                    lastOwlEmbedding = owlHit.embedding
                    lastOwlScore = owlHit.score
                    lastOwlNegScore = owlHit.hardNegScore
                }
                groundRes = MLXFastVLMProvider.GroundedTargetResult(
                    found: isHit,
                    normalizedRect: isHit ? owlHit.normalizedRect : nil,
                    label: owlHit.label,
                    rawOutput: String(format: "owl_score=%.2f neg=%.2f obj=%.2f", owlHit.score, owlHit.hardNegScore, owlHit.objectnessScore),
                    latencyMs: owlHit.latencyMs,
                    modelTag: "🦉OWL-v2",
                    inputSizeDesc: owlHit.inputSizeDesc
                )
            }
        } else if let roi = projectedROI {
            groundRes = await mlxQA.groundTargetInRegion(
                target: target,
                regionRect: roi,
                pixelBuffer: packet.pixelBuffer,
                imageLongSide: dynamicSide,
                turboFastMode: isTurbo08
            )
        } else {
            groundRes = await mlxQA.groundTarget(
                target: target,
                pixelBuffer: packet.pixelBuffer,
                imageLongSide: dynamicSide,
                turboFastMode: isTurbo08
            )
        }
        isAnsweringScene = false

        guard var res = groundRes else { return }
        guard activeSearchTarget == target, !isListening else { return }
        lastQwenVerifyTime = Date()
        lastInferenceMs = res.latencyMs
        lastInputDimsText = res.inputSizeDesc
        let instantFPS = 1000.0 / Double(max(1, res.latencyMs))
        rollingFPS = (rollingFPS <= 0.01) ? instantFPS : (rollingFPS * 0.55 + instantFPS * 0.45)

        // 0.8B 已经是全图高分辨率直扫，不再多跑多余的局部放大二轮推理！
        let alreadyHighResFull = isTurbo08
        let isFarOpenView = (zoneDepth.centerMeters == nil) || (zoneDepth.centerMeters! >= 1.45)
        let shouldEscalateToFarZoom = !alreadyHighResFull
            && !res.found
            && lockedVisualTarget == nil
            && isFarOpenView
            && currentAngularSpeedDegPerSec <= 10.0
            && (!isNavDriftCorrectionMode || guidedAnchorFacingMissCount >= 1)
        if shouldEscalateToFarZoom {
            let isLowFloorTarget = GeometricPriorGate.isFloorCategory(target) || target.contains("插座")
            let yStart: CGFloat = isLowFloorTarget ? 0.46 : 0.22
            let singleTile = CGRect(x: 0.14, y: yStart, width: 0.72, height: 0.44)
            let tileSide: CGFloat = (mlxQA.availableMemoryMB < 400 || isThermalPowerSaverActive) ? 448 : 544
            let freshBuf = (latestPacket ?? packet).pixelBuffer
            lastDynamicResTag = "🔭 远景单区(\(Int(tileSide))px)"
            assistantMessage = "🔭 正在远景单区局部放大寻找「\(target)」..."
            mlxQA.releaseMemoryCache()

            isAnsweringScene = true
            let zoomedRes = await mlxQA.groundTargetInRegion(
                target: target,
                regionRect: singleTile,
                pixelBuffer: freshBuf,
                imageLongSide: tileSide
            )
            isAnsweringScene = false

            guard activeSearchTarget == target, !isListening else { return }
            if let zr = zoomedRes, zr.found, zr.normalizedRect != nil {
                res = zr
            }
        }

        guard res.found, let normRect = res.normalizedRect else {
            suspectCandidateRect = nil
            suspectCandidateStreak = 0
            // 3帧防抖宽限：已确认锁定的目标绝不因单帧抖动/瞬时漏检立刻脱锁重报“已找到”！连续 3 帧都丢了才真正脱锁！
            if lockedVisualTarget != nil {
                lockedConsecutiveMisses += 1
                if lockedConsecutiveMisses < 3 {
                    return
                }
                lockedConsecutiveMisses = 0
                clearVisualLock()
            }

            // 【多区域重叠防误删保护 + 物品移走检测】：
            // 1. 若当前直导的是「空间区域文字卡」(guidedCaptionCardID != nil)，物品可能刚好在画面边缘或被遮挡：
            //    绝不删除大区域文字卡！而是自动标记该区已查，立刻无缝切换到【下一个同样包含该物品的重叠区域】；
            //    若所有重叠区域都查完了，再切回自由左右微扫！
            // 2. 若当前直导的是单品 3D 锚点，连续 2 次正面未见才判定该单品被移走并清理。
            if let guided = guidedAnchorObject, lockedVisualTarget == nil {
                let freshTransform = latestPacket?.cameraTransform ?? packet.cameraTransform
                let (angleDeg, _) = ARCameraEngine.relativeBearingAndDistance(
                    from: freshTransform,
                    to: guided.worldPosition
                )
                if abs(angleDeg) <= 32.0 {
                    guidedAnchorFacingMissCount += 1
                    if guidedAnchorFacingMissCount >= 2 {
                        if let voxID = guidedVoxelNodeID {
                            triedVoxelIDsForCurrentSearch.insert(voxID)
                            guidedAnchorFacingMissCount = 0
                            if let nextVox = spatialMemory.searchVoxels(
                                for: target,
                                currentTransform: freshTransform,
                                excludedIDs: triedVoxelIDsForCurrentSearch
                            ) {
                                guidedVoxelNodeID = nextVox.node.id
                                guidedAnchorObject = SpatialMemoryBuffer.RememberedObject(
                                    id: nextVox.node.id,
                                    arAnchorID: nextVox.node.arAnchorID,
                                    name: target,
                                    detailLabel: target,
                                    worldPosition: nextVox.node.worldPosition,
                                    timestamp: nextVox.node.lastUpdated,
                                    stdDevMeters: nextVox.node.stdDevMeters,
                                    observationCount: nextVox.node.observationCount
                                )
                                lastTargetWorldPos = nextVox.node.worldPosition
                                lastTargetSeenTime = Date()
                                lastAnchorGuideVoiceTime = Date()
                                assistantMessage = "🔄 切到下一个 3D 体素格 \(nextVox.node.compactCoordTag)：\(nextVox.guidance)"
                                speechEngine.speak("当前格没框到，已切到另一个3D坐标，\(nextVox.guidance)。", interrupt: true)
                                return
                            }
                            guidedVoxelNodeID = nil
                            guidedAnchorObject = nil
                            anchorGuidanceBanner = nil
                            assistantMessage = "🔍 3D 坐标格暂未直接框到「\(target)」，请左右微微扫动继续寻找..."
                            speechEngine.speak("该3D坐标暂没框到，请左右微微移动镜头继续找\(target)。", interrupt: true)
                            return
                        }

                        if let zoneID = guidedCaptionCardID {
                            triedCaptionCardIDsForCurrentSearch.insert(zoneID)
                            guidedAnchorFacingMissCount = 0
                            // 自动无缝切到下一个包含同一物品的重叠大区域（绝不删原大区域！）
                            if let nextZone = spatialMemory.searchCaptionCards(
                                for: target,
                                currentTransform: freshTransform,
                                excludedCardIDs: triedCaptionCardIDsForCurrentSearch
                            ) {
                                guidedCaptionCardID = nextZone.card.id
                                guidedCaptionZone = nextZone.matchedZone
                                guidedTargetPitchDegrees = nextZone.card.pitchDegrees
                                guidedAnchorObject = SpatialMemoryBuffer.RememberedObject(
                                    id: nextZone.card.id,
                                    arAnchorID: nextZone.card.arAnchorID,
                                    name: target,
                                    detailLabel: target,
                                    worldPosition: nextZone.worldPos,
                                    timestamp: nextZone.card.timestamp
                                )
                                lastTargetWorldPos = nextZone.worldPos
                                lastTargetSeenTime = Date()
                                lastAnchorGuideVoiceTime = Date()
                                assistantMessage = "🔄 该视角未框到，自动切到另一记录区「\(nextZone.card.zoneTitle)·\(nextZone.matchedZone)」：\(nextZone.guidance)"
                                speechEngine.speak("当前视角没框到，已切到另一个记录区域，\(nextZone.guidance)。", interrupt: true)
                                return
                            }
                            // 如果距离该区域太远（> 3.2m）才提醒向前迈一小步靠近观察（绝不贴到墙上！）
                            let (_, _, _, curDist) = ARCameraEngine.relative3DBearing(from: freshTransform, to: guided.worldPosition)
                            guidedCaptionCardID = nil
                            guidedCaptionZone = "正前"
                            guidedTargetPitchDegrees = nil
                            guidedAnchorObject = nil
                            anchorGuidanceBanner = nil
                            if curDist > 3.2 {
                                assistantMessage = "🔍 离该区域较远（\(String(format: "%.1f", curDist))m），请往前走一小步到约2米处再扫「\(target)」..."
                                speechEngine.speak("离该区域较远，请向前走一小步靠近再扫描\(target)。", interrupt: true)
                            } else if curDist < 0.75 {
                                assistantMessage = "🔍 离该区域太近画面太小，请后退一步再扫「\(target)」..."
                                speechEngine.speak("离该区域太近画面太小，请后退一步再找\(target)。", interrupt: true)
                            } else {
                                assistantMessage = "🔍 区域内暂未框到「\(target)」，已保留空间记录，请左右微微扫动继续寻找..."
                                speechEngine.speak("该区域暂没框到，请左右微微移动镜头继续找\(target)。", interrupt: true)
                            }
                            return
                        }

                        // 【远距小物体防误删保护】：如果离目标还远（> 2.0m），低分没看清绝不能误删之前高清建图钉好的鞋子锚点！
                        // 仅当走到近处（<= 2.0m）且正面连续 3 次没看到，才判定物品真被移走！
                        let (_, distToAnchor) = ARCameraEngine.relativeBearingAndDistance(from: freshTransform, to: guided.worldPosition)
                        if distToAnchor > 2.0 {
                            guidedAnchorFacingMissCount = 1
                            assistantMessage = "🔭 目标「\(target)」在约 \(String(format: "%.1f", distToAnchor))m 远处较小，请往前走近一点自动放大纠偏..."
                            if Date().timeIntervalSince(lastAnchorGuideVoiceTime) >= 4.5 && !speechEngine.isSpeaking {
                                lastAnchorGuideVoiceTime = Date()
                                speechEngine.speak("方向对了，目标较远，请往前走一步再自动锁定。", interrupt: false)
                            }
                            return
                        }
                        if guidedAnchorFacingMissCount < 3 {
                            return
                        }

                        if let arID = spatialMemory.removeObject(id: guided.id) {
                            cameraEngine.removeWorldAnchors(ids: [arID])
                        }
                        guidedAnchorObject = nil
                        anchorGuidanceBanner = nil
                        guidedAnchorFacingMissCount = 0
                        lastTargetWorldPos = nil
                        staleAnchorsDetectedCount += 1
                        syncMemoryHUD()

                        if staleAnchorsDetectedCount >= 2 {
                            suggestRescanBanner = true
                            let warn = "原锚点位置没看到\(target)，且房间内已有多处物品变动，建议说“重新扫描”更新空间图。现在继续帮你寻找。"
                            assistantMessage = "⚠️ \(warn)"
                            speechEngine.speak(warn, interrupt: true)
                        } else {
                            let msg = "原锚点位置没看到\(target)，物品可能已被移走，已清除旧锚点，正在重新寻找。"
                            assistantMessage = "🔄 \(msg)"
                            speechEngine.speak(msg, interrupt: true)
                        }
                        return
                    }
                }
                return
            }

            if let anchor = lastTargetWorldPos, Date().timeIntervalSince(lastTargetSeenTime) <= 18.0 {
                let freshTransform = latestPacket?.cameraTransform ?? packet.cameraTransform
                announceTurnBackIfPassed(target: target, anchor: anchor, currentTransform: freshTransform)
                return
            }

            // 记录未命中的静止姿态 + 写入诊断日志（便于随时查清模型原始输出、分辨率、耗时和剩余内存）
            lastMissScanForward = fwdNow
            lastMissScanPosition = posNow
            ScanDebugLogger.shared.logEvent(type: "search_ground_miss", details: [
                "target": target,
                "rawOutput": res.rawOutput,
                "latencyMs": res.latencyMs,
                "dims": res.inputSizeDesc,
                "model": res.modelTag,
                "availMB": availMB
            ])
            let fpsStr = String(format: "%.2f FPS", rollingFPS)
            assistantMessage = "🔍 [\(res.modelTag)·\(res.inputSizeDesc)·\(res.latencyMs)ms·\(fpsStr)] 暂未找到「\(target)」，请慢转..."
            // 旋转扫描新视角未找到时，每隔 4.5 秒沉稳告知一次“当前画面内未找到”，让盲人放心继续转
            let now = Date()
            if now.timeIntervalSince(lastSearchMissRemindTime) >= 4.5 && !speechEngine.isSpeaking {
                lastSearchMissRemindTime = now
                isSpeakingNonLockStatus = true
                speechEngine.speak("当前画面内未找到。", interrupt: false)
            }
            return
        }

        // Phase 0 (P0.4): 优先用真实底边地面射线（地面物体 > 2.8m 或缺 LiDAR）+ 前景 LiDAR 算出候选 3D 坐标
        let isFloorTarget = GeometricPriorGate.isFloorCategory(target)
        let candVisionBox = CGRect(
            x: normRect.minX,
            y: 1.0 - normRect.maxY,
            width: normRect.width,
            height: normRect.height
        )
        let candExact = cameraEngine.exactObjectWorldPosition(
            for: candVisionBox,
            packet: packet,
            isFloorTarget: isFloorTarget
        )
        let candDist = candExact?.depth ?? fallbackZoneDistance(for: normRect.midX)
        let candWorldPos = candExact?.worldPos ?? candDist.flatMap {
            ARCameraEngine.worldPosition(for: candVisionBox, distance: $0, packet: packet)
        }
        if lockedVisualTarget == nil,
           let cPos = candWorldPos,
           rejectedWorldPositionsForCurrentSearch.contains(where: { simd_distance($0, cPos) < 0.65 }) {
            assistantMessage = "⏭️ 已跳过此前排除的误报位置，请继续慢转寻找「\(target)」..."
            return
        }

        let portraitSize = CGSize(width: packet.imageResolution.height, height: packet.imageResolution.width)

        // Phase 0 (P0.5): 0.01ms 几何先验硬闸门（真实物理宽高 + ARPlaneAnchor floorY 离地高度 + 墙面校验）！
        // 在触发停顿与 VLM 特写验真之前，瞬间拦下“圆桌当鞋子”、“地上鞋盒当灯开关”、“纸箱当水杯”等违背物理常识的误判！
        let nearWall = candWorldPos.flatMap { cameraEngine.isNearVerticalWall($0) }
        let geomVerdict = GeometricPriorGate.evaluate(
            target: target,
            visionBox: candVisionBox,
            depthMeters: candDist,
            worldPos: candWorldPos,
            packet: packet,
            isNearWall: nearWall
        )
        if case .reject(let reason) = geomVerdict {
            if let cPos = candWorldPos {
                rejectedWorldPositionsForCurrentSearch.append(cPos)
            }
            let rejImg = ScanDebugLogger.shared.saveAnnotatedSnapshot(
                pixelBuffer: packet.pixelBuffer,
                boxes: [.init(normalizedRect: normRect, label: "几何拒判:\(reason)", accepted: false)],
                tag: "geom_reject"
            )
            ScanDebugLogger.shared.logEvent(type: "geom_gate_rejected", details: [
                "target": target,
                "reason": reason,
                "distM": candDist.map { Double($0) } ?? -1,
                "floorY": packet.floorY.map { Double($0) } ?? -999,
                "imageFile": rejImg
            ])
            rejectedVisualCandidate = RejectedVisualCandidate(
                normalizedRect: normRect,
                reason: "几何排除：\(reason)",
                portraitImageSize: portraitSize
            )
            lastSearchMissRemindTime = Date()
            assistantMessage = "📐 几何先验秒拒误报（\(reason)），请继续慢转寻找「\(target)」..."
            return
        }

        // 首次锁定（或未锁定时）：
        // - 若命中已知 3D 锚点（<= 0.90m）：直通秒锁纠偏；
        // - 若几何先验 .highConfidencePass（物理尺寸与真实离地高度双双高度吻合）：跳过 0.45s 停顿，直接 ~0.35s 极速 320px 无诱导核对；
        // - 若几何先验 .pass：轻停 0.22s 稳镜 + 320px 无诱导核对！
        var verifiedLabel = res.label
        var verifyPacket = packet
        let isKnownMappedMatch: Bool = {
            guard let cPos = candWorldPos else { return false }
            if let g = guidedAnchorObject, simd_distance(g.worldPosition, cPos) <= 0.90 {
                return true
            }
            return spatialMemory.allRememberedObjectsSnapshot().contains { obj in
                !obj.name.hasPrefix("区域")
                    && MLXFastVLMProvider.matchesSemanticTarget(target: target, text: "\(obj.name) \(obj.detailLabel)")
                    && simd_distance(obj.worldPosition, cPos) <= 0.90
            }
        }()

        let jumpedToNewObject: Bool = {
            guard lockedVisualTarget != nil, let prevPos = lastTargetWorldPos, let cPos = candWorldPos else { return false }
            return simd_distance(prevPos, cPos) > 0.48
        }()

        // 粘滞空间锁（防多目标/多疑似目标来回横跳刷屏“已找到”！）：
        // 当前已经 2B 精确确认锁住目标 A 时，拒绝 OWL 突然跳到 >0.48m 外另一个候选框 B！
        // 只有等目标 A 真正连续 3 帧离开镜头、或用户主动说“换一个 / 不是这个”时才允许切换目标！
        if lockedVisualTarget != nil && jumpedToNewObject {
            lockedConsecutiveMisses += 1
            if lockedConsecutiveMisses < 3 {
                return
            }
            lockedConsecutiveMisses = 0
            clearVisualLock()
        }

        // 两段式“2帧稳态出生 → 先报疑似 → 2B 精确确认 → 再报已确认找到”铁律：
        var isPreciselyConfirmed = (lockedVisualTarget != nil && !jumpedToNewObject)
        let needsPreciseVerify = !isPreciselyConfirmed

        if needsPreciseVerify {
            // 第一关：2 帧连续位置稳态门槛（彻底过滤单帧闪烁幽灵框，避免多个假目标来回触发“疑似/已找到”！）
            if let prevR = suspectCandidateRect,
               abs(prevR.midX - normRect.midX) < 0.24,
               abs(prevR.midY - normRect.midY) < 0.24 {
                suspectCandidateStreak += 1
            } else {
                suspectCandidateStreak = 1
            }
            suspectCandidateRect = normRect
            if isUsingOWLv2 && suspectCandidateStreak < 2 && lastOwlScore < 0.55 {
                assistantMessage = "👀 检测到单帧候选「\(target)」，防抖复查中..."
                return
            }

            if hasAnyModelReady {
                let nowSuspect = Date()
                assistantMessage = "🟡 疑似发现「\(target)」，正在 2B 精确确认..."
                radarEngine.playSwitchCue()
                if !isListening && nowSuspect.timeIntervalSince(lastSuspectedVoiceTime) >= 4.0 {
                    lastSuspectedVoiceTime = nowSuspect
                    isSpeakingNonLockStatus = true
                    speechEngine.speak("疑似发现\(target)，正在确认。", interrupt: true)
                }

                if !isTurbo08 {
                    if case .highConfidencePass = geomVerdict {
                        // 几何高度吻合跳过稳镜等待
                    } else {
                        try? await Task.sleep(nanoseconds: 200_000_000)
                        guard activeSearchTarget == target, !isListening else { return }
                        if let sharper = latestPacket {
                            let f1 = Self.forwardVector(from: packet.cameraTransform)
                            let f2 = Self.forwardVector(from: sharper.cameraTransform)
                            if Self.angleDegrees(between: f1, and: f2) <= 2.5 {
                                verifyPacket = sharper
                            }
                        }
                    }
                }

                isAnsweringScene = true
                let verify = await mlxQA.verifyCroppedCandidate(
                    target: target,
                    normalizedRect: normRect,
                    pixelBuffer: verifyPacket.pixelBuffer
                )
                isAnsweringScene = false
                guard activeSearchTarget == target, !isListening else { return }

                guard let v = verify else {
                    assistantMessage = "🟡 疑似目标复核中断，继续寻找「\(target)」..."
                    return
                }

                if !v.confirmed {
                    let trueLabel = ChineseObjectMap.extractBestHouseholdLabel(fromDescription: v.unbiasedDescription)
                    let rejDist = ARCameraEngine.sampleDistanceMeters(
                        for: candVisionBox,
                        in: verifyPacket.depthMap,
                        confidenceMap: verifyPacket.confidenceMap
                    ) ?? candDist
                    let rejWorldPos = rejDist.flatMap {
                        ARCameraEngine.worldPosition(for: candVisionBox, distance: $0, packet: verifyPacket)
                    }
                    if let rPos = rejWorldPos {
                        rejectedWorldPositionsForCurrentSearch.append(rPos)
                    }
                    // 2B 核验推翻 OWL 误报时，自动把这枚 512 维特征向量（2 KB，零图片）入队异步同步至 Cloudflare 多端聚合云！
                    if isUsingOWLv2 && lastOwlEmbedding.count == 512 {
                        CloudVectorSyncClient.shared.enqueueCorrection(
                            wrongTarget: target,
                            trueLabel: trueLabel ?? v.unbiasedDescription,
                            sceneEnv: detectedEnvironmentBadge ?? preferredSceneEnvironment.shortTitle,
                            owlScore: lastOwlScore,
                            negScore: lastOwlNegScore,
                            distM: rejDist,
                            embedding512: lastOwlEmbedding
                        )
                        cloudQueuedVectors = CloudVectorSyncClient.shared.pendingCount
                    }

                    let fix: (correctedAny: Bool, removedARAnchorIDs: [UUID])
                    if guidedCaptionCardID == nil {
                        fix = spatialMemory.correctMisidentifiedAnchors(
                            wrongTarget: target,
                            guidedAnchorID: guidedAnchorObject?.id,
                            nearWorldPosition: rejWorldPos,
                            correctedTrueLabel: trueLabel
                        )
                    } else {
                        fix = (false, [])
                    }
                    if !fix.removedARAnchorIDs.isEmpty {
                        cameraEngine.removeWorldAnchors(ids: Set(fix.removedARAnchorIDs))
                    }
                    let hadGuidedAnchor = (guidedAnchorObject != nil)
                    if guidedCaptionCardID == nil {
                        guidedAnchorObject = nil
                        anchorGuidanceBanner = nil
                        guidedAnchorFacingMissCount = 0
                    }
                    if fix.correctedAny {
                        syncMemoryHUD()
                    }

                    let rejImg = ScanDebugLogger.shared.saveAnnotatedSnapshot(
                        pixelBuffer: verifyPacket.pixelBuffer,
                        boxes: [.init(normalizedRect: normRect, label: "修正:\(trueLabel ?? v.unbiasedDescription)", accepted: false)],
                        tag: "reject"
                    )
                    ScanDebugLogger.shared.logEvent(type: "search_verify_rejected", details: [
                        "target": target,
                        "rawGroundOutput": res.rawOutput,
                        "verifyDesc": v.unbiasedDescription,
                        "correctedAnchorTo": trueLabel ?? "removed",
                        "anchorWasFixed": fix.correctedAny,
                        "latencyMs": v.latencyMs,
                        "imageFile": rejImg
                    ])
                    rejectedVisualCandidate = RejectedVisualCandidate(
                        normalizedRect: normRect,
                        reason: v.unbiasedDescription,
                        portraitImageSize: portraitSize
                    )
                    lastSearchMissRemindTime = Date()

                    let freshTransform = latestPacket?.cameraTransform ?? verifyPacket.cameraTransform
                    if let nextAnchor = spatialMemory.findBestMatchingAnchor(named: target, currentTransform: freshTransform) {
                        guidedAnchorObject = nextAnchor.object
                        lastTargetWorldPos = nextAnchor.object.worldPosition
                        lastTargetSeenTime = Date()
                        lastAnchorGuideVoiceTime = Date()
                        let fixNote = trueLabel.map { "核对是\($0)，已修正。" } ?? "不是\(target)。"
                        assistantMessage = "🔄 \(fixNote) 已切到下一个「\(target)」锚点：\(nextAnchor.guidance)"
                        isSpeakingNonLockStatus = true
                        speechEngine.speak("\(fixNote) 另一个\(nextAnchor.guidance)。", interrupt: true)
                        return
                    }

                    let fixSpeech: String
                    if fix.correctedAny || hadGuidedAnchor {
                        fixSpeech = trueLabel.map { "核对是\($0)，不是\(target)，继续找。" }
                            ?? "核对不是\(target)，继续找。"
                    } else {
                        fixSpeech = "核对是\(trueLabel ?? v.unbiasedDescription)，不是\(target)。"
                    }
                    assistantMessage = "🛡️ \(fixSpeech)"
                    isSpeakingNonLockStatus = true
                    speechEngine.speak(fixSpeech, interrupt: true)
                    return
                }

                // 2B 精确确认通过！
                isPreciselyConfirmed = true
                if !v.unbiasedDescription.isEmpty {
                    verifiedLabel = v.unbiasedDescription
                }
            } else {
                // 极少数 2B 尚未就绪的情况：只允许标记为疑似，绝不冒充已确认！
                isPreciselyConfirmed = false
            }
        }

        rejectedVisualCandidate = nil
        lockedConsecutiveMisses = 0
        suspectCandidateRect = nil
        suspectCandidateStreak = 0

        // 精准命中！严格使用【检测到 normRect 的那一帧 packet】做框内前景 LiDAR + 真实底边地面射线求交！
        let visionBox = CGRect(
            x: normRect.minX,
            y: 1.0 - normRect.maxY,
            width: normRect.width,
            height: normRect.height
        )
        let exactHit = cameraEngine.exactObjectWorldPosition(
            for: visionBox,
            packet: packet,
            isFloorTarget: isFloorTarget
        )
        let exactBoxDist = exactHit?.depth
        let displayDist = exactBoxDist ?? fallbackZoneDistance(for: normRect.midX)

        let cleanAnchorName = ChineseObjectMap.normalizeVisualLabelToChinese(target) ?? target
        let hitImg = ScanDebugLogger.shared.saveAnnotatedSnapshot(
            pixelBuffer: packet.pixelBuffer,
            boxes: [.init(
                normalizedRect: normRect,
                label: String(format: "%@ %.1fm", cleanAnchorName, displayDist ?? -1),
                accepted: true
            )],
            tag: "lock"
        )
        ScanDebugLogger.shared.logEvent(type: "search_locked", details: [
            "target": target,
            "cleanAnchorName": cleanAnchorName,
            "verifiedDesc": verifiedLabel,
            "rawGroundOutput": res.rawOutput,
            "distM": displayDist.map { Double($0) } ?? -1,
            "hasExactBoxDepth": exactBoxDist != nil,
            "imageFile": hitImg
        ])

        // 严格把【真实物理物品 3D 坐标】钉成原生 ARAnchor，并退出阶段1粗糙区域瞄准，切入阶段2真实物品导航！
        lastMissScanForward = nil
        lastMissScanPosition = nil
        if let hit = exactHit {
            let worldPos = hit.worldPos
            // 【VINS-Mono 4-DoF 固定大件地标自校准】：如果锁到的是永不移动的冰箱/门/桌子/开关，自动回正全屋走动累积漂移！
            if let driftFixed = spatialMemory.applyStaticLandmarkDriftCorrection(landmarkName: cleanAnchorName, observedPos: worldPos) {
                ScanDebugLogger.shared.logEvent(type: "vins_4dof_drift_corrected", details: [
                    "landmark": cleanAnchorName,
                    "driftMeters": Double(driftFixed)
                ])
            }
            // 仅在旧锚点是单品锚点（非大区域文字卡/体素格）且漂移 > 0.8m 时替换旧单品锚点
            if guidedCaptionCardID == nil,
               guidedVoxelNodeID == nil,
               let oldGuided = guidedAnchorObject,
               simd_distance(oldGuided.worldPosition, worldPos) > 0.80 {
                if let oldArID = spatialMemory.removeObject(id: oldGuided.id) {
                    cameraEngine.removeWorldAnchors(ids: [oldArID])
                }
            }
            guidedCaptionCardID = nil
            guidedVoxelNodeID = nil
            guidedCaptionZone = "正前"
            guidedTargetPitchDegrees = nil
            guidedAnchorObject = nil
            anchorGuidanceBanner = nil
            guidedAnchorFacingMissCount = 0
            rejectedWorldPositionsForCurrentSearch.removeAll()

            lastTargetWorldPos = worldPos
            lastTargetSeenTime = Date()
            let objID = UUID()
            let arID = cameraEngine.addWorldAnchor(at: worldPos, objectID: objID, name: cleanAnchorName)
            let vox = spatialMemory.upsertVoxelObservation(
                worldPos: worldPos,
                text: cleanAnchorName,
                isVerified: true,
                arAnchorID: arID
            )
            let rec = spatialMemory.recordObject(
                name: cleanAnchorName,
                detailLabel: cleanAnchorName,
                worldPosition: vox?.worldPosition ?? worldPos,
                arAnchorID: arID,
                preferredID: objID
            )
            if let obsolete = rec.obsoleteARAnchorID {
                cameraEngine.removeWorldAnchors(ids: [obsolete])
            }
            syncMemoryHUD()
        }

        // 启动/校正 60FPS Vision 追踪器
        lockedLabel = verifiedLabel
        smoothedNormRect = normRect
        smoothedDistance = displayDist
        let obs = VNDetectedObjectObservation(boundingBox: visionBox)
        trackQueue.async { [weak self] in
            self?.sequenceHandler = VNSequenceRequestHandler()
            self?.lastTrackedObservation = obs
        }

        applyLockedTargetUpdate(
            normRect: normRect,
            distance: displayDist,
            portraitSize: portraitSize,
            sourceTag: isPreciselyConfirmed ? "已确认锁定 \(res.latencyMs)ms" : "疑似候选 \(res.latencyMs)ms",
            isPreciselyConfirmed: isPreciselyConfirmed
        )
    }

    /// 60FPS（节流 ~24FPS）本地 Vision 光流追踪：在 Qwen 复核间隙丝滑拖动屏幕绿框 + 实时更新震动微调！
    private func runFastVisionTrackingIfLocked(packet: CameraFramePacket) {
        guard activeSearchTarget != nil, lockedVisualTarget != nil else { return }
        let now = CFAbsoluteTimeGetCurrent()
        guard now - lastTrackFrameTime >= 0.042, !isTrackBusy else { return } // ~24 FPS 丝滑且极省电
        lastTrackFrameTime = now
        isTrackBusy = true

        let portraitSize = CGSize(width: packet.imageResolution.height, height: packet.imageResolution.width)
        let depthMap = packet.depthMap
        let confidenceMap = packet.confidenceMap
        let pixelBuffer = packet.pixelBuffer

        trackQueue.async { [weak self] in
            guard let self = self, let prevObs = self.lastTrackedObservation else {
                self?.isTrackBusy = false
                return
            }

            let req = VNTrackObjectRequest(detectedObjectObservation: prevObs)
            req.trackingLevel = .fast

            do {
                try self.sequenceHandler.perform([req], on: pixelBuffer, orientation: .right)
                if let tracked = req.results?.first as? VNDetectedObjectObservation,
                   tracked.confidence >= 0.30 {
                    self.lastTrackedObservation = tracked
                    let vBox = tracked.boundingBox
                    let normRect = CGRect(
                        x: max(0, min(1, vBox.minX)),
                        y: max(0, min(1, 1.0 - vBox.maxY)),
                        width: max(0.03, min(1, vBox.width)),
                        height: max(0.03, min(1, vBox.height))
                    )
                    let boxDist = ARCameraEngine.sampleDistanceMeters(for: vBox, in: depthMap, confidenceMap: confidenceMap)
                    DispatchQueue.main.async {
                        self.isTrackBusy = false
                        guard self.activeSearchTarget != nil, self.lockedVisualTarget != nil else { return }
                        self.applyLockedTargetUpdate(
                            normRect: normRect,
                            distance: boxDist ?? self.smoothedDistance,
                            portraitSize: portraitSize,
                            sourceTag: "实时追踪"
                        )
                    }
                    return
                }
            } catch {
                // 追踪失败时静默等待下一次 Qwen 复核
            }

            DispatchQueue.main.async {
                self.isTrackBusy = false
            }
        }
    }

    /// 统一更新屏幕锁定框、空间磁滞方位、触觉微调震动与低频沉稳语音！
    private func applyLockedTargetUpdate(
        normRect: CGRect,
        distance: Float?,
        portraitSize: CGSize,
        sourceTag: String,
        isPreciselyConfirmed: Bool = true
    ) {
        // 1. 低通平滑，彻底消除框抖动和距离跳动
        let alpha: CGFloat = 0.35
        let smoothRect: CGRect
        if let prev = smoothedNormRect {
            smoothRect = CGRect(
                x: prev.minX + (normRect.minX - prev.minX) * alpha,
                y: prev.minY + (normRect.minY - prev.minY) * alpha,
                width: prev.width + (normRect.width - prev.width) * alpha,
                height: prev.height + (normRect.height - prev.height) * alpha
            )
        } else {
            smoothRect = normRect
        }
        smoothedNormRect = smoothRect

        let smoothDist: Float?
        if let d = distance {
            if let prev = smoothedDistance {
                smoothDist = prev + (d - prev) * 0.35
            } else {
                smoothDist = d
            }
        } else {
            smoothDist = smoothedDistance
        }
        smoothedDistance = smoothDist

        // 2. 空间磁滞（Hysteresis）：彻底消灭“向左向右来回跳”！
        let cx = smoothRect.midX
        switch stableHorizontalZone {
        case .center:
            if cx < 0.26 {
                stableHorizontalZone = .left
            } else if cx > 0.74 {
                stableHorizontalZone = .right
            }
        case .left:
            if cx > 0.42 {
                stableHorizontalZone = .center
            }
        case .right:
            if cx < 0.58 {
                stableHorizontalZone = .center
            }
        }

        let vertHint: String = smoothRect.midY > 0.68 ? "脚下" : (smoothRect.midY < 0.28 ? "上方" : "")
        let dirLabel: String
        switch stableHorizontalZone {
        case .center:
            dirLabel = vertHint.isEmpty ? "在镜头正中" : "镜头正中\(vertHint)"
        case .left:
            dirLabel = vertHint.isEmpty ? "在镜头偏左" : "偏左\(vertHint)"
        case .right:
            dirLabel = vertHint.isEmpty ? "在镜头偏右" : "偏右\(vertHint)"
        }

        let shouldPreemptAndAnnounceLock = !hasAnnouncedLock || isSpeakingNonLockStatus || (lockedVisualTarget == nil)

        // 3. 更新屏幕上可见的绿框 + 标签牌（让用户直接用肉眼确认锁的对不对！）
        lockedVisualTarget = LockedVisualTarget(
            normalizedRect: smoothRect,
            label: lockedLabel.isEmpty ? (activeSearchTarget ?? "目标") : lockedLabel,
            distanceMeters: smoothDist,
            directionText: dirLabel,
            sourceTag: sourceTag,
            portraitImageSize: portraitSize
        )

        // 4. 实时触觉微调震动引导（偏边柔震、对准正中清脆强震，越近越紧凑！）
        radarEngine.updateLockedHapticAim(
            normalizedCenterX: cx,
            normalizedCenterY: smoothRect.midY,
            distanceMeters: smoothDist
        )

        // 5. 沉稳低频语音播报：
        // - 刚经 2B 精确确认时，立即强行截断旧的“疑似/误报/未找到”语音并播报一次“已确认找到”；
        // - 若 6.5 秒内重复锁回同一个空间位置（<0.75m）且中间未报未找到，则静默恢复绿框与震动引导，绝不再复读“已找到”！
        let now = Date()
        let distText = smoothDist.map { $0 < 0.48 ? "伸手可及" : String(format: "约%.1f米", $0) } ?? ""
        let targetName = activeSearchTarget ?? lockedLabel

        assistantMessage = "🎯 已确认「\(lockedLabel)」· \(dirLabel)\(distText.isEmpty ? "" : " · \(distText)")"

        if !isListening && shouldPreemptAndAnnounceLock {
            let isSameSpotRecent: Bool = {
                guard !isSpeakingNonLockStatus,
                      let prevPos = lastConfirmedAnnouncementPos,
                      let curPos = lastTargetWorldPos,
                      now.timeIntervalSince(lastConfirmedAnnouncementTime) < 6.5 else {
                    return false
                }
                return simd_distance(prevPos, curPos) < 0.75
            }()

            hasAnnouncedLock = true
            isSpeakingNonLockStatus = false
            lastVoiceUpdateTime = now
            lastVoiceSpokenDist = smoothDist
            lastVoiceSpokenZone = stableHorizontalZone

            if !isSameSpotRecent {
                lastConfirmedAnnouncementPos = lastTargetWorldPos
                lastConfirmedAnnouncementTime = now
                // 立即切断任何残留的“疑似发现 / 误报核对 / 未找到”播报，抢占播报真目标！
                speechEngine.stop()
                radarEngine.playLockChime()
                let spoken = buildCalmVoiceCue(target: targetName, zone: stableHorizontalZone, vertHint: vertHint, dist: smoothDist, isFirstLock: true, isConfirmed: isPreciselyConfirmed)
                lastSpokenAnnouncementForFeedback = spoken
                speechEngine.speak(spoken, interrupt: true)
            }
            return
        }

        // 已经锁定后，靠震动微调为主；语音必须满足冷却 >= 4.2 秒且发生有意义变化才沉稳播报一句！
        guard !isListening, !speechEngine.isSpeaking, now.timeIntervalSince(lastVoiceUpdateTime) >= 4.2 else {
            return
        }

        let zoneBecameCentered = (stableHorizontalZone == .center && lastVoiceSpokenZone != .center)
        let distChangedSignificantly: Bool
        if let cur = smoothDist, let prev = lastVoiceSpokenDist {
            distChangedSignificantly = abs(cur - prev) >= 0.35 || (cur < 0.48 && prev >= 0.48)
        } else {
            distChangedSignificantly = false
        }

        if zoneBecameCentered || distChangedSignificantly {
            lastVoiceUpdateTime = now
            lastVoiceSpokenDist = smoothDist
            lastVoiceSpokenZone = stableHorizontalZone
            let spoken = buildCalmVoiceCue(target: targetName, zone: stableHorizontalZone, vertHint: vertHint, dist: smoothDist, isFirstLock: false)
            speechEngine.speak(spoken, interrupt: false)
        }
    }

    private func buildCalmVoiceCue(
        target: String,
        zone: StableHorizontalZone,
        vertHint: String,
        dist: Float?,
        isFirstLock: Bool,
        isConfirmed: Bool = true
    ) -> String {
        let distPart: String
        if let d = dist {
            distPart = d < 0.48 ? "，伸手可及" : String(format: "，约%.1f米", d)
        } else {
            distPart = ""
        }
        let vPart = vertHint.isEmpty ? "" : "，\(vertHint)"
        let lockPrefix = isConfirmed ? "已确认找到\(target)" : "疑似找到\(target)"

        switch zone {
        case .center:
            return isFirstLock
                ? "\(lockPrefix)，在镜头正前方\(distPart)\(vPart)"
                : "已对准\(target)\(distPart)\(vPart)"
        case .left:
            return isFirstLock
                ? "\(lockPrefix)，在镜头偏左\(distPart)\(vPart)"
                : "偏左\(distPart)\(vPart)"
        case .right:
            return isFirstLock
                ? "\(lockPrefix)，在镜头偏右\(distPart)\(vPart)"
                : "偏右\(distPart)\(vPart)"
        }
    }

    private func fallbackZoneDistance(for normX: CGFloat) -> Float? {
        if normX < 0.34 { return zoneDepth.leftMeters ?? zoneDepth.centerMeters }
        if normX > 0.66 { return zoneDepth.rightMeters ?? zoneDepth.centerMeters }
        return zoneDepth.centerMeters
    }

    private func clearVisualLock() {
        lockedVisualTarget = nil
        rejectedVisualCandidate = nil
        lockedConsecutiveMisses = 0
        suspectCandidateRect = nil
        suspectCandidateStreak = 0
        smoothedNormRect = nil
        smoothedDistance = nil
        hasAnnouncedLock = false
        radarEngine.resetLockState()
        trackQueue.async { [weak self] in
            self?.lastTrackedObservation = nil
        }
    }

    /// 0.01ms ARKit 3D 防错过护航：走过目标时按时钟方位（或角度）沉稳喊转身 + 3D 空间音频信标！
    private func announceTurnBackIfPassed(target: String, anchor: SIMD3<Float>, currentTransform: simd_float4x4) {
        let now = Date()
        let bearing = ARCameraEngine.relative3DBearing(from: currentTransform, to: anchor)
        let angleDeg = bearing.yawDeg
        let dist = bearing.distance3D
        guard dist <= 4.5 else { return }

        radarEngine.update3DDirectionBeacon(
            relativeYawDeg: angleDeg,
            relativePitchDeg: bearing.pitchErrDeg,
            distanceMeters: dist
        )

        guard now.timeIntervalSince(lastTurnBackAlertTime) >= 4.0, !speechEngine.isSpeaking else { return }
        guard abs(angleDeg) >= 55 else { return }

        let distStr = dist < 0.55 ? "半米内" : String(format: "%.1f米", dist)
        let turnPhrase = RadarGuidanceEngine.formatHorizontalTurn(
            yawDeg: angleDeg,
            useClockFace: useClockFaceGuidance,
            inPlace: false
        )
        let cmd = "走过了，\(turnPhrase)，约\(distStr)"
        lastTurnBackAlertTime = now
        lastVoiceUpdateTime = now
        assistantMessage = "↩️ \(cmd)（\(target)）"
        speechEngine.speak(cmd, interrupt: true)
    }

    /// 1.8 秒事件驱动室外/酒店楼道自动巡航单步：
    /// 1) 50ms 原生 1440px OCR 优先秒读酒店房号、大堂/Lobby/前台/电梯/出口指引牌（带左右方位 + 15秒去重）；
    /// 2) 200ms OWL-v2 单次多目标扫齐来车/电动车/自行车（算单目膨胀率 TTC）+ 电梯/楼梯/玻璃门/推车/红绿灯/斑马线；
    /// 3) 仅当发生显著移动/转向/新牌子/新路障时才唤起 2B 极简事件总结；通道畅通或返回“无”时保持绝对静音！
    private func runOutdoorCruiseStep(packet: CameraFramePacket) async {
        let now = Date()
        let nowSec = CFAbsoluteTimeGetCurrent()
        let posNow = SIMD3<Float>(packet.cameraTransform.columns.3.x, packet.cameraTransform.columns.3.y, packet.cameraTransform.columns.3.z)
        let fwdNow = Self.forwardVector(from: packet.cameraTransform)

        // 1. 50ms 1440px 定位 OCR（酒店房号 + 公共指引牌白名单）
        let ocrBoxes = await ocrEngine.recognizePositionedText(in: packet.pixelBuffer)
        guard isOutdoorCruiseEnabled, !isListening else { return }
        lastCruiseOCRStrings = ocrBoxes.map { $0.text }

        // 2. 200ms OWL-v2 全套交通危险与通道地标扫描 + 5~18m 单目框宽膨胀率来车 TTC
        var hazardHits: [OWLv2CoreMLDetector.CruiseHazardHit] = []
        if isOWLv2Ready {
            let res = await owlv2Detector.detectCruiseHazards(pixelBuffer: packet.pixelBuffer)
            hazardHits = res.hits
            if res.latencyMs > 0 {
                lastInferenceMs = res.latencyMs
                lastInputDimsText = "640²巡航·ANE"
                rollingFPS = 1000.0 / Double(max(1, res.latencyMs))
            }
        }
        guard isOutdoorCruiseEnabled, !isListening else { return }

        // 2a. 最高优先级：迎面/侧向靠近车辆/电动车/自行车/迎面行人 单目膨胀率 TTC 紧急预警（覆盖 LiDAR 5m 以外高速来车 + 迎面行人！）
        for hit in hazardHits where hit.isMovingThreat {
            let isPerson = (hit.label == "行人")
            let minW: CGFloat = isPerson ? 0.16 : 0.08
            let minExp: CGFloat = isPerson ? 0.055 : 0.035
            let maxTTC: Double = isPerson ? 2.5 : 3.0
            guard hit.normalizedRect.width >= minW else { continue }
            let w = hit.normalizedRect.width
            if let prev = prevThreatWidthByLabel[hit.label] {
                let dt = nowSec - prev.ts
                if dt >= 0.25 && dt <= 3.0 {
                    let dw = w - prev.width
                    let expansionRate = dw / CGFloat(dt)
                    if expansionRate > minExp {
                        let monoTTC = Double(w / expansionRate)
                        let newStreak = prev.streak + 1
                        prevThreatWidthByLabel[hit.label] = (w, nowSec, newStreak)
                        if monoTTC <= maxTTC && (newStreak >= 2 || (!isPerson && w >= 0.28)),
                           now.timeIntervalSince(lastVehicleTTCAlertTime) >= 3.2 {
                            lastVehicleTTCAlertTime = now
                            let dir = hit.normalizedRect.midX < 0.35 ? "左侧" : (hit.normalizedRect.midX > 0.65 ? "右侧" : "前方")
                            let warn = isPerson ? "\(dir)有人迎面走来，注意避让！" : "小心\(dir)\(hit.label)靠近！"
                            radarEngine.triggerCollisionWarning()
                            collisionAlertText = "⚠️ TTC≈\(String(format: "%.1f", monoTTC))s · \(warn)"
                            assistantMessage = "🚨 \(warn)"
                            lastSpokenAnnouncementForFeedback = warn
                            speechEngine.speak(warn, interrupt: true)
                            let img = ScanDebugLogger.shared.saveAnnotatedSnapshot(
                                pixelBuffer: packet.pixelBuffer,
                                boxes: [.init(normalizedRect: hit.normalizedRect, label: "\(hit.label) TTC=\(String(format: "%.1f", monoTTC))s", accepted: false)],
                                tag: "cruise_ttc"
                            )
                            ScanDebugLogger.shared.logEvent(type: "cruise_ttc_alert", details: [
                                "label": hit.label, "ttcSec": monoTTC, "width": Double(w), "dir": dir, "imageFile": img
                            ])
                            return
                        }
                    } else {
                        prevThreatWidthByLabel[hit.label] = (w, nowSec, 0)
                    }
                } else {
                    prevThreatWidthByLabel[hit.label] = (w, nowSec, 0)
                }
            } else {
                prevThreatWidthByLabel[hit.label] = (w, nowSec, 1)
            }
        }

        // 2b. P0-2 大面积占道/横挡障碍物 0.25s 毫秒级抢先预警（不等 VLM 慢推理！直接报行进方位 + 大小 + 距离 + 哪侧空可绕！）
        if let blocker = hazardHits.first(where: { $0.isLargeBlocker && $0.score >= 0.34 }) {
            let dir = blocker.normalizedRect.midX < 0.36 ? "左前方" : (blocker.normalizedRect.midX > 0.64 ? "右前方" : "正前方")
            let sizeTag = blocker.normalizedRect.width >= 0.48 ? "大型障碍横挡路面" : "较大障碍占道"
            let dM = fallbackZoneDistance(for: blocker.normalizedRect.midX)
            let distStr = (dM != nil && dM! <= 4.5) ? String(format: "%.1f米", dM!) : ""
            let lD = zoneDepth.leftMeters ?? 5.0
            let rD = zoneDepth.rightMeters ?? 5.0
            let bypassHint: String = {
                if blocker.normalizedRect.midX < 0.40 { return "，靠右绕行" }
                if blocker.normalizedRect.midX > 0.60 { return "，靠左绕行" }
                if lD - rD >= 0.5 { return "，左侧较空可绕" }
                if rD - lD >= 0.5 { return "，右侧较空可绕" }
                return "，注意绕行"
            }()
            let key = "blocker_\(dir)_\(blocker.label)"
            if shouldAnnounceCruiseEvent(key: key, now: now, cooldown: 5.5) {
                let warn = "\(dir)\(distStr)有\(sizeTag)\(bypassHint)"
                assistantMessage = "🚧 \(warn)（\(blocker.label)）"
                lastSpokenAnnouncementForFeedback = warn
                speechEngine.speak(warn, interrupt: true)
                let img = ScanDebugLogger.shared.saveAnnotatedSnapshot(
                    pixelBuffer: packet.pixelBuffer,
                    boxes: [.init(normalizedRect: blocker.normalizedRect, label: "\(blocker.label) w=\(Int(blocker.normalizedRect.width * 100))%", accepted: false)],
                    tag: "cruise_blocker"
                )
                ScanDebugLogger.shared.logEvent(type: "cruise_blocker_alert", details: [
                    "label": blocker.label, "width": Double(blocker.normalizedRect.width), "dir": dir, "distM": dM.map { Double($0) } ?? -1, "spoken": warn, "imageFile": img
                ])
                return
            }
        } else if let cDist = zoneDepth.centerMeters, cDist <= 2.35 {
            // 纯 LiDAR 兜底：哪怕 OWL 未命中，只要正前 <=2.35m 有明显横向挡路且两侧有一边更空，立刻毫秒报出！
            let lD = zoneDepth.leftMeters ?? 5.0
            let rD = zoneDepth.rightMeters ?? 5.0
            if max(lD, rD) - cDist >= 0.65 {
                let bypass = lD >= rD ? "左侧较空可绕" : "右侧较空可绕"
                if shouldAnnounceCruiseEvent(key: "lidar_front_block", now: now, cooldown: 5.0) {
                    let warn = String(format: "正前%.1f米有较大遮挡，%@", cDist, bypass)
                    assistantMessage = "🚧 \(warn)"
                    lastSpokenAnnouncementForFeedback = warn
                    speechEngine.speak(warn, interrupt: true)
                    return
                }
            }
        }

        // 2c. P0-4 斑马线最高优先瞬时提醒（硬负样本压制后高置信度直接报，不错过过街斑马线！）
        if let zebra = hazardHits.first(where: { $0.label == "斑马线" && $0.score >= 0.40 && $0.normalizedRect.midY >= 0.28 }) {
            if shouldAnnounceCruiseEvent(key: "zebra_crosswalk", now: now, cooldown: 12.0) {
                let dir = zebra.normalizedRect.midX < 0.34 ? "左前方" : (zebra.normalizedRect.midX > 0.66 ? "右前方" : "前方")
                let spoken = "\(dir)有斑马线，注意左右来车"
                assistantMessage = "🚶 \(spoken)"
                lastSpokenAnnouncementForFeedback = spoken
                speechEngine.speak(spoken, interrupt: true)
                let img = ScanDebugLogger.shared.saveAnnotatedSnapshot(
                    pixelBuffer: packet.pixelBuffer,
                    boxes: [.init(normalizedRect: zebra.normalizedRect, label: "斑马线 \(Int(zebra.score * 100))%", accepted: true)],
                    tag: "cruise_zebra"
                )
                ScanDebugLogger.shared.logEvent(type: "cruise_zebra_alert", details: [
                    "score": Double(zebra.score), "dir": dir, "imageFile": img
                ])
                return
            }
        }

        // 3. P0-3 三级指示牌/告示牌/门牌路由（绝不白名单乱砍景点与楼号，并能读图形箭头 + 长告示主动询问！）
        if let signageAction = classifyCruiseSignage(from: ocrBoxes) {
            switch signageAction {
            case .roomNumber(let dir, let room):
                if shouldAnnounceCruiseEvent(key: "room_\(room)", now: now, cooldown: 15.0) {
                    let spoken = "\(dir)\(room)房"
                    assistantMessage = "🚪 \(spoken)"
                    lastSpokenAnnouncementForFeedback = spoken
                    speechEngine.speak(spoken, interrupt: false)
                    let img = ScanDebugLogger.shared.saveAnnotatedSnapshot(pixelBuffer: packet.pixelBuffer, boxes: [], tag: "cruise_room")
                    ScanDebugLogger.shared.logEvent(type: "cruise_sign", details: [
                        "spoken": spoken, "ocrLines": Array(lastCruiseOCRStrings.prefix(12)), "imageFile": img
                    ])
                    return
                }

            case .longNotice(let dir, let title, let allLines):
                if shouldAnnounceCruiseEvent(key: "notice_\(Self.normalizeText(title))", now: now, cooldown: 25.0) {
                    pendingLongNoticeOCR = allLines
                    pendingLongNoticeTime = now
                    let distStr = zoneDepth.centerMeters.map { String(format: "%.1f米", $0) } ?? ""
                    let spoken = "\(dir)\(distStr)有告示牌（\(title)），需要详细念吗？"
                    assistantMessage = "📋 \(spoken)"
                    lastSpokenAnnouncementForFeedback = spoken
                    speechEngine.speak(spoken, interrupt: false)
                    let img = ScanDebugLogger.shared.saveAnnotatedSnapshot(pixelBuffer: packet.pixelBuffer, boxes: [], tag: "cruise_notice")
                    ScanDebugLogger.shared.logEvent(type: "cruise_sign", details: [
                        "spoken": spoken, "ocrLines": Array(allLines.prefix(15)), "imageFile": img
                    ])
                    return
                }

            case .directionalSign(let dir, let dedupKey, let allLines):
                if hasAnyModelReady && shouldAnnounceCruiseEvent(key: dedupKey, now: now, cooldown: 16.0) {
                    // 交给 2B 视觉读图 + 全量 OCR：完整看懂白色图形箭头（← → ↑）和全部目的地（沙滩/酒店大堂/恐龙乐园/水上乐园/4号楼）！
                    lastCruiseVLMForward = fwdNow
                    lastCruiseVLMPosition = posNow
                    lastCruiseVLMTime = now
                    isAnsweringScene = true
                    let ctx = SceneQAContext(
                        question: "这块在\(dir)的指示牌/楼栋牌上写了哪些地点或楼号？每个对应的箭头方向分别是指向左、向右还是直行？请完整用一句话念出。",
                        searchTarget: nil,
                        currentFrame: packet.pixelBuffer,
                        zoneDepth: zoneDepth,
                        ocrLines: allLines,
                        scanTier: .fine,
                        inspectMode: .signboardRead
                    )
                    let strongKind = useStrong2BForInspection ? mlxQA.preferredStrongModelOnDisk(preferred: selectedQAModel) : nil
                    let rawAns = (strongKind != nil)
                        ? await mlxQA.answerWithModel(strongKind!, context: ctx)
                        : await mlxQA.answer(context: ctx)
                    isAnsweringScene = false
                    guard isOutdoorCruiseEnabled, !isListening else { return }
                    let cleaned = rawAns
                        .replacingOccurrences(of: #"^🧠\[[^\]]+\]\s*"#, with: "", options: .regularExpression)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if !cleaned.isEmpty {
                        assistantMessage = "🪧 \(cleaned)"
                        lastSpokenAnnouncementForFeedback = cleaned
                        speechEngine.speak(cleaned, interrupt: false)
                        let img = ScanDebugLogger.shared.saveAnnotatedSnapshot(pixelBuffer: packet.pixelBuffer, boxes: [], tag: "cruise_sign")
                        ScanDebugLogger.shared.logEvent(type: "cruise_sign", details: [
                            "spoken": cleaned, "ocrLines": Array(allLines.prefix(15)), "imageFile": img
                        ])
                        return
                    }
                }
            }
        }

        // 4. P0-3 极速事件巡航节拍（1.2s 有障 / 2.0s 常规 + 480px LFM3 ~0.5s + 新障碍直接打断播报，彻底告别“走过才报”！）
        let owlStaticCue = hazardHits.first(where: { !$0.isMovingThreat && $0.score >= 0.36 })
        let movedDist = lastCruiseVLMPosition.map { simd_distance($0, posNow) } ?? 99.0
        let turnedDeg = lastCruiseVLMForward.map { Self.angleDegrees(between: $0, and: fwdNow) } ?? 99.0
        let hasNearObstacle = (zoneDepth.centerMeters ?? 9.0) <= 2.6
        let hasInterestingOCR = !ocrBoxes.isEmpty
        let minVLMInterval: TimeInterval = (owlStaticCue != nil || hasNearObstacle) ? 1.2 : 2.0
        let shouldRun2B = hasAnyModelReady
            && now.timeIntervalSince(lastCruiseVLMTime) >= minVLMInterval
            && (owlStaticCue != nil || movedDist >= 1.4 || turnedDeg >= 22.0 || hasNearObstacle || hasInterestingOCR)

        guard shouldRun2B else {
            if isTestRetentionMode && now.timeIntervalSince(lastCruiseVLMTime) >= 5.0 {
                lastCruiseVLMTime = now
                let snap = ScanDebugLogger.shared.saveAnnotatedSnapshot(pixelBuffer: packet.pixelBuffer, boxes: [], tag: "cruise_quiet")
                ScanDebugLogger.shared.logEvent(type: "cruise_quiet_check", details: [
                    "centerDistM": zoneDepth.centerMeters.map { Double($0) } ?? -1,
                    "ocrCount": ocrBoxes.count,
                    "imageFile": snap
                ])
            }
            return
        }

        lastCruiseVLMForward = fwdNow
        lastCruiseVLMPosition = posNow
        lastCruiseVLMTime = now

        let cueHint: String = {
            guard let cue = owlStaticCue else { return "" }
            let dir = cue.normalizedRect.midX < 0.35 ? "左侧" : (cue.normalizedRect.midX > 0.65 ? "右侧" : "前方")
            return "重点核查画面\(dir)是否真有障碍物或斑马线，按方位+大小+距离+绕行侧简报，普通墙面或树影则回“无”。"
        }()

        isAnsweringScene = true
        let ctx = SceneQAContext(
            question: "巡航避障筛查：先近后远，有斑马线、挡路障碍（方位+大小+距离+绕行侧）、台阶坑洼或关键大店名才简报一句，无事只回“无”。\(cueHint)",
            searchTarget: nil,
            currentFrame: packet.pixelBuffer,
            zoneDepth: zoneDepth,
            ocrLines: lastCruiseOCRStrings,
            scanTier: .fast,
            inspectMode: .eventCruise(environment: preferredSceneEnvironment)
        )
        let rawAns: String
        if useStrong2BForInspection, let strongKind = mlxQA.preferredStrongModelOnDisk(preferred: selectedQAModel) {
            rawAns = await mlxQA.answerWithModel(strongKind, context: ctx)
        } else {
            rawAns = await mlxQA.answer(context: ctx)
        }
        isAnsweringScene = false
        guard isOutdoorCruiseEnabled, !isListening else { return }

        let cleaned = rawAns
            .replacingOccurrences(of: #"^🧠\[[^\]]+\]\s*"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"\[[^\]]{1,18}\]"#, with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let quietReplies: Set<String> = ["无", "无。", "没有", "安全", "畅通", "通道畅通", "前方通道畅通", "无障碍", "前方无障碍"]
        let isSilent = cleaned.isEmpty
            || quietReplies.contains(cleaned)
            || cleaned.contains("树影")
            || (cleaned.count <= 10 && (cleaned.contains("畅通") || cleaned.contains("无障碍")) && !cleaned.contains("牌") && !cleaned.contains("门") && !cleaned.contains("斑马线"))

        let img = ScanDebugLogger.shared.saveAnnotatedSnapshot(pixelBuffer: packet.pixelBuffer, boxes: [], tag: isSilent ? "cruise_silent" : "cruise_event")
        ScanDebugLogger.shared.logEvent(type: "cruise_vlm_step", details: [
            "silent": isSilent,
            "answer": cleaned,
            "owlCue": owlStaticCue?.label ?? "",
            "ocrLines": Array(lastCruiseOCRStrings.prefix(10)),
            "centerDistM": zoneDepth.centerMeters.map { Double($0) } ?? -1,
            "imageFile": img
        ])

        if !isSilent && shouldAnnounceCruiseEvent(key: "vlm_\(Self.normalizeText(cleaned))", now: now, cooldown: 8.5) {
            assistantMessage = "🧭 巡航提醒：\(cleaned)"
            lastSpokenAnnouncementForFeedback = cleaned
            // P0-3：巡航新事件立即打断过时的上一句，绝不排队滞后！
            speechEngine.speak(cleaned, interrupt: true)
        }
    }

    private func shouldAnnounceCruiseEvent(key: String, now: Date, cooldown: TimeInterval) -> Bool {
        cruiseRecentPhrases = cruiseRecentPhrases.filter { now.timeIntervalSince($0.value) < 30.0 }
        if let prev = cruiseRecentPhrases[key], now.timeIntervalSince(prev) < cooldown {
            return false
        }
        cruiseRecentPhrases[key] = now
        return true
    }

    private enum CruiseSignageAction {
        case roomNumber(dir: String, room: String)
        case longNotice(dir: String, title: String, allLines: [String])
        case directionalSign(dir: String, dedupKey: String, allLines: [String])
    }

    /// P0-3 三级智能路牌/告示/楼栋门牌分类器：
    /// 1) 长篇告示牌（>=36字，如沙滩/景区/物业告示）→ 简报主题并主动询问是否详细朗读；
    /// 2) 酒店单行房号（4-3103 / 806）→ 0ms 瞬时报出方位与房号；
    /// 3) 多行景点/大堂/电梯/商铺/楼栋指示牌（含箭头或 4号楼 / 乐园 / 沙滩 / 大堂 / 出口 / 饭店）→ 交 2B 结合图形箭头完整报全！
    private func classifyCruiseSignage(from lines: [PositionedOCRLine]) -> CruiseSignageAction? {
        let validLines = lines.filter { $0.text.count >= 2 || ["<", ">", "←", "→", "↑", "↓", "《", "》"].contains($0.text) }
        guard !validLines.isEmpty else { return nil }
        let allTexts = validLines.map { $0.text }
        let avgMidX = validLines.reduce(CGFloat(0)) { $0 + $1.midX } / CGFloat(validLines.count)
        let avgDir = avgMidX < 0.34 ? "左侧" : (avgMidX > 0.66 ? "右侧" : "前方")
        let totalChars = allTexts.joined().count

        // 1. 长篇告示牌（如海边政府告示 / 收费说明 >= 36字 且包含告示/规定/提醒/注意/收费/严禁）
        let joinedAll = allTexts.joined(separator: " ")
        let noticeMarkers = ["告示", "公告", "通知", "提示", "规定", "严禁", "禁止", "不得", "收费", "安全防范", "温馨"]
        if totalChars >= 36 && (validLines.count >= 4 || noticeMarkers.contains(where: { joinedAll.contains($0) })) {
            let firstTitle = allTexts.first(where: { $0.count >= 2 && $0.count <= 14 }) ?? "文字告示"
            return .longNotice(dir: avgDir, title: firstTitle, allLines: allTexts)
        }

        // 2. 单行酒店门牌号（如 806、1208、4-3103、A305）
        let roomRegex = try? NSRegularExpression(pattern: #"^([A-Fa-f]|\d{1,2}-)?\d{3,4}[A-Za-z]?$"#)
        if validLines.count <= 2 {
            for line in validLines {
                let clean = line.text.replacingOccurrences(of: " ", with: "")
                let range = NSRange(clean.startIndex..<clean.endIndex, in: clean)
                if let rx = roomRegex, rx.firstMatch(in: clean, range: range) != nil {
                    return .roomNumber(dir: line.directionTag, room: clean)
                }
            }
        }

        // 3. P1-5 严格隔离「真方向/楼栋指示牌」与「普通街边餐饮/商铺菜单招牌」：
        // 只有明确命中导向箭头或公共导视词才进入 .directionalSign（箭头读图），
        // 严禁把“潮汕肠粉/沙县小吃/鲜牛肉”菜单招牌塞给箭头提示词诱发幻觉！
        let shopMenuMarkers = [
            "肠粉", "汤粉", "荡粉", "蒸饭", "小吃", "牛肉", "海鲜", "饭店", "餐饮", "砂锅粥",
            "火锅", "烧烤", "老字号", "早午晚餐", "大生蚝", "元/斤", "元/个", "元/份", "特价", "菜单"
        ]
        let isLikelyShopMenu = shopMenuMarkers.contains(where: { joinedAll.contains($0) })
        let dirMarkers = [
            "←", "→", "↑", "↓", "◀", "▶",
            "大堂", "lobby", "大厅", "前台", "reception", "电梯", "elevator", "出口", "exit", "入口",
            "卫生间", "洗手间", "wc", "楼梯", "乐园", "沙滩", "beach", "停车场", "号楼", "栋",
            "安检", "候车", "登机", "站台", "方向", "指路", "导览"
        ]
        let lowerJoined = joinedAll.lowercased()
        let hasDirKeyword = dirMarkers.contains(where: { lowerJoined.contains($0) })
        let hasBuildingNum = joinedAll.range(of: #"\d+\s*号楼"#, options: .regularExpression) != nil
        if (hasDirKeyword || hasBuildingNum) && !isLikelyShopMenu {
            let keyText = Self.normalizeText(allTexts.prefix(4).joined())
            guard keyText.count >= 2 else { return nil }
            return .directionalSign(dir: avgDir, dedupKey: "sign_\(keyText.prefix(20))", allLines: allTexts)
        }
        return nil
    }

    private func runSceneChangeStep(packet: CameraFramePacket) async {
        let fwd = simd_normalize(-SIMD3<Float>(
            packet.cameraTransform.columns.2.x,
            packet.cameraTransform.columns.2.y,
            packet.cameraTransform.columns.2.z
        ))
        if let prev = lastSceneAnnouncedForward {
            let dotVal = max(-1.0, min(1.0, simd_dot(prev, fwd)))
            let angleDeg = acos(dotVal) * (180.0 / .pi)
            if angleDeg < 35.0 { return }
        }
        lastSceneAnnouncedForward = fwd
        // 换视角自动播报也接入 50ms 苹果原生高清 OCR，按室内房间 / 建筑内部 / 室外户外分级播报！
        let quickOCR = await ocrEngine.recognizeText(in: packet.pixelBuffer)
        await runVLMOnce(
            question: "全景导览当前前方环境。",
            searchTarget: nil,
            ocrLines: quickOCR,
            packet: packet,
            isBackgroundLoop: true,
            inspectMode: .panoramicGuide(environment: preferredSceneEnvironment),
            forceStrongModel: false
        )
    }

    private func stopLiveLoop() {
        isOutdoorCruiseEnabled = false
        isSceneChangeNarrationEnabled = false
        isSceneMappingEnabled = false
        activeSearchTarget = nil
        guidedAnchorObject = nil
        guidedCaptionCardID = nil
        guidedVoxelNodeID = nil
        guidedCaptionZone = "正前"
        guidedTargetPitchDegrees = nil
        anchorGuidanceBanner = nil
        guidedAnchorFacingMissCount = 0
        triedCaptionCardIDsForCurrentSearch.removeAll()
        triedVoxelIDsForCurrentSearch.removeAll()
        rejectedWorldPositionsForCurrentSearch.removeAll()
        lastMissScanForward = nil
        lastMissScanPosition = nil
        hasAnnouncedLock = false
        isSpeakingNonLockStatus = false
        suspectCandidateRect = nil
        suspectCandidateStreak = 0
        lockedConsecutiveMisses = 0
        lastConfirmedAnnouncementPos = nil
        lastConfirmedAnnouncementTime = .distantPast
        lastSuspectedVoiceTime = .distantPast
        lastVoiceSpokenDist = nil
        lastVoiceSpokenZone = nil
        lastSceneAnnouncedForward = nil
        lastTargetWorldPos = nil
        lastTargetSeenTime = .distantPast
        clearVisualLock()
        liveLoopTask?.cancel()
        liveLoopTask = nil
    }

    // MARK: - 分辨率 & 补光灯

    func setScanTier(_ tier: ScanTier, announce: Bool = true) {
        scanTier = tier
        radarEngine.playSwitchCue()
        assistantMessage = tier.voiceDescription
        if announce {
            speechEngine.speak(tier.voiceDescription, interrupt: true)
        }
    }

    func cycleScanTier(forward: Bool) {
        let all = ScanTier.allCases
        guard let idx = all.firstIndex(of: scanTier) else { return }
        let nextIdx = forward ? (idx + 1) % all.count : (idx - 1 + all.count) % all.count
        setScanTier(all[nextIdx], announce: true)
    }

    func toggleTorchManually() {
        let next = !cameraEngine.isTorchOn
        cameraEngine.setTorch(enabled: next, level: 0.45)
        isTorchActive = cameraEngine.isTorchOn
        if !next { darkFrameStreak = 0 }
    }

    func toggleARAnchorDebugView() {
        showARAnchors.toggle()
        radarEngine.playSwitchCue()
        syncMemoryHUD()
        assistantMessage = showARAnchors
            ? "📍 已开启 ARKit 3D 视觉锚点调试视图（黄点=特征点云，绿球=3D物品锚点）"
            : "已关闭 ARKit 3D 锚点调试视图"
    }

    func toggle3DMeshView() {
        guard cameraEngine.isMeshReconstructionSupported else {
            assistantMessage = "当前设备不支持 LiDAR 3D 网格建模"
            return
        }
        if !show3DMesh && mlxQA.availableMemoryMB < 520 {
            assistantMessage = "⚠️ 当前可用内存偏紧（\(mlxQA.availableMemoryMB)MB），暂不开 3D 网格以防闪退"
            return
        }
        show3DMesh.toggle()
        cameraEngine.setMeshReconstruction(enabled: show3DMesh)
        radarEngine.playSwitchCue()
        assistantMessage = show3DMesh
            ? "🧊 已开启 ARKit LiDAR 实时 3D 房间网格建模（青色立体线框）"
            : "已关闭 3D 房间网格建模（释放显存）"
    }

    func recallMemory(targetChinese: String) {
        handleIntent(.recallMemory(targetName: targetChinese))
    }

    private func syncMemoryHUD() {
        memoryKeyframeCount = spatialMemory.keyframeCount
        rememberedAnchors = spatialMemory.allRememberedObjectsSnapshot()
        captionCards = spatialMemory.allCaptionCardsSnapshot()
        voxelNodes = spatialMemory.allVoxelNodesSnapshot()
        avgVoxelStdDevM = spatialMemory.voxelVarianceSummary().avgStdDevM
        minimapTrailXZ = spatialMemory.walkingTrailSnapshot()
        minimapKeyframePositionsXZ = spatialMemory.keyframePositionsSnapshot()
    }

    // MARK: - 用户交互动作

    func toggleVoiceListening() {
        if isListening {
            voiceEngine.stopListening()
            return
        }
        speechEngine.stop()
        voiceEngine.isMutedForTTS = false
        radarEngine.playListenCue()
        liveTranscript = "请说指令：找xx / 读xx / 看xx / 停"
        voiceEngine.startListening()
    }

    func startSearch(targetChinese: String) {
        handleIntent(.findObject(targetName: targetChinese))
    }

    func stopAll() {
        stopLiveLoop()
        speechEngine.stop()
        voiceEngine.isMutedForTTS = false
        assistantMessage = "已安静待命。点屏幕或按键说：找开关 · 找水杯 · 找插座 · 找垃圾桶 · 看前面 · 读包装"
        speechEngine.speak("已停止。", interrupt: true)
    }

    /// 按钮 1【全景导览】：物理独立通道——先判断室内房间 / 建筑内部 / 室外户外，再结合 1440px OCR + LiDAR + 2B强模型播报布局/导视/避障！
    func runPanoramicGuide() {
        stopLiveLoop()
        guard ensureAnyVLMReadyOrPrompt() else { return }
        guard let packet = latestPacket else {
            speechEngine.speak("摄像头还没准备好。", interrupt: true)
            return
        }
        radarEngine.playSwitchCue()
        let envMode = preferredSceneEnvironment
        assistantMessage = "🧭 全景导览中（\(envMode.shortTitle) · 1440px OCR + \(useStrong2BForInspection ? "2B强模型" : selectedQAModel.shortTitle)）..."
        Task {
            for _ in 0..<30 {
                if !self.isAnsweringScene { break }
                try? await Task.sleep(nanoseconds: 100_000_000)
            }
            let livePacket = self.latestPacket ?? packet
            let detectedOCR = await self.ocrEngine.recognizeText(in: livePacket.pixelBuffer)
            await self.runVLMOnce(
                question: "按当前场景进行全景导览。",
                searchTarget: nil,
                ocrLines: detectedOCR,
                packet: livePacket,
                isBackgroundLoop: false,
                inspectMode: .panoramicGuide(environment: envMode),
                forceStrongModel: self.useStrong2BForInspection
            )
        }
    }

    /// 按钮 2【精细识物 / 读文字】：物理独立通道——固定 1440px OCR + 768px 强模型(2B)精细区分遥控器型号/剃须刀/水杯材质并读包装/药盒文字！
    func runCloseUpDetailInspect(subject: String? = nil) {
        stopLiveLoop()
        mlxQA.releaseMemoryCache()

        guard let packet = latestPacket else {
            speechEngine.speak("摄像头还没准备好。", interrupt: true)
            return
        }
        radarEngine.playSwitchCue()
        let label = subject ?? "物品细节与文字"
        assistantMessage = "🔍 精细识物中（\(label) · 1440px OCR + \(useStrong2BForInspection ? "2B强模型" : selectedQAModel.shortTitle)）..."
        Task {
            for _ in 0..<25 {
                if !self.isAnsweringScene { break }
                try? await Task.sleep(nanoseconds: 100_000_000)
            }
            self.mlxQA.releaseMemoryCache()
            let livePacket = self.latestPacket ?? packet
            let lines = await self.ocrEngine.recognizeText(in: livePacket.pixelBuffer)

            if self.ensureAnyVLMReadyOrPrompt() {
                let q = subject.map { "只根据画面实事求是说明这个「\($0)」的具体品类、构造特征或核心文字。" }
                    ?? "眼前画面中央具体是什么物体或文字告示？若是牌子、疏散图或包装请直接读出标题品名与关键内容；若是实物请直接说出具体品类、品牌与关键特征。"
                await self.runVLMOnce(
                    question: q,
                    searchTarget: nil,
                    ocrLines: lines,
                    packet: livePacket,
                    isBackgroundLoop: false,
                    inspectMode: .closeUpDetail,
                    forceStrongModel: self.useStrong2BForInspection
                )
            } else if !lines.isEmpty {
                let combined = lines.prefix(10).joined(separator: "，")
                self.assistantMessage = "📖 \(combined)"
                self.speechEngine.speak("写着：\(combined)", interrupt: true)
            } else {
                self.assistantMessage = "未检测到清晰文字，且本地视觉模型尚未加载。"
                self.speechEngine.speak("没看清字，请先等待模型就绪。", interrupt: true)
            }
        }
    }

    func describeCurrentScene() {
        runPanoramicGuide()
    }

    func readVisibleText() {
        runCloseUpDetailInspect(subject: nil)
    }

    // MARK: - 绑定与硬件安全护盾

    private var hasAnyModelReady: Bool {
        mlxQA.detailConfirmModel != nil || mlxQA.fastScreeningModel != nil
    }

    private func setupBindings() {
        volumeController.onVolumeUpPressed = { [weak self] in
            self?.toggleVoiceListening()
        }
        volumeController.onVolumeDownPressed = { [weak self] in
            self?.stopAll()
        }

        mlxQA.onModelStateChanged = { [weak self] kind, state in
            guard let self = self else { return }
            self.vlmStates[kind] = state
            self.isDualCascadeActive = self.mlxQA.isDualCascadeActive

            if state.isDownloading {
                self.activeDownloadingVLM = kind
            } else if self.activeDownloadingVLM == kind {
                self.activeDownloadingVLM = nil
            }

            if state == .ready {
                // 彻底静默就绪：只在屏幕文字提示，绝不乱播报“视觉助手已就绪”！
                self.assistantMessage = "✅ \(kind.shortTitle) 已就绪（静默待命中）"
            }
        }

        speechEngine.onSpeakingStateChanged = { [weak self] speaking in
            self?.voiceEngine.isMutedForTTS = speaking
        }

        voiceEngine.onListeningStateChanged = { [weak self] listening in
            self?.isListening = listening
        }

        voiceEngine.onPartialTranscript = { [weak self] partial in
            self?.liveTranscript = partial
        }

        voiceEngine.onFinalCommand = { [weak self] text in
            guard let self = self else { return }
            self.liveTranscript = "你说：\(text)"
            let intent = ChineseObjectMap.parseIntent(from: text)
            ScanDebugLogger.shared.logEvent(type: "voice_command", details: [
                "rawTranscript": text,
                "parsedIntent": String(describing: intent)
            ])
            self.handleIntent(intent)
        }

        voiceEngine.onError = { [weak self] msg in
            self?.assistantMessage = msg
        }

        cameraEngine.onTrackingStatusChanged = { [weak self] mappingStatus, trackingState in
            DispatchQueue.main.async {
                guard let self = self else { return }
                if self.isSceneMappingEnabled {
                    self.roomMapStatusBadge = self.cameraEngine.mappingScaleStatusText
                }
                // 盲人安全防漂移铁律：一旦 ARKit 追踪中断、重定位或过快晃动（如走进另一个房间、遮挡镜头、切换场景），
                // 立刻清空短时 3D 坐标锚点，绝不拿跨房间漂移坐标误导盲人！
                switch trackingState {
                case .notAvailable, .limited(.relocalizing), .limited(.initializing):
                    self.guidedAnchorObject = nil
                    self.anchorGuidanceBanner = nil
                    self.lastTargetWorldPos = nil
                    self.lastTargetSeenTime = .distantPast
                default:
                    break
                }
            }
        }

        datasetRecorder.onFrameCountChanged = { [weak self] count in
            self?.recordedDatasetFrames = count
            if self?.datasetRecorder.isRecording == false {
                self?.isRecordingDataset = false
            }
        }

        cameraEngine.onFrame = { [weak self] packet in
            guard let self = self else { return }
            // Phase 0 (P0.8 + F10): 原始数据采集直接在 ARKit 后台队列跑，绝不阻塞主线程！
            self.datasetRecorder.recordFrameIfNeeded(packet: packet)

            // 合并派发至主线程：主线程忙时自动丢弃中间冗余帧，杜绝 ARFrame 缓冲池耗尽卡死！
            guard self.frameDispatchGate.tryAcquire() else { return }
            DispatchQueue.main.async { [weak self] in
                guard let self = self else { return }
                self.frameDispatchGate.release()
                self.latestPacket = packet
                self.detectedFloorY = packet.floorY
                self.updateAngularVelocity(from: packet)
                self.runFastVisionTrackingIfLocked(packet: packet)
                self.runSafetyAndCoachChecksIfNeeded(packet: packet)
            }
        }
    }

    private func runSafetyAndCoachChecksIfNeeded(packet: CameraFramePacket) {
        let now = Date()
        guard now.timeIntervalSince(lastSelfCheckTime) >= 0.25 else { return }
        lastSelfCheckTime = now

        let zones = ARCameraEngine.sampleThreeZoneObstacles(
            in: packet.depthMap,
            confidenceMap: packet.confidenceMap
        )
        zoneDepth = zones
        liveAvailableMemoryMB = mlxQA.availableMemoryMB

        // 自动内存 & 温控保命阀：剩余内存低于 480MB 或硬件达到严重发热时，提前关闭 3D 网格线框并清理 MLX 显存缓存（给 Qwen 留足 400MB 峰值安全冗余！）
        if show3DMesh && (mlxQA.availableMemoryMB < 480 || isThermalPowerSaverActive) {
            show3DMesh = false
            cameraEngine.setMeshReconstruction(enabled: false)
            mlxQA.releaseMemoryCache()
            assistantMessage = isThermalPowerSaverActive
                ? "🌡️ 手机温度升高，已自动关闭 3D 网格线框降温省电"
                : "🛡️ 内存偏紧（余\(mlxQA.availableMemoryMB)MB），已自动关闭 3D 网格线框保稳定"
        }

        // 后台静默记录 20 分钟视角关键帧 + 行走轨迹 + 4Hz 更新镜头在 (0,0,0) 世界坐标系里的实时 (X, Y, Z, 偏航, 俯仰)！
        let telemetry = ARCameraEngine.cameraPoseTelemetry(from: packet.cameraTransform)
        cameraWorldPos = telemetry.pos
        cameraYawDeg = telemetry.yawDeg
        cameraPitchDeg = telemetry.pitchDeg
        latestCameraTransform = packet.cameraTransform

        spatialMemory.recordWalkingStep(transform: packet.cameraTransform)
        spatialMemory.captureKeyframeIfNeeded(packet: packet)
        spatialMemory.syncPositionsFromARSession(cameraEngine.currentAnchorPositions())

        if showARAnchors || guidedAnchorObject != nil {
            minimapUserPosXZ = SIMD2<Float>(packet.cameraTransform.columns.3.x, packet.cameraTransform.columns.3.z)
            let fwd3 = -SIMD3<Float>(packet.cameraTransform.columns.2.x, packet.cameraTransform.columns.2.y, packet.cameraTransform.columns.2.z)
            minimapUserFwdXZ = SIMD2<Float>(fwd3.x, fwd3.z)
            minimapTrailXZ = spatialMemory.walkingTrailSnapshot()
            minimapKeyframePositionsXZ = spatialMemory.keyframePositionsSnapshot()
        }

        // 4Hz 实时【任意站位/蹲起 3D 向量指向引导】：
        // - 阶段 1（guidedVoxelNodeID != nil || guidedCaptionCardID != nil）：纯向量 Rᵀ(P_obj - P_user) 只指挥原地对准搜索，绝不催走到锚点脸上！
        // - 阶段 2（真实物理物品锚点）：引导精准度数转向 + 走向物品真实物理位置！
        if let target = activeSearchTarget,
           var guided = guidedAnchorObject,
           lockedVisualTarget == nil,
           !isListening {
            if let voxID = guidedVoxelNodeID, let liveVox = spatialMemory.voxelNode(byID: voxID) {
                guided.worldPosition = liveVox.worldPosition
                guidedAnchorObject = guided
            } else if let zoneID = guidedCaptionCardID {
                // 严格读取同步后的左/中/右独立子区深度坐标，绝不覆盖回中心 ARAnchor！
                if let liveCard = spatialMemory.captionCard(byID: zoneID) {
                    guided.worldPosition = liveCard.estimatedWorldPosition(forZone: guidedCaptionZone)
                    guidedAnchorObject = guided
                }
            } else if let arID = guided.arAnchorID, let livePos = cameraEngine.currentAnchorPositions()[arID] {
                guided.worldPosition = livePos
                guidedAnchorObject = guided
            }

            let bearing = ARCameraEngine.relative3DBearing(
                from: packet.cameraTransform,
                to: guided.worldPosition
            )
            let angleDeg = bearing.yawDeg
            let pitchDiff = bearing.pitchErrDeg
            let dist = bearing.distance3D
            let distStr = dist < 0.55 ? "半米内" : String(format: "%.1f米", dist)
            let absAngle = abs(angleDeg)
            let roundedPitchDeg = max(10, Int((abs(pitchDiff) / 5.0).rounded()) * 5)
            let needsTiltUp = pitchDiff > 12.0
            let needsTiltDown = pitchDiff < -12.0

            // Phase 2: 发射 Soundscape 式 3D 空间方位音频信标（AirPods A2DP 立体声听声辨位！）
            radarEngine.update3DDirectionBeacon(
                relativeYawDeg: angleDeg,
                relativePitchDeg: pitchDiff,
                distanceMeters: dist
            )

            let turnHint: String
            var voiceInstruction: String? = nil
            let isZoneSearchStage = (guidedCaptionCardID != nil || guidedVoxelNodeID != nil)

            if isZoneSearchStage && dist < 0.75 {
                turnHint = "离区域太近画面过小 · 请后退一步再对准"
                voiceInstruction = "离该区域太近画面太小，请后退一步再对准扫描"
            } else if absAngle > 20 {
                let phrase = RadarGuidanceEngine.formatHorizontalTurn(
                    yawDeg: angleDeg,
                    useClockFace: useClockFaceGuidance,
                    inPlace: isZoneSearchStage
                )
                turnHint = "\(phrase)（约\(distStr)）"
                voiceInstruction = "\(phrase)，约\(distStr)"
            } else if needsTiltUp {
                turnHint = "水平已正 · 镜头向上抬 \(roundedPitchDeg)°"
                voiceInstruction = "方向对了，镜头向上抬\(roundedPitchDeg)度"
            } else if needsTiltDown {
                turnHint = "水平已正 · 镜头向下压 \(roundedPitchDeg)°"
                voiceInstruction = "方向对了，镜头向下压\(roundedPitchDeg)度"
            } else if isZoneSearchStage {
                // 阶段 1 已经对准区域锚点 → 原地稳住扫描锁定物品实际坐标，绝不催用户往墙上走！
                turnHint = "已对准区域(\(distStr)) · 请原地稳住正在搜索物品"
                voiceInstruction = "方向已对准，请原地稳住镜头，正在搜索\(target)"
            } else {
                // 阶段 2 已经知道物品真实物理坐标 → 引导走近伸手拿！
                turnHint = "12点正前方 · 往前走 \(distStr)"
                voiceInstruction = dist >= 0.55 ? "正前方，请往前走\(distStr)" : nil
                radarEngine.updateLockedHapticAim(normalizedCenterX: 0.5, normalizedCenterY: 0.5, distanceMeters: dist)
            }

            let stageTag = isZoneSearchStage ? "🔭 瞄准搜索「\(target)」" : "📍 直达物理位置「\(target)」"
            anchorGuidanceBanner = "\(stageTag)：\(turnHint)"

            if let spoken = voiceInstruction,
               !speechEngine.isSpeaking,
               now.timeIntervalSince(lastAnchorGuideVoiceTime) >= 4.2 {
                lastAnchorGuideVoiceTime = now
                speechEngine.speak(spoken, interrupt: false)
            }
        } else if anchorGuidanceBanner != nil {
            anchorGuidanceBanner = nil
        }

        let kfCount = spatialMemory.keyframeCount
        if kfCount != memoryKeyframeCount {
            memoryKeyframeCount = kfCount
            rememberedAnchors = spatialMemory.allRememberedObjectsSnapshot()
        }

        // 4Hz 零延迟 ARKit 瞬时防错过监测（严格限【本次寻物 12 秒内刚刚亲眼锁定过】且【同房间未断追踪】的瞬时位置！）
        if let target = activeSearchTarget,
           lockedVisualTarget == nil,
           let anchor = lastTargetWorldPos,
           !isListening,
           Date().timeIntervalSince(lastTargetSeenTime) <= 12.0 {
            let (angleDeg, dist) = ARCameraEngine.relativeBearingAndDistance(from: packet.cameraTransform, to: anchor)
            if abs(angleDeg) >= 70 && dist <= 3.5 {
                announceTurnBackIfPassed(target: target, anchor: anchor, currentTransform: packet.cameraTransform)
            }
        }

        if isCollisionShieldEnabled {
            // 如果正在伸手拿已锁定的近处目标，不误报防撞
            let reachingLocked = (lockedVisualTarget?.distanceMeters ?? 9.9) < 0.60
            var emergencyMsg: String? = nil
            if !reachingLocked, let c = zones.centerMeters, c < 0.56 {
                collisionAlertText = String(format: "正前 %.2f 米有近距障碍", c)
                emergencyMsg = String(format: "正前%.1f米障碍", c)
                radarEngine.triggerCollisionWarning()
            } else if !reachingLocked, let l = zones.leftMeters, l < 0.40 {
                collisionAlertText = String(format: "左侧 %.2f 米有障碍", l)
                emergencyMsg = "左侧贴近障碍"
                radarEngine.triggerCollisionWarning()
            } else if !reachingLocked, let r = zones.rightMeters, r < 0.40 {
                collisionAlertText = String(format: "右侧 %.2f 米有障碍", r)
                emergencyMsg = "右侧贴近障碍"
                radarEngine.triggerCollisionWarning()
            } else if collisionAlertText != nil {
                collisionAlertText = nil
            }

            if let msg = emergencyMsg,
               (activeSearchTarget != nil || isSceneChangeNarrationEnabled || isOutdoorCruiseEnabled),
               !isListening,
               !speechEngine.isSpeaking,
               now.timeIntervalSince(lastEmergencyVoiceTime) >= 6.5 {
                lastEmergencyVoiceTime = now
                speechEngine.speak(msg, interrupt: true)
            }

            // 60Hz 生命安全急救层（论文标准）：① 双向/单向快速靠近 TTC；② 前方坑沟/下台阶跌落；③ 头胸悬空撞头！
            let safetyActive = (isOutdoorCruiseEnabled || activeSearchTarget != nil || isSceneChangeNarrationEnabled) && !isListening
            let nowSec = CFAbsoluteTimeGetCurrent()
            if let curC = zones.centerMeters, curC >= 0.30, curC <= 4.2 {
                if let prevD = prevCenterLiDARDist {
                    let dt = Float(nowSec - prevCenterLiDARTime)
                    if dt >= 0.15 && dt <= 0.80 {
                        let vClose = (prevD - curC) / dt // 正值 = 相对靠近速度（自动合成人走+物动双向速度！）
                        if vClose >= 0.90 && curC <= 3.5 {
                            let ttc = curC / vClose
                            closingThreatStreak += 1
                            if ttc <= 2.3 && closingThreatStreak >= 2,
                               safetyActive,
                               now.timeIntervalSince(lastVehicleTTCAlertTime) >= 3.2 {
                                lastVehicleTTCAlertTime = now
                                closingThreatStreak = 0
                                let msg = "小心前方快速靠近！"
                                collisionAlertText = String(format: "🚨 靠近 %.1fm/s · TTC %.1fs", vClose, ttc)
                                radarEngine.triggerCollisionWarning()
                                lastSpokenAnnouncementForFeedback = msg
                                speechEngine.speak(msg, interrupt: true)
                            }
                        } else {
                            closingThreatStreak = 0
                        }
                    }
                }
                prevCenterLiDARDist = curC
                prevCenterLiDARTime = nowSec
            } else {
                closingThreatStreak = 0
            }

            let spatialHazard = ARCameraEngine.sampleSpatialSafetyHazards(packet: packet)
            if spatialHazard.dropoffDetected {
                dropoffHazardStreak += 1
                if dropoffHazardStreak >= 3 {
                    let distHint = spatialHazard.dropoffDistanceMeters.map { String(format: "%.1f米", $0) } ?? ""
                    collisionAlertText = "⚠️ 前方\(distHint)下台阶/坑沟（落差\(Int(spatialHazard.dropoffDropMeters * 100))cm）"
                    radarEngine.triggerCollisionWarning()
                    if safetyActive && now.timeIntervalSince(lastDropoffAlertTime) >= 4.0 {
                        lastDropoffAlertTime = now
                        let msg = "前方\(distHint)下台阶或有坑沟，停步！"
                        lastSpokenAnnouncementForFeedback = msg
                        speechEngine.speak(msg, interrupt: true)
                        let snap = ScanDebugLogger.shared.saveAnnotatedSnapshot(pixelBuffer: packet.pixelBuffer, boxes: [], tag: "hazard_dropoff")
                        ScanDebugLogger.shared.logEvent(type: "hazard_dropoff", details: [
                            "dropM": Double(spatialHazard.dropoffDropMeters),
                            "distM": spatialHazard.dropoffDistanceMeters.map { Double($0) } ?? -1,
                            "pitchDeg": Double(packet.pitchDegrees),
                            "imageFile": snap
                        ])
                    }
                }
            } else {
                dropoffHazardStreak = 0
                if spatialHazard.downhillSlopeDetected {
                    downhillSlopeStreak += 1
                    if downhillSlopeStreak >= 4 && safetyActive && now.timeIntervalSince(lastDownhillAlertTime) >= 22.0 && !speechEngine.isSpeaking {
                        lastDownhillAlertTime = now
                        let msg = "前方下坡"
                        assistantMessage = "↘️ \(msg)"
                        lastSpokenAnnouncementForFeedback = msg
                        speechEngine.speak(msg, interrupt: false)
                    }
                } else {
                    downhillSlopeStreak = 0
                }
            }

            if let ohDist = spatialHazard.overheadMeters {
                overheadHazardStreak += 1
                if overheadHazardStreak >= 3 {
                    collisionAlertText = String(format: "⚠️ 上方 %.1f 米悬空防碰头", ohDist)
                    radarEngine.triggerCollisionWarning()
                    if safetyActive && now.timeIntervalSince(lastOverheadAlertTime) >= 4.5 {
                        lastOverheadAlertTime = now
                        let msg = "小心上方碰头！"
                        lastSpokenAnnouncementForFeedback = msg
                        speechEngine.speak(msg, interrupt: true)
                    }
                }
            } else {
                overheadHazardStreak = 0
            }
        } else if collisionAlertText != nil {
            collisionAlertText = nil
        }

        // P0-5：暗光手指遮挡 + 白天近距贴物遮挡双检测（< 0.28m 且低纹理方差）
        let isDarkBlocked = (packet.meanLuma < 20 && packet.lumaVariance < 16)
        let isDaylightCloseBlocked = (packet.lumaVariance < 14 && (zones.centerMeters ?? 9.0) < 0.28)
        if isDarkBlocked || isDaylightCloseBlocked {
            occludedFrameStreak += 1
            if occludedFrameStreak >= 5 {
                cameraCoachHint = "⚠️ 镜头被遮挡"
                announceCoachIfReady("镜头被遮挡了。")
            }
        } else {
            occludedFrameStreak = 0
            if cameraCoachHint?.contains("遮挡") == true || cameraCoachHint?.contains("手指") == true { cameraCoachHint = nil }
        }

        if isAutoTorchEnabled {
            if packet.meanLuma < 26 && occludedFrameStreak < 4 {
                darkFrameStreak += 1
                brightFrameStreak = 0
                if darkFrameStreak >= 5 && !cameraEngine.isTorchOn {
                    cameraEngine.setTorch(enabled: true, level: 0.35)
                    isTorchActive = true
                }
            } else if packet.meanLuma > 135 {
                brightFrameStreak += 1
                darkFrameStreak = 0
                if brightFrameStreak >= 12 && cameraEngine.isTorchOn {
                    cameraEngine.setTorch(enabled: false)
                    isTorchActive = false
                }
            }
        }
    }

    private func announceCoachIfReady(_ text: String) {
        let now = Date()
        guard !isListening, !speechEngine.isSpeaking, now.timeIntervalSince(lastCoachSpeechTime) >= 8.0 else {
            return
        }
        lastCoachSpeechTime = now
        speechEngine.speak(text, interrupt: false, minRepeatInterval: 8.0)
    }

    // MARK: - 固定系统语音指令路由

    private func handleIntent(_ intent: VoiceIntent) {
        switch intent {
        case .stopAll:
            stopAll()

        case .recordFieldFeedback(let note):
            recordFieldFeedbackNote(note)

        case .confirmReadPendingNotice:
            if !pendingLongNoticeOCR.isEmpty && Date().timeIntervalSince(pendingLongNoticeTime) <= 25.0 {
                let fullText = pendingLongNoticeOCR.joined(separator: "，")
                pendingLongNoticeOCR = []
                assistantMessage = "📋 告示全文：\(fullText)"
                lastSpokenAnnouncementForFeedback = fullText
                speechEngine.speak("告示写着：\(fullText)", interrupt: true)
            } else {
                speechEngine.speak("刚才没有待念的告示牌，你可以对准文字点精细识物。", interrupt: true)
            }

        case .rejectCurrentTarget:
            rejectCurrentLockedTarget()

        case .startOutdoorCruise:
            if !isOutdoorCruiseEnabled {
                toggleOutdoorCruise()
            } else {
                speechEngine.speak("实时巡航已在运行。", interrupt: true)
            }

        case .clarifySearchTarget:
            let msg = "你想找什么物品？比如鞋子、水杯、灯开关、插座或垃圾桶。"
            assistantMessage = "❓ \(msg)"
            speechEngine.speak(msg, interrupt: true)

        case .startSceneMapping:
            if !isSceneMappingEnabled {
                toggleSceneMapping()
            }

        case .rescanSceneMapping:
            rescanSceneFromScratch()

        case .saveSpatialMap:
            saveSpatialRoomMap(announce: true)

        case .listSpatialCatalog:
            announceSpatialCatalog()

        case .setScanTier(let tier):
            setScanTier(tier, announce: true)

        case .setTorch(let enabled):
            cameraEngine.setTorch(enabled: enabled, level: 0.45)
            isTorchActive = cameraEngine.isTorchOn
            if !enabled { darkFrameStreak = 0 }
            let msg = enabled ? "已开灯。" : "已关灯。"
            assistantMessage = msg
            speechEngine.speak(msg, interrupt: true)

        case .startLiveNarration:
            if !isSceneChangeNarrationEnabled {
                toggleSceneChangeNarration()
            }

        case .readContent(let subject):
            runCloseUpDetailInspect(subject: subject)

        case .findObject(let targetName):
            guard (useOWLv2FastDetector && isOWLv2Ready && owlv2Detector.supports(target: targetName)) || ensureAnyVLMReadyOrPrompt() else { return }
            let wasMapping = isSceneMappingEnabled
            if wasMapping {
                isSceneMappingEnabled = false
                saveSpatialRoomMap(announce: false)
            }
            clearVisualLock()
            if show3DMesh {
                show3DMesh = false
                cameraEngine.setMeshReconstruction(enabled: false)
            }
            activeSearchTarget = targetName
            guidedAnchorObject = nil
            guidedCaptionCardID = nil
            guidedVoxelNodeID = nil
            guidedCaptionZone = "正前"
            guidedTargetPitchDegrees = nil
            anchorGuidanceBanner = nil
            guidedAnchorFacingMissCount = 0
            triedCaptionCardIDsForCurrentSearch.removeAll()
            triedVoxelIDsForCurrentSearch.removeAll()
            rejectedWorldPositionsForCurrentSearch.removeAll()
            hasAnnouncedLock = false
            stableHorizontalZone = .center
            lastVoiceSpokenDist = nil
            lastVoiceSpokenZone = nil
            lastTargetWorldPos = nil
            lastTargetSeenTime = .distantPast
            lastHDScanForward = nil
            lastSearchMissRemindTime = Date()
            isSceneChangeNarrationEnabled = false
            radarEngine.playSwitchCue()

            // 【盲人零误导铁律：纯实时视觉寻物优先，彻底禁用历史/跨房间 ARKit 锚点瞎指路！】
            // 现在 OWL-v2 已达 4+ FPS，完全无需预先扫描建图或依赖历史空间数据；
            // ARKit + LiDAR 仅在当前镜头亲眼锁定目标后负责“瞬时精准测距、60FPS 防抖追踪与 12 秒内走过提醒”！
            assistantMessage = "🔍 实时镜头寻找「\(targetName)」中（4FPS 眼见为实，已禁用跨房历史锚点）..."
            speechEngine.speak("开始寻找\(targetName)，请缓慢转动。", interrupt: true)
            startLiveLoop()

        case .recallMemory(let targetName):
            stopLiveLoop()
            guard let packet = latestPacket else {
                speechEngine.speak("摄像头还没准备好。", interrupt: true)
                return
            }

            // 第一层秒查（0.1ms）：先查「空间文字记忆卡」，再查 3D 物体锚点
            if let textHit = spatialMemory.searchCaptionCards(for: targetName, currentTransform: packet.cameraTransform) {
                radarEngine.playLockChime()
                assistantMessage = "📝 空间文字记忆命中：\(textHit.guidance)"
                speechEngine.speak(textHit.guidance, interrupt: true)
                return
            }
            if let hit = spatialMemory.recallRecordedObject(named: targetName, currentTransform: packet.cameraTransform) {
                radarEngine.playLockChime()
                assistantMessage = "🧠 空间记忆命中：\(hit.guidance)"
                speechEngine.speak(hit.guidance, interrupt: true)
                return
            }

            // 第二层：翻查最近 20 分钟保存的历史关键帧画面，用 Qwen3-VL-2B 回溯确认有没有出现过该物品！
            let frames = spatialMemory.candidateKeyframesForRecall(maxCount: 8)
            guard !frames.isEmpty else {
                let msg = "最近二十分钟还没有记录到足够的画面，你可以说“找\(targetName)”让我现在帮你找。"
                assistantMessage = msg
                speechEngine.speak(msg, interrupt: true)
                return
            }
            guard ensureAnyVLMReadyOrPrompt() else { return }

            assistantMessage = "🕰️ 正在翻查最近 20 分钟的 \(frames.count) 个历史视角，寻找「\(targetName)」..."
            speechEngine.speak("正在查最近二十分钟的画面记忆，请稍等。", interrupt: true)

            Task {
                for _ in 0..<25 {
                    if !self.isAnsweringScene { break }
                    try? await Task.sleep(nanoseconds: 100_000_000)
                }
                self.isAnsweringScene = true
                defer { self.isAnsweringScene = false }

                let curTransform = self.latestPacket?.cameraTransform ?? packet.cameraTransform
                for (idx, kf) in frames.enumerated() {
                    if self.isListening { return }
                    let secAgo = max(1, Int(Date().timeIntervalSince(kf.timestamp)))
                    self.assistantMessage = "🕰️ 正在回溯第 \(idx + 1)/\(frames.count) 个记忆视角（\(secAgo)秒前）..."
                    let seen = await self.mlxQA.checkTargetInHistoricalJPEG(target: targetName, jpegData: kf.jpegData)
                    if seen {
                        let guidance = SpatialMemoryBuffer.formatTurnBackGuidance(
                            from: curTransform,
                            to: kf.cameraTransform,
                            secondsAgo: secAgo,
                            targetName: targetName
                        )
                        // 顺便写入 3D 物体记忆锚点，方便开启 AR 锚点视图直接看见它！
                        let kfPos = SIMD3<Float>(kf.cameraTransform.columns.3.x, kf.cameraTransform.columns.3.y, kf.cameraTransform.columns.3.z)
                        let kfFwd = simd_normalize(-SIMD3<Float>(kf.cameraTransform.columns.2.x, kf.cameraTransform.columns.2.y, kf.cameraTransform.columns.2.z))
                        self.spatialMemory.recordObject(name: targetName, detailLabel: targetName, worldPosition: kfPos + kfFwd * 1.2)
                        self.syncMemoryHUD()

                        self.radarEngine.playLockChime()
                        self.assistantMessage = "🎯 记忆回溯找到：\(guidance)"
                        self.speechEngine.speak(guidance, interrupt: true)
                        return
                    }
                }

                let notFound = "最近二十分钟的画面记忆里没有看到\(targetName)。"
                self.assistantMessage = "🕰️ \(notFound)"
                self.speechEngine.speak(notFound, interrupt: true)
            }

        case .lookAt(let question):
            let qNorm = question.trimmingCharacters(in: .whitespacesAndNewlines)
            if ["全景导览", "看前面", "看前方", "前面有什么", "前方有什么", "周围有什么", "看看周围"].contains(where: { qNorm.contains($0) }) {
                runPanoramicGuide()
                return
            }
            if ["精细识物", "精细识别", "仔细看", "详细看", "是什么遥控器", "什么遥控器", "是什么杯子", "什么杯子"].contains(where: { qNorm.contains($0) }) {
                runCloseUpDetailInspect(subject: qNorm)
                return
            }
            stopLiveLoop()
            guard ensureAnyVLMReadyOrPrompt() else { return }
            Task {
                for _ in 0..<30 {
                    if !self.isAnsweringScene { break }
                    try? await Task.sleep(nanoseconds: 100_000_000)
                }
                guard let packet = self.latestPacket else {
                    self.speechEngine.speak("摄像头还没准备好。", interrupt: true)
                    return
                }
                // 关键修复：所有户外/室内看图提问自动先跑 ~50ms 苹果原生 1440px OCR，并按需启用 2B 强模型！
                let detectedOCR = await self.ocrEngine.recognizeText(in: packet.pixelBuffer)
                await self.runVLMOnce(
                    question: question,
                    searchTarget: nil,
                    ocrLines: detectedOCR,
                    packet: packet,
                    isBackgroundLoop: false,
                    inspectMode: .voiceQuestion,
                    forceStrongModel: self.useStrong2BForInspection
                )
            }
        }
    }

    private func ensureAnyVLMReadyOrPrompt() -> Bool {
        if hasAnyModelReady { return true }
        let order: [SceneQAModelKind] = (useStrong2BForInspection && useOWLv2FastDetector)
            ? [.mlxLFM3VL2B, .mlxQwen3VL2B, .mlxQwen35_08B, .mlxFastVLM05B, .mlxQwen25VL3B]
            : [.mlxQwen35_08B, .mlxLFM3VL2B, .mlxQwen3VL2B, .mlxFastVLM05B, .mlxQwen25VL3B]
        if let anyCached = order.first(where: {
            if case .cachedOnDisk = vlmState(for: $0) { return true }
            return false
        }) {
            downloadAndLoadVLM(anyCached)
            assistantMessage = "正在加载 \(anyCached.shortTitle)，请稍等 3 秒..."
            speechEngine.speak("正在加载模型，请稍等。", interrupt: true)
            return false
        }
        assistantMessage = "请先点右上角芯片图标下载本地视觉模型。"
        speechEngine.speak("请先下载本地模型。", interrupt: true)
        isShowingModelManager = true
        return false
    }

    private func runVLMOnce(
        question: String,
        searchTarget: String?,
        ocrLines: [String],
        packet: CameraFramePacket,
        isBackgroundLoop: Bool,
        inspectMode: SceneInspectMode = .voiceQuestion,
        forceStrongModel: Bool = false
    ) async {
        guard !isAnsweringScene else { return }
        isAnsweringScene = true
        defer { isAnsweringScene = false }

        var chosenStrongKind: SceneQAModelKind? = nil
        if forceStrongModel && !isBackgroundLoop,
           let targetStrong = mlxQA.preferredStrongModelOnDisk(preferred: selectedQAModel) {
            if !mlxQA.isLoaded(targetStrong) {
                assistantMessage = "💎 正在切换 \(targetStrong.shortTitle) 强模型精判..."
            }
            if await mlxQA.ensureModelLoaded(targetStrong) {
                chosenStrongKind = targetStrong
                selectedQAModel = targetStrong
                mlxQA.selectedModel = targetStrong
            }
        }

        if !isBackgroundLoop {
            switch inspectMode {
            case .panoramicGuide(let env):
                assistantMessage = "🧭 全景导览（\(env.shortTitle) · \((chosenStrongKind ?? selectedQAModel).shortTitle)）识别中..."
            case .eventCruise(let env):
                assistantMessage = "🚶 实时巡航（\(env.shortTitle)）筛查中..."
            case .signboardRead:
                assistantMessage = "🪧 指示牌完整读图中..."
            case .closeUpDetail:
                assistantMessage = "🔍 精细识物（\((chosenStrongKind ?? selectedQAModel).shortTitle)）识别中..."
            case .voiceQuestion:
                assistantMessage = "🧠 正在精准识别..."
            }
        }

        let context = SceneQAContext(
            question: question,
            searchTarget: searchTarget,
            currentFrame: packet.pixelBuffer,
            zoneDepth: zoneDepth,
            ocrLines: ocrLines,
            scanTier: scanTier,
            inspectMode: inspectMode
        )

        var firstClause = true
        let handleClause: (String) -> Void = { [weak self] rawClause in
            guard let self = self, !self.isListening else { return }
            if isBackgroundLoop && !self.isSceneChangeNarrationEnabled && self.activeSearchTarget == nil { return }
            if rawClause.contains("[居家/酒店]") || rawClause.contains("[室内房间]") { self.detectedEnvironmentBadge = "居家/酒店" }
            else if rawClause.contains("[交通/客舱]") || rawClause.contains("[交通枢纽]") { self.detectedEnvironmentBadge = "交通/客舱" }
            else if rawClause.contains("[写字楼/图书馆]") || rawClause.contains("[建筑内部]") { self.detectedEnvironmentBadge = "写字楼/图书馆" }
            else if rawClause.contains("[商场/超市/餐厅]") || rawClause.contains("[商场购物]") { self.detectedEnvironmentBadge = "商场/超市/餐厅" }
            else if rawClause.contains("[医院/银行]") { self.detectedEnvironmentBadge = "医院/银行" }
            else if rawClause.contains("[车库/电梯/通道]") { self.detectedEnvironmentBadge = "车库/电梯/通道" }
            else if rawClause.contains("[室外道路]") || rawClause.contains("[室外户外]") { self.detectedEnvironmentBadge = "室外道路" }

            // P0-1：绝不把 [室外道路]/[商场/超市/餐厅] 这类内部场景标签念给用户听，只剥离后播报正文！
            let spoken = rawClause
                .replacingOccurrences(of: #"\[[^\]]{1,18}\]"#, with: "", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let norm = Self.normalizeText(spoken)
            guard !norm.isEmpty else { return }
            if isBackgroundLoop,
               norm == self.lastSpokenContentNorm,
               Date().timeIntervalSince(self.lastSpokenContentTime) < 6.0 {
                return
            }
            self.lastSpokenContentNorm = norm
            self.lastSpokenContentTime = Date()
            self.lastSpokenAnnouncementForFeedback = spoken
            self.speechEngine.speak(spoken, interrupt: firstClause)
            firstClause = false
        }

        let answer: String
        if let strongKind = chosenStrongKind {
            answer = await mlxQA.answerWithModel(
                strongKind,
                context: context,
                onStreamText: { [weak self] partial in
                    self?.assistantMessage = partial
                },
                onSentenceReady: handleClause
            )
        } else {
            let provider: SceneQAProvider = (cloudQA.isAvailable && !hasAnyModelReady) ? cloudQA : mlxQA
            answer = await provider.answer(
                context: context,
                onStreamText: { [weak self] partial in
                    self?.assistantMessage = partial
                },
                onSentenceReady: handleClause
            )
        }

        assistantMessage = answer
        // 把单次识图/问答的摘要同步记到 2 分钟时空缓存，并写入 DebugLogs 以便随时拉取户外实测数据与截帧复盘！
        let cleanForMem = answer.replacingOccurrences(of: #"^🧠\[[^\]]+\]\s*"#, with: "", options: .regularExpression)
        if cleanForMem.contains("[居家/酒店]") || cleanForMem.contains("[室内房间]") { detectedEnvironmentBadge = "居家/酒店" }
        else if cleanForMem.contains("[交通/客舱]") || cleanForMem.contains("[交通枢纽]") { detectedEnvironmentBadge = "交通/客舱" }
        else if cleanForMem.contains("[写字楼/图书馆]") || cleanForMem.contains("[建筑内部]") { detectedEnvironmentBadge = "写字楼/图书馆" }
        else if cleanForMem.contains("[商场/超市/餐厅]") || cleanForMem.contains("[商场购物]") { detectedEnvironmentBadge = "商场/超市/餐厅" }
        else if cleanForMem.contains("[医院/银行]") { detectedEnvironmentBadge = "医院/银行" }
        else if cleanForMem.contains("[车库/电梯/通道]") { detectedEnvironmentBadge = "车库/电梯/通道" }
        else if cleanForMem.contains("[室外道路]") || cleanForMem.contains("[室外户外]") { detectedEnvironmentBadge = "室外道路" }
        spatialMemory.attachSummaryToLatestKeyframe(cleanForMem)

        let modeTag: String = {
            switch inspectMode {
            case .panoramicGuide(let env): return "panoramic_\(env.rawValue)"
            case .eventCruise(let env): return "cruise_\(env.rawValue)"
            case .signboardRead: return "signboard_read"
            case .closeUpDetail: return "closeup_detail"
            case .voiceQuestion: return "voice_qa"
            }
        }()

        if !isBackgroundLoop || !ocrLines.isEmpty {
            let qaImg = ScanDebugLogger.shared.saveAnnotatedSnapshot(
                pixelBuffer: packet.pixelBuffer,
                boxes: [],
                tag: isBackgroundLoop ? "scene_auto" : modeTag
            )
            ScanDebugLogger.shared.logEvent(type: "scene_qa_result", details: [
                "mode": modeTag,
                "detectedEnv": detectedEnvironmentBadge ?? preferredSceneEnvironment.rawValue,
                "modelUsed": (chosenStrongKind ?? mlxQA.activeInferenceModel ?? selectedQAModel).shortTitle,
                "question": question,
                "ocrLines": Array(ocrLines.prefix(15)),
                "answer": cleanForMem,
                "centerDistM": zoneDepth.centerMeters.map { Double($0) } ?? -1,
                "leftDistM": zoneDepth.leftMeters.map { Double($0) } ?? -1,
                "rightDistM": zoneDepth.rightMeters.map { Double($0) } ?? -1,
                "isBackgroundLoop": isBackgroundLoop,
                "imageFile": qaImg
            ])
        }
        syncMemoryHUD()

        if firstClause && !isListening {
            let cleanBody = cleanForMem
                .replacingOccurrences(of: "[", with: "")
                .replacingOccurrences(of: "]", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let norm = Self.normalizeText(cleanBody)
            if !norm.isEmpty && (!isBackgroundLoop || norm != lastSpokenContentNorm || Date().timeIntervalSince(lastSpokenContentTime) >= 6.0) {
                lastSpokenContentNorm = norm
                lastSpokenContentTime = Date()
                speechEngine.speak(cleanBody, interrupt: true)
            }
        }
    }

    private func updateAngularVelocity(from packet: CameraFramePacket) {
        let now = CFAbsoluteTimeGetCurrent()
        let fwd = Self.forwardVector(from: packet.cameraTransform)
        if let prev = lastDynamicForward, lastDynamicTime > 0 {
            let dt = Float(now - lastDynamicTime)
            if dt >= 0.08 {
                let deg = Self.angleDegrees(between: prev, and: fwd)
                let instantSpeed = deg / dt
                currentAngularSpeedDegPerSec = currentAngularSpeedDegPerSec * 0.55 + instantSpeed * 0.45
                lastDynamicForward = fwd
                lastDynamicTime = now
            }
        } else {
            lastDynamicForward = fwd
            lastDynamicTime = now
        }
    }

    private static func forwardVector(from transform: simd_float4x4) -> SIMD3<Float> {
        simd_normalize(-SIMD3<Float>(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z))
    }

    private static func angleDegrees(between a: SIMD3<Float>, and b: SIMD3<Float>) -> Float {
        let dotVal = max(-1.0, min(1.0, simd_dot(a, b)))
        return acos(dotVal) * (180.0 / .pi)
    }

    private static func normalizeText(_ text: String) -> String {
        let strip = CharacterSet.punctuationCharacters.union(.whitespacesAndNewlines)
        return String(text.unicodeScalars.filter { !strip.contains($0) })
    }
}
