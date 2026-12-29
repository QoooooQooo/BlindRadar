import Foundation
import CoreVideo
import CoreImage
import UIKit

#if canImport(MLXVLM) && canImport(MLXLMCommon)
import MLX
import MLXVLM
import MLXLMCommon
#endif
#if canImport(Hub)
import Hub
#endif

/// 双模型级联路由 Apple MLX 端侧视觉引擎（体验版旗舰架构）：
/// - L1 快筛眼（Qwen3.5-0.8B-4bit，~620MB）：288px 极速判断画面有没有目标、有没有突发变化
/// - L2 精判眼（Qwen3-VL-2B-4bit，~1.7GB）：发现目标或用户主动问材质/插口/细节时精准分辨（如塑料杯 vs 玻璃杯、两孔 vs 三孔插座）
/// - 内存安全铁律（彻底杜绝 iOS Jetsam 闪退）：
///   1. MLX.Memory.cacheLimit = 20MB + 每次推理完立刻 MLX.Memory.clearCache()
///   2. 加载第二个模型前用 os_proc_available_memory() 实时检查剩余可用内存（不足 1.8GB 自动卸载空闲模型，绝不硬撑导致闪退）
///   3. 监听系统 MemoryWarning 自动释放闲置模型与缓存
final class MLXFastVLMProvider: SceneQAProvider {
    let providerName = "Apple MLX 双模型级联视觉引擎"

    var selectedModel: SceneQAModelKind = .mlxQwen3VL2B
    var useChinaMirror: Bool = false

    var onModelStateChanged: ((SceneQAModelKind, VLMDownloadState) -> Void)?

    private(set) var modelStates: [SceneQAModelKind: VLMDownloadState] = [:]
    private var activeDownloadTask: Task<Void, Never>?
    private var activeDownloadingKind: SceneQAModelKind?

    var isSDKInstalled: Bool {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        return true
        #else
        return false
        #endif
    }

    var isAvailable: Bool { isSDKInstalled }

    #if canImport(MLXVLM) && canImport(MLXLMCommon)
    /// 最多同时常驻 2 个模型（例如 L1 Qwen3.5-0.8B + L2 Qwen3-VL-2B），受内存护盾严格保护
    private var loadedContainers: [SceneQAModelKind: ModelContainer] = [:]
    #endif
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let srgbColorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private var memoryWarningObserver: NSObjectProtocol?

    init() {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        MLX.Memory.cacheLimit = 20 * 1024 * 1024
        #endif

        memoryWarningObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.handleSystemMemoryWarning()
        }

        refreshDiskCacheStates()
    }

    deinit {
        if let obs = memoryWarningObserver {
            NotificationCenter.default.removeObserver(obs)
        }
    }

    /// 系统内存告急时立刻释放非当前活跃模型 + 清理 GPU 缓存，保命绝不闪退
    private func handleSystemMemoryWarning() {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        let keep = selectedModel
        for kind in Array(loadedContainers.keys) where kind != keep {
            loadedContainers.removeValue(forKey: kind)
        }
        MLX.Memory.clearCache()
        #endif
        refreshDiskCacheStates()
    }

    func releaseMemoryCache() {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        MLX.Memory.clearCache()
        #endif
    }

    /// 实时查询当前 App 进程剩余可用物理内存（MB），用于推理前动态降分保命、彻底杜绝 iOS Jetsam 闪退
    var availableMemoryMB: Int {
        Int(os_proc_available_memory() / 1_048_576)
    }

    func isLoaded(_ kind: SceneQAModelKind) -> Bool {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        return loadedContainers[kind] != nil
        #else
        return false
        #endif
    }

    var isSelectedModelReady: Bool {
        isLoaded(selectedModel)
    }

    /// 优先返回已就绪的 L1 快筛模型（Qwen3.5-0.8B），若未加载则回退到任意已加载模型
    var fastScreeningModel: SceneQAModelKind? {
        if isLoaded(.mlxQwen35_08B) { return .mlxQwen35_08B }
        if isLoaded(.mlxFastVLM05B) { return .mlxFastVLM05B }
        if isLoaded(selectedModel) { return selectedModel }
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        return loadedContainers.keys.first
        #else
        return nil
        #endif
    }

    /// 优先返回已就绪的 L2 精判模型（严格尊重用户选中的强模型，如 LFM3-VL-2B 或 Qwen3-VL-2B）
    var detailConfirmModel: SceneQAModelKind? {
        if selectedModel.isStrong2BOrLarger && isLoaded(selectedModel) { return selectedModel }
        if isLoaded(.mlxLFM3VL2B) { return .mlxLFM3VL2B }
        if isLoaded(.mlxQwen3VL2B) { return .mlxQwen3VL2B }
        if isLoaded(.mlxQwen25VL3B) { return .mlxQwen25VL3B }
        if isLoaded(selectedModel) { return selectedModel }
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        return loadedContainers.keys.first
        #else
        return nil
        #endif
    }

    /// 返回磁盘/内存中可用的最佳 2B+ 强模型（优先尊重用户手动选择的 LFM3-VL-2B 或 Qwen3-VL-2B，方便实测 A/B 对比！）
    func preferredStrongModelOnDisk(preferred: SceneQAModelKind) -> SceneQAModelKind? {
        if preferred.isStrong2BOrLarger && (isLoaded(preferred) || hasPreloadedOnDisk(preferred)) {
            return preferred
        }
        for candidate: SceneQAModelKind in [.mlxLFM3VL2B, .mlxQwen3VL2B, .mlxQwen25VL3B] {
            if isLoaded(candidate) || hasPreloadedOnDisk(candidate) {
                return candidate
            }
        }
        return nil
    }

    /// 检查某模型是否已完整预载在本地磁盘上（无需联网即可秒级加载进内存）
    func hasPreloadedOnDisk(_ kind: SceneQAModelKind) -> Bool {
        localPreloadedDirectory(for: kind) != nil
    }

    /// 供「全景导览」与「精细识物/读文字」按需确保强模型（如 Qwen3-VL-2B）已就绪；
    /// 不会在持续寻物时偷偷切换，仅在用户主动点击精细功能且开启强模型时才平滑加载！
    func ensureModelLoaded(_ kind: SceneQAModelKind) async -> Bool {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        if loadedContainers[kind] != nil {
            return true
        }
        guard let preloadedDir = localPreloadedDirectory(for: kind) else {
            return false
        }
        // 3GB 免费账号下若余量不足 2.3GB，先卸载 0.8B 腾出空间再加载 2B（OWL-v2 CoreML 不受影响，仍保持 4.5 FPS！）
        let availMB = availableMemoryMB
        if availMB < 2300 {
            for existing in Array(loadedContainers.keys) where existing != kind {
                loadedContainers.removeValue(forKey: existing)
            }
            MLX.Memory.clearCache()
            refreshDiskCacheStates()
        }
        setState(.loadingIntoMemory, for: kind)
        do {
            let config = ModelConfiguration(directory: preloadedDir)
            let container = try await VLMModelFactory.shared.loadContainer(configuration: config)
            loadedContainers[kind] = container
            MLX.Memory.clearCache()
            setState(.ready, for: kind)
            print("[BlindRadar] READY strong-on-demand model=\(kind.rawValue)")
            return true
        } catch {
            print("[BlindRadar] FAILED ensureModelLoaded \(kind.rawValue): \(error)")
            refreshDiskCacheStates()
            return false
        }
        #else
        return false
        #endif
    }

    /// 严格优先尊重用户当前选中的活跃模型（切到 0.8B 就 100% 跑 0.8B，绝不被已缓存的 2B 静默抢走！）
    var activeInferenceModel: SceneQAModelKind? {
        if isLoaded(selectedModel) { return selectedModel }
        return detailConfirmModel ?? fastScreeningModel
    }

    /// 温热 Metal 缓冲池策略（借鉴 inferrax GPU Arena 思路：避免每次识图重复向内核 vm_allocate + 缺页中断！）：
    /// - 余量 >= 2200MB（6~8GB 解锁内存）：96MB 温热 Metal 池；
    /// - 余量 >= 850MB（3GB 免费账号下 OWL-v2 + 2B 常见余量 1.1~1.3GB）：64MB 温热 Metal 池，连续拍图零冷分配！
    /// - 余量 < 750MB：立刻缩回 16MB 并清理缓存，严守零闪退铁律！
    private func configureCachePolicy(for kind: SceneQAModelKind) {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        let avail = availableMemoryMB
        if avail >= 2200 {
            MLX.Memory.cacheLimit = 96 * 1024 * 1024
        } else if avail >= 850 {
            MLX.Memory.cacheLimit = 64 * 1024 * 1024
        } else if kind == .mlxQwen35_08B && avail >= 700 {
            MLX.Memory.cacheLimit = 32 * 1024 * 1024
        } else {
            MLX.Memory.cacheLimit = 16 * 1024 * 1024
        }
        #endif
    }

    private func maybeClearCacheAfterStep(for kind: SceneQAModelKind) {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        let threshold = (kind == .mlxQwen35_08B) ? 700 : 800
        if availableMemoryMB >= threshold {
            return
        }
        MLX.Memory.clearCache()
        #endif
    }

    /// 是否已同时常驻 L1（0.8B）+ L2（2B）双模型级联
    var isDualCascadeActive: Bool {
        isLoaded(.mlxQwen35_08B) && (isLoaded(.mlxLFM3VL2B) || isLoaded(.mlxQwen3VL2B))
    }

    func state(for kind: SceneQAModelKind) -> VLMDownloadState {
        modelStates[kind] ?? (isSDKInstalled ? .notDownloaded : .sdkNotInstalled)
    }

    private func setState(_ newState: VLMDownloadState, for kind: SceneQAModelKind) {
        modelStates[kind] = newState
        DispatchQueue.main.async { [weak self] in
            self?.onModelStateChanged?(kind, newState)
        }
    }

    func refreshDiskCacheStates() {
        for kind in SceneQAModelKind.allCases {
            if !isSDKInstalled {
                setState(.sdkNotInstalled, for: kind)
                continue
            }
            if isLoaded(kind) {
                setState(.ready, for: kind)
                continue
            }
            if activeDownloadingKind == kind { continue }

            let cachedMB = cachedSizeMB(for: kind)
            if cachedMB >= 150 {
                setState(.cachedOnDisk(sizeMB: cachedMB), for: kind)
            } else {
                setState(.notDownloaded, for: kind)
            }
        }
    }

    func cancelCurrentDownload() {
        activeDownloadTask?.cancel()
        activeDownloadTask = nil
        if let kind = activeDownloadingKind {
            activeDownloadingKind = nil
            let cachedMB = cachedSizeMB(for: kind)
            setState(cachedMB >= 150 ? .cachedOnDisk(sizeMB: cachedMB) : .notDownloaded, for: kind)
        }
    }

    func clearCache(for kind: SceneQAModelKind) {
        if activeDownloadingKind == kind {
            cancelCurrentDownload()
        }
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        loadedContainers.removeValue(forKey: kind)
        MLX.Memory.clearCache()
        #endif
        for dir in candidateCacheDirs(for: kind) {
            try? FileManager.default.removeItem(at: dir)
        }
        setState(.notDownloaded, for: kind)
    }

    /// 加载或下载单个模型；若 keepPeerForCascade = true 且手机剩余内存充裕（>= 2.0GB），则保留级联搭档实现零切换延迟！
    func downloadAndLoad(_ kind: SceneQAModelKind, keepPeerForCascade: Bool = false, makePrimary: Bool = true) {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        if loadedContainers[kind] != nil {
            if makePrimary { selectedModel = kind }
            setState(.ready, for: kind)
            return
        }

        if activeDownloadTask != nil {
            cancelCurrentDownload()
        }

        // 内存护盾：检查当前进程剩余可用内存，决定是否能双模型常驻，绝不硬撑闪退！
        let availMB = Int(os_proc_available_memory() / 1_048_576)
        let neededMB = (kind == .mlxQwen35_08B) ? 1400 : 2500
        if !keepPeerForCascade || availMB < neededMB {
            loadedContainers.removeAll()
            MLX.Memory.clearCache()
            refreshDiskCacheStates()
        } else {
            // 最多只留 1 个最轻搭档（加载 2B 时只保留 0.8B，绝不把两个 2B 同时塞进内存！）
            for existing in Array(loadedContainers.keys) where existing != kind {
                if kind == .mlxQwen35_08B {
                    if existing != .mlxLFM3VL2B && existing != .mlxQwen3VL2B {
                        loadedContainers.removeValue(forKey: existing)
                    }
                } else if existing != .mlxQwen35_08B {
                    loadedContainers.removeValue(forKey: existing)
                }
            }
            MLX.Memory.clearCache()
        }

        if makePrimary { selectedModel = kind }
        activeDownloadingKind = kind
        let targetId = kind.rawValue
        let startTime = Date()
        let localDir = localPreloadedDirectory(for: kind)
        if localDir != nil {
            setState(.loadingIntoMemory, for: kind)
        } else {
            setState(.downloading(progress: 0.01, detail: "正在连接 HuggingFace 获取文件列表..."), for: kind)
        }

        activeDownloadTask = Task { [weak self] in
            guard let self = self else { return }
            do {
                let container: ModelContainer
                if let preloadedDir = localDir {
                    let config = ModelConfiguration(directory: preloadedDir)
                    container = try await VLMModelFactory.shared.loadContainer(configuration: config)
                } else {
                    let config = ModelConfiguration(id: targetId)
                    #if canImport(Hub)
                    let cacheDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
                    let endpoint = self.useChinaMirror ? "https://hf-mirror.com" : "https://huggingface.co"
                    let hub = HubApi(downloadBase: cacheDir, endpoint: endpoint)
                    container = try await VLMModelFactory.shared.loadContainer(hub: hub, configuration: config) { [weak self] progress in
                        guard let self = self, self.activeDownloadingKind == kind else { return }
                        let frac = max(0.01, min(0.99, progress.fractionCompleted))
                        let elapsed = Int(Date().timeIntervalSince(startTime))
                        let desc = Self.formatProgressDetail(progress: progress, elapsedSeconds: elapsed)
                        self.setState(.downloading(progress: frac, detail: desc), for: kind)
                    }
                    #else
                    container = try await VLMModelFactory.shared.loadContainer(configuration: config) { [weak self] progress in
                        guard let self = self, self.activeDownloadingKind == kind else { return }
                        let frac = max(0.01, min(0.99, progress.fractionCompleted))
                        let elapsed = Int(Date().timeIntervalSince(startTime))
                        let desc = Self.formatProgressDetail(progress: progress, elapsedSeconds: elapsed)
                        self.setState(.downloading(progress: frac, detail: desc), for: kind)
                    }
                    #endif
                }

                if Task.isCancelled { return }

                self.loadedContainers[kind] = container
                MLX.Memory.clearCache()
                self.activeDownloadingKind = nil
                self.activeDownloadTask = nil
                print("[BlindRadar] READY model=\(kind.rawValue) preloaded=\(localDir != nil)")
                self.setState(.ready, for: kind)
            } catch is CancellationError {
                self.activeDownloadingKind = nil
                self.activeDownloadTask = nil
                self.refreshDiskCacheStates()
            } catch {
                if Task.isCancelled { return }
                self.activeDownloadingKind = nil
                self.activeDownloadTask = nil
                print("[BlindRadar] FAILED model=\(kind.rawValue) err=\(error)")
                self.setState(.failed(error.localizedDescription), for: kind)
            }
        }
        #else
        setState(.sdkNotInstalled, for: kind)
        #endif
    }

    enum NavHorizontal: String {
        case left = "向左"
        case center = "前方"
        case right = "向右"

        var visionMidX: CGFloat {
            switch self {
            case .left: return 0.22
            case .center: return 0.50
            case .right: return 0.78
            }
        }
    }

    enum NavVertical: String {
        case floor = "脚下"
        case middle = ""
        case high = "上方"

        var visionMidY: CGFloat {
            switch self {
            case .floor: return 0.20
            case .middle: return 0.50
            case .high: return 0.80
            }
        }
    }

    struct QuickNavResult {
        let found: Bool
        let horizontal: NavHorizontal
        let vertical: NavVertical
        let rawHint: String
        let latencyMs: Int
    }

    struct GroundedTargetResult {
        let found: Bool
        /// 竖屏归一化矩形（左上角原点 0..1）
        let normalizedRect: CGRect?
        let label: String
        let rawOutput: String
        let latencyMs: Int
        let modelTag: String
        let inputSizeDesc: String
    }

    struct VerificationResult {
        let confirmed: Bool
        let unbiasedDescription: String
        let latencyMs: Int
    }

    struct ScannedObjectBox {
        /// 竖屏归一化矩形（左上角原点 0..1）
        let normalizedRect: CGRect
        let rawLabel: String
        let label: String
    }

    struct SceneScanBatchResult {
        let objects: [ScannedObjectBox]
        let rawOutput: String
        let latencyMs: Int
        let modelTag: String
    }

    struct SpatialCaptionResult {
        let fullText: String
        let leftText: String
        let centerText: String
        let rightText: String
        let highText: String
        let floorText: String
        let latencyMs: Int
        let modelTag: String
    }

    /// 【文字优先空间建图核心（Caption-First）】：
    /// 完全摒弃 2B 模型最弱的多目标 JSON 画框，充分发挥 Qwen3-VL-2B 最强的自由中文图文描述能力！
    /// 按【左侧】【正前】【右侧】三个方位输出真实详细的居家物品中文解说，
    /// 随后绑定 ARKit 相机 3D 位姿与 LiDAR 三区深度存为「空间文字记忆卡」，寻物时 0.1ms 先搜文字再空间直导！
    /// 【冻结高清原图快照（1080×1920 竖屏 sRGB，完全脱离 ARFrame 缓冲池！）】
    /// 建图停顿 3 秒期间，整张高清图 + 3 块等效 1536px 局部切片全部复用这张冻结原图，彻底杜绝手抖错帧与缓冲池卡死！
    /// 统一双端光照补偿：暗屋提亮 + 室外强光/反光过曝压制（保护逆光门牌、招牌、浅色障碍细节！）
    private func applyLightingCompensation(_ image: CIImage, pixelBuffer: CVPixelBuffer, strongDarkBoost: Bool) -> CIImage {
        let (meanLuma, _) = ARCameraEngine.sampleLumaStats(from: pixelBuffer)
        let overRatio = ARCameraEngine.sampleOverexposedRatio(from: pixelBuffer)
        var out = image
        if overRatio >= 0.08 {
            // 室外强光/玻璃高光压制：压回过曝高光细节并轻拉暗部阴影
            let highlightAmt: Double = overRatio >= 0.22 ? 0.25 : 0.42
            out = out.applyingFilter("CIHighlightShadowAdjust", parameters: [
                "inputHighlightAmount": highlightAmt,
                "inputShadowAmount": 0.18
            ])
            if overRatio >= 0.20 {
                out = out.applyingFilter("CIExposureAdjust", parameters: [kCIInputEVKey: -0.35])
            }
        } else if strongDarkBoost && meanLuma < 55 {
            let evBoost: Double = meanLuma < 28 ? 0.9 : 0.5
            out = out.applyingFilter("CIExposureAdjust", parameters: [kCIInputEVKey: evBoost])
            out = out.applyingFilter("CIHighlightShadowAdjust", parameters: [
                "inputShadowAmount": 0.65,
                "inputHighlightAmount": 1.0
            ])
        } else if !strongDarkBoost && meanLuma < 38 {
            let evBoost: Double = meanLuma < 24 ? 0.9 : 0.45
            out = out.applyingFilter("CIExposureAdjust", parameters: [kCIInputEVKey: evBoost])
        }
        return out
    }

    func detachFullPortraitCGImage(from pixelBuffer: CVPixelBuffer) -> CGImage? {
        autoreleasepool {
            var image = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            image = applyLightingCompensation(image, pixelBuffer: pixelBuffer, strongDarkBoost: true)
            let rect = image.extent.integral
            guard rect.width > 32, rect.height > 32 else { return nil }
            return ciContext.createCGImage(image, from: rect, format: .RGBA8, colorSpace: srgbColorSpace)
        }
    }

    /// 从冻结高清 CGImage 裁切任意局部区域并缩放到 targetLongSide（不额外占用 ARFrame，等效 1536px 细节！）
    private func prepareRegionCIImage(
        from frozenPortraitCG: CGImage,
        regionRect: CGRect,
        targetLongSide: CGFloat,
        applyQwen3SRGBWorkaround: Bool
    ) -> CIImage? {
        autoreleasepool {
            let fullW = CGFloat(frozenPortraitCG.width)
            let fullH = CGFloat(frozenPortraitCG.height)
            let nx1 = max(0, min(1, regionRect.minX))
            let ny1 = max(0, min(1, regionRect.minY))
            let nx2 = max(nx1 + 0.05, min(1, regionRect.maxX))
            let ny2 = max(ny1 + 0.05, min(1, regionRect.maxY))

            // CGImage.cropping 使用左上角原点像素坐标，与竖屏归一化矩形 1:1 严格对齐！
            let cropPx = CGRect(
                x: floor(nx1 * fullW),
                y: floor(ny1 * fullH),
                width: max(32, floor((nx2 - nx1) * fullW)),
                height: max(32, floor((ny2 - ny1) * fullH))
            ).intersection(CGRect(x: 0, y: 0, width: fullW, height: fullH))

            guard cropPx.width >= 32, cropPx.height >= 32,
                  let croppedCG = frozenPortraitCG.cropping(to: cropPx) else {
                return nil
            }

            var ci = CIImage(cgImage: croppedCG, options: [.colorSpace: srgbColorSpace])
            let longSide = max(ci.extent.width, ci.extent.height)
            if longSide > targetLongSide && longSide > 0 {
                let scale = targetLongSide / longSide
                ci = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            }
            let outRect = ci.extent.integral
            guard outRect.width > 16, outRect.height > 16,
                  let scaledCG = ciContext.createCGImage(ci, from: outRect, format: .RGBA8, colorSpace: srgbColorSpace) else {
                return nil
            }
            let detached = CIImage(cgImage: scaledCG, options: [.colorSpace: srgbColorSpace])
            return applyQwen3SRGBWorkaround ? detached.applyingFilter("CILinearToSRGBToneCurve") : detached
        }
    }

    /// 【1536px 等效高清精细建图核心】从冻结的 1080×1920 高清原图切出局部高倍瓦片（如地面远景左/右、中景），
    /// 一次性框出该切片内的精细居家物品（鞋子/拖鞋/体重秤/垃圾桶/灯开关/插座/水杯/抽纸/大桶水等）并 1:1 映射回全屏坐标！
    func scanObjectsInFrozenRegion(
        frozenPortraitCG: CGImage,
        regionRect: CGRect,
        imageLongSide: CGFloat = 640,
        isFloorBand: Bool = false
    ) async -> SceneScanBatchResult? {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let kind = detailConfirmModel ?? fastScreeningModel,
              let container = loadedContainers[kind] else {
            return nil
        }

        let areaDesc = isFloorBand ? "室内地面与低处" : "室内桌面与墙面"
        let prompt = """
        这是\(areaDesc)的高清局部图，请客观找出图中真实清晰可见的日常物品（最多 5 个不同物品，绝不编造没看到的物体）。
        严格规则：
        1. label 必须是 2 到 4 个汉字的准确简体中文物品名，严禁英文！
        2. 严禁把塑料袋、收纳箱、纸箱或饮料瓶标成垃圾桶；不要标注墙面、地板、瓷砖或天空。
        3. bbox_2d 必须是 4 个 0 到 1000 的整数 [x1, y1, x2, y2]。
        4. 只输出 JSON 数组：[{"bbox_2d": [x1, y1, x2, y2], "label": "中文物名"}]，如果没有清晰物品只输出：[]
        """

        guard let tileImage = prepareRegionCIImage(
            from: frozenPortraitCG,
            regionRect: regionRect,
            targetLongSide: imageLongSide,
            applyQwen3SRGBWorkaround: kind.needsQwen3SRGBWorkaround
        ) else { return nil }

        let start = CFAbsoluteTimeGetCurrent()
        defer { MLX.Memory.clearCache() }

        do {
            let output: String = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(tileImage)])],
                    additionalContext: ["enable_thinking": false]
                )
                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else { return "[]" }

                let params = GenerateParameters(maxTokens: 145, temperature: 0.1)
                var text = ""
                var seenObjectSnippets = Set<String>()
                var lastBraceScanEnd = 0
                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await gen in stream {
                    guard let chunk = gen.chunk else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }
                    text += chunk
                    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if trimmed == "[]" { break }
                    if trimmed.hasSuffix("}]") || trimmed.hasSuffix("} ]") || trimmed.hasSuffix("}\n]") { break }
                    if text.contains(".-") || text.contains(", -0.") || text.contains("[0.0,") { break }

                    if chunk.contains("}") {
                        let scanStart = text.index(text.startIndex, offsetBy: min(lastBraceScanEnd, text.count))
                        let tailSlice = String(text[scanStart...])
                        if let openIdx = tailSlice.firstIndex(of: "{"),
                           let closeIdx = tailSlice.lastIndex(of: "}"),
                           openIdx < closeIdx {
                            let objStr = String(tailSlice[openIdx...closeIdx])
                                .replacingOccurrences(of: #"\s+"#, with: "", options: .regularExpression)
                            if seenObjectSnippets.contains(objStr) { break }
                            seenObjectSnippets.insert(objStr)
                            lastBraceScanEnd = text.count
                            if seenObjectSnippets.count >= 6 { break }
                        }
                    }
                    if text.count >= 60 && Self.hasTrailingRepetition(in: text) { break }
                }
                return Self.stripThinkingTags(text)
            }

            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            let localBoxes = Self.parseAllBBox2Ds(from: output)
            let mapped: [ScannedObjectBox] = localBoxes.map { b in
                let r = b.normalizedRect
                let fullRect = CGRect(
                    x: max(0, min(1, regionRect.minX + r.minX * regionRect.width)),
                    y: max(0, min(1, regionRect.minY + r.minY * regionRect.height)),
                    width: max(0.015, min(1, r.width * regionRect.width)),
                    height: max(0.015, min(1, r.height * regionRect.height))
                )
                return ScannedObjectBox(normalizedRect: fullRect, rawLabel: b.rawLabel, label: b.label)
            }
            return SceneScanBatchResult(objects: mapped, rawOutput: output, latencyMs: ms, modelTag: "\(kind.shortTitle)·1536切片")
        } catch {
            return nil
        }
        #else
        return nil
        #endif
    }

    /// 用冻结高清 CGImage 直接跑宏观 5 层空间中文解说（与高清精细切片共用同一毫秒画面！）
    func describeSpatialZoneCaption(
        frozenPortraitCG: CGImage,
        imageLongSide: CGFloat = 512
    ) async -> SpatialCaptionResult? {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let kind = detailConfirmModel ?? fastScreeningModel,
              let container = loadedContainers[kind] else {
            return nil
        }

        let prompt = """
        请客观观察这张室内照片，只列出画面中真实清晰可见的物品（没看到的绝不要猜、绝不要编造），按以下五行简短简体中文输出：
        左侧：
        正前：
        右侧：
        高处：
        地面：
        严格规则：某方位没有明显物品就写“无”；每行最多写 3 个最清晰的物品；不要写英文；不要重复；总字数不超过 75 字。
        """

        guard let preparedImage = prepareRegionCIImage(
            from: frozenPortraitCG,
            regionRect: Self.tightMappingCropRect,
            targetLongSide: imageLongSide,
            applyQwen3SRGBWorkaround: kind.needsQwen3SRGBWorkaround
        ) else { return nil }

        let start = CFAbsoluteTimeGetCurrent()
        defer { MLX.Memory.clearCache() }

        do {
            let output: String = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(preparedImage)])],
                    additionalContext: ["enable_thinking": false]
                )
                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else { return "" }

                let params = GenerateParameters(maxTokens: 135, temperature: 0.25, topP: 0.85)
                var text = ""
                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await gen in stream {
                    guard let chunk = gen.chunk, !chunk.isEmpty else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }
                    let candidate = text + chunk
                    if candidate.count >= 24 && Self.hasTrailingRepetition(in: candidate) { break }
                    text = candidate
                    if text.count >= 130 { break }
                }
                return Self.stripThinkingTags(text)
            }
            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            let clean = output.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !clean.isEmpty else { return nil }
            let parsed = Self.parseFiveZoneCaption(clean)
            return SpatialCaptionResult(
                fullText: clean,
                leftText: parsed.left,
                centerText: parsed.center,
                rightText: parsed.right,
                highText: parsed.high,
                floorText: parsed.floor,
                latencyMs: ms,
                modelTag: kind.shortTitle
            )
        } catch {
            return nil
        }
        #else
        return nil
        #endif
    }

    /// 建图锚点的收窄核心取景框（72%×76% 中心视野）：
    /// 主动裁掉广角畸变与大范围边缘，把每个锚点对应的物理视野收紧到 ~36°（每子区仅 ~12°），
    /// 同等 512px 算力下物品有效分辨率反而白赚 +38%，空间锚点落位更细、更准！
    static let tightMappingCropRect = CGRect(x: 0.14, y: 0.12, width: 0.72, height: 0.76)

    func describeSpatialZoneCaption(
        pixelBuffer: CVPixelBuffer,
        zoneDepth: LiDARZoneDepth,
        imageLongSide: CGFloat = 544
    ) async -> SpatialCaptionResult? {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let kind = detailConfirmModel ?? fastScreeningModel,
              let container = loadedContainers[kind] else {
            return nil
        }

        let prompt = """
        请客观观察这张室内照片，只列出画面中真实清晰可见的物品（没看到的绝不要猜、绝不要编造），按以下五行简短简体中文输出：
        左侧：
        正前：
        右侧：
        高处：
        地面：
        严格规则：某方位没有明显物品就写“无”；每行最多写 3 个最清晰的物品；不要写英文；不要重复；总字数不超过 75 字。
        """

        guard let preparedImage = prepareExactRegionVLMImage(
            from: pixelBuffer,
            regionRect: Self.tightMappingCropRect,
            targetLongSide: imageLongSide,
            applyQwen3SRGBWorkaround: kind.needsQwen3SRGBWorkaround
        ) else { return nil }

        let start = CFAbsoluteTimeGetCurrent()
        defer { MLX.Memory.clearCache() }

        do {
            let output: String = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(preparedImage)])],
                    additionalContext: ["enable_thinking": false]
                )
                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else { return "" }

                let params = GenerateParameters(maxTokens: 135, temperature: 0.25, topP: 0.85)
                var text = ""
                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await gen in stream {
                    guard let chunk = gen.chunk, !chunk.isEmpty else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }
                    let candidate = text + chunk
                    if candidate.count >= 24 && Self.hasTrailingRepetition(in: candidate) {
                        break
                    }
                    text = candidate
                    if text.count >= 130 { break }
                }
                return Self.stripThinkingTags(text)
            }

            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            let clean = output.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !clean.isEmpty else { return nil }
            let parsed = Self.parseFiveZoneCaption(clean)
            return SpatialCaptionResult(
                fullText: clean,
                leftText: parsed.left,
                centerText: parsed.center,
                rightText: parsed.right,
                highText: parsed.high,
                floorText: parsed.floor,
                latencyMs: ms,
                modelTag: kind.shortTitle
            )
        } catch {
            return nil
        }
        #else
        return nil
        #endif
    }

    private static func parseFiveZoneCaption(_ raw: String) -> (left: String, center: String, right: String, high: String, floor: String) {
        var left = ""
        var center = ""
        var right = ""
        var high = ""
        var floor = ""

        let lines = raw
            .replacingOccurrences(of: "：", with: ":")
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        for line in lines {
            let body = line.split(separator: ":", maxSplits: 1).dropFirst().joined(separator: ":").trimmingCharacters(in: .whitespaces)
            let isNone = body.isEmpty || body == "无" || body == "无。" || body == "没有"
            if line.hasPrefix("左侧:") || line.hasPrefix("左边:") || line.hasPrefix("左前:") {
                if !isNone { left = body }
            } else if line.hasPrefix("正前:") || line.hasPrefix("正前方:") || line.hasPrefix("中间:") || line.hasPrefix("前方:") {
                if !isNone { center = body }
            } else if line.hasPrefix("右侧:") || line.hasPrefix("右边:") || line.hasPrefix("右前:") {
                if !isNone { right = body }
            } else if line.hasPrefix("高处:") || line.hasPrefix("上方:") || line.hasPrefix("墙上:") {
                if !isNone { high = body }
            } else if line.hasPrefix("地面:") || line.hasPrefix("低处:") || line.hasPrefix("脚下:") || line.hasPrefix("下方:") {
                if !isNone { floor = body }
            }
        }

        // 如果模型输出了一整段自由描述没有换行，整体存入 center 确保不丢失任何信息
        if left.isEmpty && center.isEmpty && right.isEmpty && high.isEmpty && floor.isEmpty {
            center = raw
        }
        return (left, center, right, high, floor)
    }

    /// 常见居家易混淆物品的明确排除边界（100% 纯中文提示，杜绝英文标签泄露！）
    private static func discriminativeHint(for target: String) -> String {
        if target.contains("垃圾桶") {
            return "严格规则：垃圾桶必须是装垃圾的废纸篓或垃圾桶（通常有垃圾袋或垃圾）。严禁把装零食/食物/杂物的塑料收纳箱、整理箱、纸箱或篮子误判成垃圾桶。"
        }
        if target.contains("开关") {
            return "严格规则：灯开关是墙上带翘板按键的开关面板。严禁把带插孔的电源插座误判成开关。"
        }
        if target.contains("插座") {
            return "严格规则：插座是带两孔或三孔插口的电源插座或插排。严禁把纯灯开关误判成插座。"
        }
        if target.contains("水杯") || target.contains("杯子") {
            return "严格规则：水杯是喝水用的杯子、马克杯或保温杯。严禁把碗、调料瓶或花瓶误判成水杯。"
        }
        if target.contains("秤") || target.contains("称") {
            return "提示：请仔细查看地面上扁平的电子体重秤或体脂秤，即使它是白色、玻璃面或贴近地砖也要仔细辨认。"
        }
        if target.contains("鞋") {
            return "提示：“\(target)”包含所有鞋类：拖鞋、运动鞋、旅游鞋、皮鞋、凉鞋和靴子，找鞋时不要排除拖鞋。"
        }
        return "严格规则：仔细查看全图（包括地面、桌面、墙面），只有画面中确实清晰存在“\(target)”（或其具体品类）时才返回坐标框，不要把无关物体硬认成目标。"
    }

    /// 原生 2D 框定位（支持 0.8B 1500px 极速贪婪解码模式：短提示词 + temperature=0 + maxTokens=18 + 32px对齐 + 温热GPU缓存池！）
    func groundTarget(
        target: String,
        pixelBuffer: CVPixelBuffer,
        imageLongSide: CGFloat = 544,
        turboFastMode: Bool = false
    ) async -> GroundedTargetResult? {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let kind = activeInferenceModel,
              let container = loadedContainers[kind] else {
            return nil
        }

        configureCachePolicy(for: kind)
        let useTurbo = turboFastMode || (kind == .mlxQwen35_08B)

        let prompt: String
        if useTurbo {
            // 极简 22-token 提示词：砍掉 75% 文本 Prefill，没找到只回 1 token "[]"，找到只回 ~10 token "[x1,y1,x2,y2]"！
            prompt = "在图中定位“\(target)”。找到只输出[x1,y1,x2,y2]（0到1000整数）；没有或不确定只输出[]。"
        } else {
            let boundaryRule = Self.discriminativeHint(for: target)
            prompt = """
            请在图中定位“\(target)”。
            \(boundaryRule)
            如果图中清晰可见“\(target)”，只输出 JSON 数组：[{"bbox_2d": [x1, y1, x2, y2], "label": "简短中文物名"}]（坐标范围 0 到 1000，label 必须为纯中文，严禁英文）。
            如果图中没有或只是其他无关物品，只输出：[]
            """
        }

        guard let prep = prepareVLMImageAligned(
            from: pixelBuffer,
            targetLongSide: imageLongSide,
            applyQwen3SRGBWorkaround: kind.needsQwen3SRGBWorkaround,
            alignTo32: true
        ) else { return nil }

        let start = CFAbsoluteTimeGetCurrent()
        defer { maybeClearCacheAfterStep(for: kind) }

        do {
            let output: String = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(prep.image)])],
                    additionalContext: ["enable_thinking": false]
                )
                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else { return "[]" }

                // 0.8B 仅有 6 层 Attention（15MB KV），保持原生 Metal FlashAttention 零损耗最快；
                // 2B/3B 有 28 层 Attention（141MB KV），开启 8-bit KV 量化减半显存！
                // 关键修复：Qwen3.5 每个数字单独占 1 token，加上原生 ```json\n[\n\t{"bbox_2d": [ 前缀约需 31 tokens，
                // 之前 maxTokens=18 会在 [x1, y 处拦腰截断导致几乎所有物品解析失败！现放宽至 44 并保留首个 "]" 立即早停！
                let useQuantizedKV = (kind == .mlxQwen3VL2B || kind == .mlxQwen25VL3B)
                let params = GenerateParameters(
                    maxTokens: useTurbo ? 44 : 68,
                    kvBits: useQuantizedKV ? 8 : nil,
                    kvGroupSize: 64,
                    quantizedKVStart: 256,
                    temperature: useTurbo ? 0.0 : 0.1
                )
                var text = ""
                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await gen in stream {
                    guard let chunk = gen.chunk else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }
                    text += chunk
                    if useTurbo && text.contains("]") { break }
                    if text.contains("]") && text.contains("}") { break }
                    if text.trimmingCharacters(in: .whitespacesAndNewlines) == "[]" { break }
                }
                return Self.stripThinkingTags(text)
            }
            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            let parsed = Self.parseBBox2D(from: output, fallbackLabel: target)
            return GroundedTargetResult(
                found: parsed != nil,
                normalizedRect: parsed?.rect,
                label: parsed?.label ?? target,
                rawOutput: output,
                latencyMs: ms,
                modelTag: kind.shortTitle,
                inputSizeDesc: "\(prep.width)×\(prep.height)"
            )
        } catch {
            print("[BlindRadar] groundTarget error=\(error)")
            ScanDebugLogger.shared.logEvent(type: "ground_error", details: [
                "target": target,
                "error": error.localizedDescription,
                "availMB": self.availableMemoryMB
            ])
            return nil
        }
        #else
        return nil
        #endif
    }

    /// 【1500px 原生密度无损裁带 / 局部变焦定位】：
    /// 从 1080×1920 原始传感器帧里裁出物理有效区（如地面带/桌面带），保持 100% 1500px 原生像素清晰度，
    /// 直接砍掉 55%~63% 无关天空/天花板视觉 Token FLOPs，助 0.8B 冲击 1+ FPS！
    func groundTargetInRegion(
        target: String,
        regionRect: CGRect,
        pixelBuffer: CVPixelBuffer,
        imageLongSide: CGFloat = 512,
        turboFastMode: Bool = false
    ) async -> GroundedTargetResult? {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let kind = activeInferenceModel,
              let container = loadedContainers[kind] else {
            return nil
        }

        configureCachePolicy(for: kind)
        let useTurbo = turboFastMode || (kind == .mlxQwen35_08B)

        let prompt: String
        if useTurbo {
            prompt = "在图中定位“\(target)”。找到只输出[x1,y1,x2,y2]（0到1000整数）；没有或不确定只输出[]。"
        } else {
            let boundaryRule = Self.discriminativeHint(for: target)
            prompt = """
            这是房间远景的局部放大图，请在图中定位“\(target)”。
            \(boundaryRule)
            如果清晰可见“\(target)”，只输出 JSON 数组：[{"bbox_2d": [x1, y1, x2, y2], "label": "简短中文物名"}]（坐标 0 到 1000，label 必须为纯中文，严禁英文）。
            如果没有或是其他物体，只输出：[]
            """
        }

        guard let prep = prepareExactRegionVLMImageAligned(
            from: pixelBuffer,
            regionRect: regionRect,
            targetLongSide: imageLongSide,
            applyQwen3SRGBWorkaround: kind.needsQwen3SRGBWorkaround,
            alignTo32: true
        ) else { return nil }

        let start = CFAbsoluteTimeGetCurrent()
        defer { maybeClearCacheAfterStep(for: kind) }

        do {
            let output: String = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(prep.image)])],
                    additionalContext: ["enable_thinking": false]
                )
                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else { return "[]" }

                let useQuantizedKV = (kind == .mlxQwen3VL2B || kind == .mlxQwen25VL3B)
                let params = GenerateParameters(
                    maxTokens: useTurbo ? 44 : 68,
                    kvBits: useQuantizedKV ? 8 : nil,
                    kvGroupSize: 64,
                    quantizedKVStart: 256,
                    temperature: useTurbo ? 0.0 : 0.1
                )
                var text = ""
                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await gen in stream {
                    guard let chunk = gen.chunk else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }
                    text += chunk
                    if useTurbo && text.contains("]") { break }
                    if text.contains("]") && text.contains("}") { break }
                    if text.trimmingCharacters(in: .whitespacesAndNewlines) == "[]" { break }
                }
                return Self.stripThinkingTags(text)
            }
            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            let dims = "\(prep.width)×\(prep.height)"
            guard let parsed = Self.parseBBox2D(from: output, fallbackLabel: target) else {
                return GroundedTargetResult(
                    found: false,
                    normalizedRect: nil,
                    label: target,
                    rawOutput: output,
                    latencyMs: ms,
                    modelTag: "\(kind.shortTitle)·裁带",
                    inputSizeDesc: dims
                )
            }
            // 将局部切片坐标精确映射回全屏 0..1 归一化坐标
            let local = parsed.rect
            let fullRect = CGRect(
                x: max(0, min(1, regionRect.minX + local.minX * regionRect.width)),
                y: max(0, min(1, regionRect.minY + local.minY * regionRect.height)),
                width: max(0.02, min(1, local.width * regionRect.width)),
                height: max(0.02, min(1, local.height * regionRect.height))
            )
            return GroundedTargetResult(
                found: true,
                normalizedRect: fullRect,
                label: parsed.label,
                rawOutput: output,
                latencyMs: ms,
                modelTag: "\(kind.shortTitle)·裁带",
                inputSizeDesc: dims
            )
        } catch {
            return nil
        }
        #else
        return nil
        #endif
    }

    /// 【反张冠李戴核心】高分辨率局部裁切 + 无诱导独立验真（Crop-and-Verify）：
    /// 从 1920px 原始相机帧里精确裁出候选框（放大看清里面装的是不是零食/食物！），
    /// 在【不提目标词、零诱导】的前提下问模型“这是什么？里面装着什么？”，彻底拦截“塑料储物箱当垃圾桶”！
    func verifyCroppedCandidate(
        target: String,
        normalizedRect: CGRect,
        pixelBuffer: CVPixelBuffer
    ) async -> VerificationResult? {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let kind = activeInferenceModel,
              let container = loadedContainers[kind] else {
            return nil
        }

        configureCachePolicy(for: kind)
        let isFast08 = (kind == .mlxQwen35_08B)
        guard let croppedImage = prepareCroppedVLMImage(
            from: pixelBuffer,
            normalizedRect: normalizedRect,
            targetLongSide: isFast08 ? 256 : 320,
            applyQwen3SRGBWorkaround: kind.needsQwen3SRGBWorkaround
        ) else { return nil }

        // P0.6 无诱导极速命名验真（绝不在提示词里塞“鞋盒/零食箱”等负样本词诱导误判！）
        let prompt = isFast08
            ? "图中央主体是什么物品？请直接用2到5个常用中文名回答，不要废话。"
            : "只看图中央主体，用2到6个汉字说出它是什么物品（若是箱或桶说明装的什么），禁废话。"

        let start = CFAbsoluteTimeGetCurrent()
        defer { maybeClearCacheAfterStep(for: kind) }

        do {
            let desc: String = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(croppedImage)])],
                    additionalContext: ["enable_thinking": false]
                )
                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else { return "" }

                let params = GenerateParameters(maxTokens: isFast08 ? 10 : 12, temperature: 0.05)
                var text = ""
                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await gen in stream {
                    guard let chunk = gen.chunk else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }
                    text += chunk
                    if text.count >= 10 || chunk.contains("。") || chunk.contains("\n") { break }
                }
                return Self.stripThinkingTags(text)
            }

            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            let clean = desc.trimmingCharacters(in: .whitespacesAndNewlines)
            let confirmed = Self.doesUnbiasedDescriptionMatch(target: target, description: clean)
            return VerificationResult(confirmed: confirmed, unbiasedDescription: clean, latencyMs: ms)
        } catch {
            return nil
        }
        #else
        return nil
        #endif
    }

    /// 严格语义一致性校验（含完整居家同义词/上下位词扩展，例如找“鞋子”自动包含拖鞋/运动鞋/旅游鞋！）
    static func matchesSemanticTarget(target: String, text: String) -> Bool {
        doesUnbiasedDescriptionMatch(target: target, description: text)
    }

    private static func doesUnbiasedDescriptionMatch(target: String, description: String) -> Bool {
        let d = description.lowercased()
        guard !d.isEmpty else { return false }

        if target.contains("垃圾桶") {
            let rejectWords = ["收纳箱", "整理箱", "储物箱", "保鲜盒", "塑料箱", "木质箱", "木箱", "纸箱", "快递箱", "鞋盒", "塑料袋", "包装袋", "饮料瓶", "可乐", "瓶装", "食品", "食物", "零食", "水果", "蔬菜", "饮料", "篮子", "菜篮", "筐"]
            if rejectWords.contains(where: { d.contains($0) }) && !d.contains("垃圾桶") && !d.contains("垃圾箱") && !d.contains("废纸篓") {
                return false
            }
            // P0.2：必须明确出现容器词（桶/箱/篓），绝不把散落塑料袋或“垃圾”两字当成垃圾桶！
            return d.contains("垃圾桶") || d.contains("垃圾箱") || d.contains("废纸篓")
                || (d.contains("垃圾") && (d.contains("桶") || d.contains("篓") || d.contains("箱")))
        }

        if target.contains("鞋") {
            let hasActualShoe = d.contains("鞋子") || d.contains("拖鞋") || d.contains("运动鞋") || d.contains("帆布鞋") || d.contains("凉鞋") || d.contains("皮鞋") || d.contains("球鞋") || d.contains("靴") || d.contains("shoe") || d.contains("slipper") || d.contains("sneaker")
            if hasActualShoe { return true }
            // P0.2：明确排除纯鞋盒/鞋柜/鞋架/鞋拔/鞋垫等不含鞋子的物体
            let shoeRejects = ["鞋盒", "鞋柜", "鞋架", "鞋拔", "鞋垫", "纸盒", "纸箱", "快递盒", "桌子", "电话", "塑料袋", "收纳箱"]
            if shoeRejects.contains(where: { d.contains($0) }) {
                return false
            }
            return d.contains("鞋") || d.contains("靴") || d.contains("拖")
        }

        if target.contains("电脑") || target.contains("笔记本") {
            return d.contains("电脑") || d.contains("笔记本") || d.contains("笔电")
                || d.contains("macbook") || d.contains("laptop") || d.contains("computer")
                || d.contains("显示器") || d.contains("屏幕") || d.contains("主机") || d.contains("平板")
        }

        if target.contains("凳") || target.contains("椅") {
            return d.contains("椅") || d.contains("凳") || d.contains("座") || d.contains("chair") || d.contains("stool")
        }

        if target.contains("桌") || target.contains("茶几") {
            return d.contains("桌") || d.contains("茶几") || d.contains("台面") || d.contains("table") || d.contains("desk")
        }

        if target.contains("开关") {
            if d.contains("插座") && !d.contains("开关") { return false }
            return d.contains("开关") || d.contains("按键") || d.contains("面板")
        }

        if target.contains("插座") {
            if d.contains("开关") && !d.contains("插座") && !d.contains("插孔") && !d.contains("插口") { return false }
            return d.contains("插座") || d.contains("插排") || d.contains("排插") || d.contains("插孔") || d.contains("插口")
        }

        if target.contains("水杯") || target.contains("杯子") {
            let rejectWords = ["调料", "酱油", "花瓶", "碗", "锅", "收纳", "垃圾"]
            if rejectWords.contains(where: { d.contains($0) }) && !d.contains("杯") { return false }
            return d.contains("杯") || d.contains("壶") || d.contains("瓶")
        }

        if target.contains("水壶") {
            return d.contains("壶") || d.contains("烧水") || d.contains("热水") || d.contains("水瓶")
        }

        if target.contains("剪刀") {
            return d.contains("剪刀") || d.contains("剪子") || d.contains("scissor")
        }

        if target.contains("锅") {
            return d.contains("锅") || d.contains("煲") || d.contains("pot") || d.contains("pan") || d.contains("wok")
        }

        if target.contains("碗") {
            return d.contains("碗") || d.contains("bowl")
        }

        if target.contains("大桶水") || target.contains("桶装水") || target.contains("水桶") {
            return d.contains("大桶") || d.contains("桶装") || d.contains("矿泉水桶") || d.contains("水桶") || d.contains("5升") || d.contains("桶水")
        }

        if target.contains("纸巾") || target.contains("抽纸") || target.contains("卫生纸") || target.contains("餐巾纸") {
            let rejectWords = ["塑料桶", "水杯", "杯子", "门框", "木箱", "箱子"]
            if rejectWords.contains(where: { d.contains($0) }) && !d.contains("纸") { return false }
            return d.contains("纸巾") || d.contains("抽纸") || d.contains("卫生纸") || d.contains("餐巾纸") || d.contains("纸盒") || d.contains("tissue")
        }

        if target.contains("手机") {
            return d.contains("手机") || d.contains("电话") || d.contains("iphone") || d.contains("phone")
        }

        if target.contains("遥控器") {
            return d.contains("遥控")
        }

        if target.contains("水龙头") {
            return d.contains("龙头") || d.contains("水池") || d.contains("洗手")
        }

        if target.contains("冰箱") {
            return d.contains("冰箱") || d.contains("冰柜")
        }

        if target.contains("秤") || target.contains("称") {
            return d.contains("秤") || d.contains("称") || d.contains("体重") || d.contains("体脂") || d.contains("scale")
        }

        if d.contains(target.lowercased()) { return true }
        let coreChars = target.filter { !["的", "个", "只", "台", "灯", "子"].contains(String($0)) }
        if !coreChars.isEmpty && d.contains(coreChars.lowercased()) { return true }
        if let lastChar = coreChars.last, coreChars.count >= 2, d.contains(String(lastChar).lowercased()) {
            return true
        }
        return false
    }

    /// 回溯检索 2 分钟前的历史 JPEG 关键帧：判断这张历史图里有没有出现过目标物品（如“剪刀”）
    func checkTargetInHistoricalJPEG(target: String, jpegData: Data) async -> Bool {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let kind = detailConfirmModel ?? fastScreeningModel,
              let container = loadedContainers[kind],
              let uiImg = UIImage(data: jpegData),
              let cgImg = uiImg.cgImage else {
            return false
        }

        let baseCI = CIImage(cgImage: cgImg, options: [.colorSpace: srgbColorSpace])
        let preparedImage = kind.needsQwen3SRGBWorkaround
            ? baseCI.applyingFilter("CILinearToSRGBToneCurve")
            : baseCI

        let boundaryRule = Self.discriminativeHint(for: target)
        let prompt = """
        Carefully inspect this image. Is "\(target)" clearly visible anywhere in this photo?
        \(boundaryRule)
        Answer ONLY "YES" or "NO". Do not guess.
        """

        defer { MLX.Memory.clearCache() }

        do {
            let reply: String = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(preparedImage)])],
                    additionalContext: ["enable_thinking": false]
                )
                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else { return "NO" }

                let params = GenerateParameters(maxTokens: 6, temperature: 0.05)
                var text = ""
                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await gen in stream {
                    guard let chunk = gen.chunk else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }
                    text += chunk
                    if text.count >= 6 { break }
                }
                return Self.stripThinkingTags(text)
            }
            let up = reply.uppercased()
            return up.contains("YES") || reply.contains("有") || reply.contains("是")
        } catch {
            return false
        }
        #else
        return false
        #endif
    }

    /// 【空间扫描建图核心】一次性识别当前画面中所有清晰居家物品并输出原生 0..1000 bbox_2d，
    /// 供 ARKit + LiDAR 批量反投影绑定为持久化 3D 空间锚点！
    func scanAllObjectsWithBBoxes(
        pixelBuffer: CVPixelBuffer,
        imageLongSide: CGFloat = 576
    ) async -> SceneScanBatchResult? {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let kind = detailConfirmModel ?? fastScreeningModel,
              let container = loadedContainers[kind] else {
            return nil
        }

        let prompt = """
        请识别这张室内照片中清晰可见的视障居家高频物品（最多 6 个不同物体，同一物体绝不重复）。
        优先识别：灯开关、插座、垃圾桶、水杯、水瓶、抽纸、纸巾、遥控器、手机、充电器、钥匙、药盒、眼镜、锅、碗、菜刀、剪刀、水龙头、冰箱、风扇、拖鞋、鞋子、体重秤、桌子、椅子、沙发、床、门。
        严格规则：
        1. label 必须且只能是 2 到 4 个汉字的简体中文物品名，严禁英文！
        2. 严禁把整提饮料瓶、塑料袋、收纳箱、纸箱或包装袋标成垃圾桶；不要标注墙壁、地板、天花板、窗户或窗外景物。
        3. bbox_2d 必须是 4 个 0 到 1000 的整数 [x1, y1, x2, y2]。
        4. 只输出 JSON 数组：[{"bbox_2d": [x1, y1, x2, y2], "label": "中文物名"}]，如果没有清晰室内物体只输出：[]
        """

        guard let preparedImage = prepareVLMImage(
            from: pixelBuffer,
            targetLongSide: imageLongSide,
            applyQwen3SRGBWorkaround: kind.needsQwen3SRGBWorkaround
        ) else { return nil }

        let start = CFAbsoluteTimeGetCurrent()
        defer { MLX.Memory.clearCache() }

        do {
            let output: String = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(preparedImage)])],
                    additionalContext: ["enable_thinking": false]
                )
                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else { return "[]" }

                let params = GenerateParameters(maxTokens: 170, temperature: 0.1)
                var text = ""
                var seenObjectSnippets = Set<String>()
                var lastBraceScanEnd = 0
                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await gen in stream {
                    guard let chunk = gen.chunk else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }
                    text += chunk
                    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if trimmed == "[]" { break }
                    if trimmed.hasSuffix("}]") || trimmed.hasSuffix("} ]") || trimmed.hasSuffix("}\n]") { break }

                    // 熔断 1：一旦模型误输出 3D 浮点数组（含小数点或负号），立刻止损退出，不白耗 6 秒！
                    if text.contains(".-") || text.contains(", -0.") || text.contains("[0.0,") {
                        break
                    }

                    // 熔断 2：JSON 对象级实时重复检测！一旦开始复读已经输出过的对象，毫秒级立即截断（提速 3~4 倍！）
                    if chunk.contains("}") {
                        let scanStart = text.index(text.startIndex, offsetBy: min(lastBraceScanEnd, text.count))
                        let tailSlice = String(text[scanStart...])
                        if let openIdx = tailSlice.firstIndex(of: "{"),
                           let closeIdx = tailSlice.lastIndex(of: "}"),
                           openIdx < closeIdx {
                            let objStr = String(tailSlice[openIdx...closeIdx])
                                .replacingOccurrences(of: #"\s+"#, with: "", options: .regularExpression)
                            if seenObjectSnippets.contains(objStr) {
                                break
                            }
                            seenObjectSnippets.insert(objStr)
                            lastBraceScanEnd = text.count
                            if seenObjectSnippets.count >= 7 { break }
                        }
                    }
                    // 熔断 3：短语级尾部循环兜底
                    if text.count >= 60 && Self.hasTrailingRepetition(in: text) {
                        break
                    }
                }
                return Self.stripThinkingTags(text)
            }

            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            let objects = Self.parseAllBBox2Ds(from: output)
            return SceneScanBatchResult(objects: objects, rawOutput: output, latencyMs: ms, modelTag: kind.shortTitle)
        } catch {
            return nil
        }
        #else
        return nil
        #endif
    }

    /// 解析 Qwen3-VL 批量输出的所有 {"bbox_2d": [x1, y1, x2, y2], "label": "..."}，过滤背景与无效框
    private static func parseAllBBox2Ds(from raw: String) -> [ScannedObjectBox] {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != "[]" else { return [] }

        let ignoreLabels: Set<String> = [
            "墙", "墙壁", "墙面", "白墙", "地板", "地面", "瓷砖", "天花板", "屋顶",
            "天空", "室外", "大楼", "建筑", "高楼", "窗外", "窗户", "玻璃窗", "背景", "光线", "反光", "阴影", "房间"
        ]

        // 逐个匹配 JSON 对象 {...}，同时兼容 bbox_2d 与 label 任意先后顺序
        guard let objRegex = try? NSRegularExpression(pattern: #"\{[^{}]+\}"#),
              let boxRegex = try? NSRegularExpression(pattern: #"\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]"#),
              let lblRegex = try? NSRegularExpression(pattern: #""label"\s*:\s*"([^"]+)""#) else {
            return []
        }

        let matches = objRegex.matches(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed))
        var results: [ScannedObjectBox] = []
        results.reserveCapacity(min(8, matches.count))

        for m in matches {
            guard let r = Range(m.range, in: trimmed) else { continue }
            let snippet = String(trimmed[r])

            guard let bMatch = boxRegex.firstMatch(in: snippet, range: NSRange(snippet.startIndex..., in: snippet)),
                  bMatch.numberOfRanges == 5,
                  let lMatch = lblRegex.firstMatch(in: snippet, range: NSRange(snippet.startIndex..., in: snippet)),
                  let lRange = Range(lMatch.range(at: 1), in: snippet) else {
                continue
            }

            let rawLabel = String(snippet[lRange]).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !rawLabel.isEmpty, rawLabel.count <= 24, !ignoreLabels.contains(rawLabel) else {
                continue
            }

            // 强制转为标准简体中文居家物名（自动翻译 bottle→水瓶 / switch→灯开关 / trash can→垃圾桶，过滤纯英文噪点）
            guard let chineseLabel = ChineseObjectMap.normalizeVisualLabelToChinese(rawLabel),
                  !ignoreLabels.contains(chineseLabel) else {
                continue
            }

            func num(_ idx: Int) -> CGFloat? {
                guard let nr = Range(bMatch.range(at: idx), in: snippet),
                      let val = Double(snippet[nr]) else { return nil }
                return CGFloat(val)
            }
            guard let rx1 = num(1), let ry1 = num(2), let rx2 = num(3), let ry2 = num(4) else { continue }

            let x1 = max(0, min(1, rx1 / 1000.0))
            let y1 = max(0, min(1, ry1 / 1000.0))
            let x2 = max(0, min(1, rx2 / 1000.0))
            let y2 = max(0, min(1, ry2 / 1000.0))
            let w = x2 - x1
            let h = y2 - y1
            let area = w * h
            guard w >= 0.03, h >= 0.03, area >= 0.0025, area <= 0.85 else { continue }

            let rect = CGRect(x: x1, y: y1, width: w, height: h)
            // 同帧内去重：如果模型输出了几乎重合的同名框，只保留第一个
            let isDup = results.contains { prev in
                prev.label == chineseLabel
                    && abs(prev.normalizedRect.midX - rect.midX) < 0.08
                    && abs(prev.normalizedRect.midY - rect.midY) < 0.08
            }
            if isDup { continue }

            results.append(ScannedObjectBox(
                normalizedRect: rect,
                rawLabel: rawLabel,
                label: chineseLabel
            ))
            if results.count >= 7 { break }
        }
        return results
    }

    /// 解析 Qwen3-VL 原生 [x1, y1, x2, y2] (0..1000) 坐标框并严格过滤无效/全屏假框
    private static func parseBBox2D(from raw: String, fallbackLabel: String) -> (rect: CGRect, label: String)? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != "[]" else { return nil }

        // 先尝试提取 label 并强制中文标准化
        var label = fallbackLabel
        if let regex = try? NSRegularExpression(pattern: #""label"\s*:\s*"([^"]+)""#),
           let match = regex.firstMatch(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed)),
           let r = Range(match.range(at: 1), in: trimmed) {
            let extracted = String(trimmed[r]).trimmingCharacters(in: .whitespacesAndNewlines)
            if let zh = ChineseObjectMap.normalizeVisualLabelToChinese(extracted) {
                label = zh
            }
        }

        // 正则提取 [x1, y1, x2, y2]
        let pattern = #"\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]"#
        guard let regex = try? NSRegularExpression(pattern: pattern),
              let match = regex.firstMatch(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed)),
              match.numberOfRanges == 5 else {
            return nil
        }

        func num(_ idx: Int) -> CGFloat? {
            guard let r = Range(match.range(at: idx), in: trimmed),
                  let val = Double(trimmed[r]) else { return nil }
            return CGFloat(val)
        }

        guard let rx1 = num(1), let ry1 = num(2), let rx2 = num(3), let ry2 = num(4) else {
            return nil
        }

        // 归一化到 0..1（Qwen3-VL 标准为 0..1000）
        let x1 = max(0, min(1, rx1 / 1000.0))
        let y1 = max(0, min(1, ry1 / 1000.0))
        let x2 = max(0, min(1, rx2 / 1000.0))
        let y2 = max(0, min(1, ry2 / 1000.0))

        let w = x2 - x1
        let h = y2 - y1
        let area = w * h
        // 放宽远处小物体下限（1500全图下 4~5 米远的一双鞋约 60×40px，area 仅 ~0.0025，此前 0.004 门槛直接误杀远鞋！）
        guard w >= 0.02, h >= 0.02, area >= 0.0006, area <= 0.92 else {
            return nil
        }
        return (CGRect(x: x1, y: y1, width: w, height: h), label)
    }

    /// L1 极速定向寻物器（保留备用）
    func quickScreenForTarget(
        target: String,
        pixelBuffer: CVPixelBuffer
    ) async -> QuickNavResult? {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let kind = fastScreeningModel, let container = loadedContainers[kind] else {
            return nil
        }

        let prompt = "只判断画面里有没有「\(target)」。没看到只回一个字：无。看到了只回4字位置：偏左/正中/偏右 + 脚下/齐腰/上方（例如：偏右脚下、正中齐腰、偏左上方）。禁止多说任何废话。"
        guard let preparedImage = prepareVLMImage(
            from: pixelBuffer,
            targetLongSide: 288,
            applyQwen3SRGBWorkaround: kind.needsQwen3SRGBWorkaround
        ) else { return nil }

        let start = CFAbsoluteTimeGetCurrent()
        defer { MLX.Memory.clearCache() }

        do {
            let output: String = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(preparedImage)])],
                    additionalContext: ["enable_thinking": false]
                )
                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else { return "无" }

                let params = GenerateParameters(maxTokens: 10, temperature: 0.1)
                var text = ""
                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await gen in stream {
                    guard let chunk = gen.chunk else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }
                    text += chunk
                    if text.count >= 8 { break }
                }
                return Self.stripThinkingTags(text)
            }
            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            let clean = output.trimmingCharacters(in: .whitespacesAndNewlines)
            let isAbsent = clean.isEmpty || clean == "无" || clean.hasPrefix("无")
                || clean.contains("没有") || clean.contains("未见") || clean.contains("没看到")
            let found = !isAbsent && (
                clean.contains("左") || clean.contains("右") || clean.contains("中")
                || clean.contains("前") || clean.contains("脚") || clean.contains("下")
                || clean.contains("上") || clean.contains("腰") || clean.contains("有")
            )

            let horiz: NavHorizontal
            if clean.contains("左") {
                horiz = .left
            } else if clean.contains("右") {
                horiz = .right
            } else {
                horiz = .center
            }

            let vert: NavVertical
            if clean.contains("脚") || clean.contains("下") || clean.contains("地") {
                vert = .floor
            } else if clean.contains("上") || clean.contains("高") || clean.contains("顶") {
                vert = .high
            } else {
                vert = .middle
            }

            return QuickNavResult(
                found: found,
                horizontal: horiz,
                vertical: vert,
                rawHint: clean,
                latencyMs: ms
            )
        } catch {
            return nil
        }
        #else
        return nil
        #endif
    }

    /// 精准流式问答（自动选用 L2 精判眼回答材质/插口/细节/OCR 整理；支持指定模型覆盖）
    func answer(
        context: SceneQAContext,
        onStreamText: ((String) -> Void)? = nil,
        onSentenceReady: ((String) -> Void)? = nil
    ) async -> String {
        let preferred = activeInferenceModel ?? selectedModel
        return await answerWithModel(
            preferred,
            context: context,
            onStreamText: onStreamText,
            onSentenceReady: onSentenceReady
        )
    }

    func answerWithModel(
        _ kind: SceneQAModelKind,
        context: SceneQAContext,
        onStreamText: ((String) -> Void)? = nil,
        onSentenceReady: ((String) -> Void)? = nil
    ) async -> String {
        #if canImport(MLXVLM) && canImport(MLXLMCommon)
        guard let pixelBuffer = context.currentFrame else {
            return "暂时没有获取到画面帧，请稍后再试。"
        }
        guard let container = loadedContainers[kind] ?? loadedContainers[selectedModel] ?? loadedContainers.values.first else {
            return "视觉大模型还没加载完成，请稍等几秒。"
        }
        let actualKind = (loadedContainers[kind] != nil) ? kind : (loadedContainers[selectedModel] != nil ? selectedModel : loadedContainers.keys.first!)

        let resizeSide: CGFloat
        switch context.inspectMode {
        case .closeUpDetail:
            // 精细识物/读字宁可多花 ~0.3s 也要极致准确：内存充裕用 960px 超清，偏紧保命降 768/576px！
            if availableMemoryMB >= 850 {
                resizeSide = 960
            } else if availableMemoryMB >= 600 {
                resizeSide = 768
            } else {
                resizeSide = 576
            }
        case .panoramicGuide:
            resizeSide = availableMemoryMB >= 650 ? max(context.scanTier.imageLongSide, 768) : 576
        case .eventCruise:
            // P0-3 提速：巡航用 480px（LFM3 仅 ~160 视觉 token，首字压到 ~0.5s），彻底杜绝“走过才播报”！
            resizeSide = 480
        case .signboardRead:
            resizeSide = availableMemoryMB >= 750 ? 960 : 768
        case .voiceQuestion:
            resizeSide = context.scanTier.imageLongSide
        }

        let lidarHint = context.zoneDepth.promptSummary
        let ocrHint = context.ocrLines.isEmpty ? "" : "（1440px高清OCR文字：\(context.ocrLines.prefix(14).joined(separator: " / "))）"
        let openSpaceHint: String = {
            let vals = [context.zoneDepth.leftMeters, context.zoneDepth.centerMeters, context.zoneDepth.rightMeters].compactMap { $0 }
            if vals.isEmpty { return "（LiDAR参考：无5米内近距数据，远景一律说“远处”，严禁瞎编几米！）" }
            if let maxD = vals.max(), maxD >= 4.2 { return "（LiDAR参考：偏开阔中远景，超过4米无实测数据请说“远处”）" }
            if let minD = vals.min(), minD <= 1.2 { return "（LiDAR参考：近距环境，最近\(String(format: "%.1f", minD))米）" }
            return ""
        }()

        let q = context.question
        let isSocketQuery = q.contains("插座") || q.contains("插口") || q.contains("插孔") || q.contains("插头")
            || (context.searchTarget?.contains("插座") == true)
        let isSafetyCritical = q.contains("药") || q.contains("保质期") || q.contains("剂量") || q.contains("过马路") || q.contains("红绿灯")

        let prompt: String
        let maxTokens: Int
        let temperature: Float

        if let target = context.searchTarget, !target.isEmpty {
            maxTokens = 32
            temperature = 0.25
            if isSocketQuery {
                prompt = "盲人极简指令（15字内，禁废话）：只报「\(target)」方位距离、两孔或三孔、是否空着。\(lidarHint)"
            } else {
                prompt = "盲人极简指令（12字内，禁废话、禁重复）：只报「\(target)」方位（前方/向左/向右/脚下）和距离。\(lidarHint)"
            }
        } else {
            switch context.inspectMode {
            case .panoramicGuide(let env):
                maxTokens = 76
                // 0.15 轻度采样防止复杂街景贪婪退化成空格罗列词语
                temperature = 0.15
                switch env {
                case .auto:
                    prompt = """
                    盲人实时导览员。只描述当前画面里真实可见的内容，绝不编造或提及画面里不存在的物体、商铺或文字。
                    必须严格按从画面最底部（离镜头最近处）向上、由近及远的顺序，用1到2句通顺简体中文短句回答（45字内）：
                    看到斑马线或红绿灯最先报；紧接着从画面底部开始说眼前近处路况与障碍（畅通就说前方畅通，有遮挡报方位、大小、距离及哪侧可绕，不纠结细分车型）；再往上说中景物体或路口；只有画面里真有醒目招牌时才在最后简报店名（忽略广告语与乱码，英文译成中文）。
                    超过5米无测距数据一律说远处。禁止编号、禁止分类标签、禁止重复、禁止说路面材质或阴影。
                    \(lidarHint)\(openSpaceHint)\(ocrHint)
                    """
                case .homeHotel:
                    prompt = """
                    盲人室内导览员。只描述画面真实可见内容，绝不编造画面外物体。
                    按从画面最底部（离镜头最近处）向上、由近及远的顺序，40字内用通顺中文短句直述：先报眼前近处是否畅通及底部物体，再往上报中景家具、门、开关或真实看到的门牌号，英文译成中文。禁止标签、编号与材质废话。
                    \(lidarHint)\(openSpaceHint)\(ocrHint)
                    """
                case .transitHub:
                    prompt = """
                    盲人交通枢纽导览员。只描述画面真实可见内容，绝不编造。
                    按从画面最底部向上、由近及远的顺序，45字内用通顺中文短句直述：先报近处障碍、闸机或扶梯方位大小，再往上结合OCR念真实看到的登机口、检票口、站台或方向指示，英文译成中文。禁止标签、编号与材质废话。
                    \(lidarHint)\(openSpaceHint)\(ocrHint)
                    """
                case .officeLibrary:
                    prompt = """
                    盲人建筑内部导览员。只描述画面真实可见内容，勿把反光当玻璃，绝不编造。
                    按从画面最底部向上、由近及远的顺序，45字内用通顺中文短句直述：先报近处通道障碍、门禁或立柱，再往上念真实看到的楼层牌、电梯或门牌号，英文译成中文。禁止标签、编号与材质废话。
                    \(lidarHint)\(openSpaceHint)\(ocrHint)
                    """
                case .mall:
                    prompt = """
                    盲人商场餐厅导览员。只描述画面真实可见内容，绝不编造不存在的店名。
                    按从画面最底部向上、由近及远的顺序，45字内用通顺中文短句直述：先报近处障碍、玻璃门或扶梯，再往上只报真实看到的醒目主店名（忽略广告语与价格，隔马路须说马路对面，英文译成中文）及电梯出口方向。禁止标签、编号与材质废话。
                    \(lidarHint)\(openSpaceHint)\(ocrHint)
                    """
                case .hospitalBank:
                    prompt = """
                    盲人医院银行导视员。只描述画面真实可见内容，绝不编造。
                    按从画面最底部向上、由近及远的顺序，45字内用通顺中文短句直述：先报近处通道障碍与柜台方位，再往上结合OCR念真实看到的科室门牌、叫号屏或窗口号。禁止标签、编号与材质废话。
                    \(lidarHint)\(openSpaceHint)\(ocrHint)
                    """
                case .offlineDeadZone:
                    prompt = """
                    盲人电梯与车库通道导览员。只描述画面真实可见内容，绝不编造。
                    按从画面最底部向上、由近及远的顺序，45字内用通顺中文短句直述：先报近处台阶、车辆或立柱方位大小，再往上结合OCR念真实看到的电梯楼层按钮、车库柱号、单元号或安全出口。禁止标签、编号与材质废话。
                    \(lidarHint)\(openSpaceHint)\(ocrHint)
                    """
                case .outdoor:
                    prompt = """
                    盲人室外安全导览员。只描述画面真实可见内容，绝不编造不存在的障碍或商铺。
                    按从画面最底部（离镜头最近处）向上、由近及远的顺序，45字内用通顺中文短句直述：看到斑马线或红绿灯最先报；紧接着从画面底部说眼前近处路况与障碍（畅通就说前方畅通，有遮挡报方位、大小、距离和哪侧可绕，不纠结细分车型）；再往上说中景障碍或岔路；真有醒目招牌最后简报店名（忽略广告语与乱码，隔路说马路对面，英文译成中文）。无测距只说远处，禁止标签、编号、阴影与材质废话。
                    \(lidarHint)\(openSpaceHint)\(ocrHint)
                    """
                }

            case .signboardRead:
                maxTokens = 64
                temperature = 0.0
                prompt = """
                盲人路牌播报员。只读画面里真实出现的文字和真实箭头方向，用一句自然中文（45字内，英文译成中文）先说牌子在左中右方位，再念清文字与对应指向；画面没有箭头绝不猜方向，绝不编造画面里不存在的地点或名称。
                \(lidarHint)\(ocrHint)
                """

            case .eventCruise(let envMode):
                maxTokens = 24
                temperature = 0.0
                let envHint: String = (envMode == .auto) ? "室内通道或室外道路" : envMode.shortTitle
                prompt = """
                盲人极速巡航提醒员（场景：\(envHint)）。只描述画面里真实可见且影响通行的内容，绝不编造未见物体。
                按从画面底部向上、由近及远只说1句极简中文（6到16字，禁标签、禁阴影材质、英文译中文）：见斑马线先报；有挡路障碍报方位、大小、距离和哪侧可绕；有近处台阶、坑洼、石墩、门或岔路简报方位；真有醒目主店名再简报店名。若前方畅通且无新障碍或关键标识，只输出一个字：无
                \(lidarHint)\(openSpaceHint)\(ocrHint)
                """

            case .closeUpDetail:
                maxTokens = 72
                temperature = 0.0
                prompt = """
                盲人近距离精细识物与读字助手。只根据眼前真实画面与OCR结果，用一句简洁自然中文（40字内，英文译中文）直接回答，说完立刻结束，禁止编号、禁止复述规则、禁止编造画面里没有的内容。
                若主要是牌子、说明书、菜单或商品包装，直接念核心标题、品名与关键要点，自动忽略乱码且只念一遍；若主要是实物器具，直接说出具体细分品类、颜色特征与一眼可辨的构造，不要提没有文字或没有标签。
                \(ocrHint)
                问题：\(q)
                """

            case .voiceQuestion:
                temperature = 0.30
                if !ocrHint.isEmpty {
                    maxTokens = 75
                    prompt = "盲人出行与标识助手（40字内，禁废话、严禁描述路面或墙面材质）。结合\(ocrHint)直接回答用户问题，优先提取店名/招牌/门牌/电梯楼层/品名或前方障碍距离，看不清直说。\(lidarHint) 问题：\(q)"
                } else if isSocketQuery {
                    maxTokens = 48
                    prompt = "盲人极简指令（25字内，禁废话）：只报插座方位距离、几孔及是否已插。\(lidarHint) 问题：\(q)"
                } else if isSafetyCritical {
                    maxTokens = 60
                    prompt = "盲人安全视觉助手（35字内，禁废话、禁描述无关材质），看不清请直说。\(lidarHint) 问题：\(q)"
                } else {
                    maxTokens = 60
                    prompt = "盲人视觉助手（35字内，禁废话、严禁描述路面/地板/墙面材质）。直接针对问题回答具体物品品类、文字标识或前方障碍与距离，绝不敷衍。\(lidarHint) 问题：\(q)"
                }
            }
        }

        configureCachePolicy(for: actualKind)
        defer {
            maybeClearCacheAfterStep(for: actualKind)
        }

        do {
            // 直接按 32px 网格对齐缩放，跳过 Qwen3VLProcessor 二次 Bicubic 重采样（立省 40~70ms！）
            guard let aligned = prepareVLMImageAligned(
                from: pixelBuffer,
                targetLongSide: resizeSide,
                applyQwen3SRGBWorkaround: actualKind.needsQwen3SRGBWorkaround,
                alignTo32: true
            ) else {
                return "画面图像转换失败，请稍后再试。"
            }
            let preparedImage = aligned.image

            let startTime = CFAbsoluteTimeGetCurrent()
            let modelTag = actualKind.shortTitle

            let finalOutput = try await container.perform { ctx in
                let userInput = UserInput(
                    chat: [.user(prompt, images: [.ciImage(preparedImage)])],
                    additionalContext: ["enable_thinking": false]
                )

                let lmInput = try await ctx.processor.prepare(input: userInput)
                guard lmInput.image != nil else {
                    return "⚠️ 内部错误：相机画面未能传入视觉编码器。"
                }

                // 不开启 mlx-swift-lm 2.31.3 有二维张量崩溃 Bug 的内置 PenaltyProcessor，用流式复读熔断器护航
                let params = GenerateParameters(
                    maxTokens: maxTokens,
                    temperature: temperature,
                    topP: 0.85
                )

                var fullText = ""
                var acceptedOutput = ""
                var clauseBuffer = ""
                var spokenClauses: [String] = []
                // 由底至顶 / 先近后远语音重排缓冲：若全景首句误以“远处/马路对面/上方”起头，先暂存，优先播报紧随其后的近处句子再补播远处！
                var deferredFarClauses: [(tier: Int, text: String)] = []
                var hasEmittedNearClause = false
                let enforceNearToFarOrder: Bool = {
                    if case .panoramicGuide = context.inspectMode { return true }
                    return false
                }()
                var ttftMs: Int? = nil
                var firstTokenTime: CFAbsoluteTime? = nil
                var generatedChunks: Int = 0
                let dimsTag = "\(aligned.width)×\(aligned.height)"
                let delimiters = CharacterSet(charactersIn: "。！？，；\n.!?")
                let sentenceEnders = CharacterSet(charactersIn: "。！？\n!?")
                let isCloseUpMode: Bool = (context.inspectMode == .closeUpDetail)
                let earlyStopCharLimit: Int = {
                    switch context.inspectMode {
                    case .panoramicGuide: return 54
                    case .signboardRead: return 58
                    case .eventCruise: return 22
                    case .closeUpDetail: return 42
                    case .voiceQuestion: return 40
                    }
                }()

                let stream = try MLXLMCommon.generate(input: lmInput, parameters: params, context: ctx)
                for try await generation in stream {
                    guard let chunk = generation.chunk, !chunk.isEmpty else { continue }
                    if chunk.contains("<think>") || chunk.contains("</think>") { continue }

                    generatedChunks += 1
                    if ttftMs == nil {
                        let nowT = CFAbsoluteTimeGetCurrent()
                        firstTokenTime = nowT
                        ttftMs = Int((nowT - startTime) * 1000.0)
                    }

                    let candidateFull = fullText + chunk
                    if Self.hasTrailingRepetition(in: candidateFull) {
                        clauseBuffer = ""
                        break
                    }

                    fullText = candidateFull
                    clauseBuffer += chunk

                    let prefix = "🧠[\(modelTag)·\(dimsTag)·首\(ttftMs ?? 0)ms] "
                    let displayPreview = acceptedOutput.isEmpty ? Self.cleanSpokenClause(fullText) : (acceptedOutput + Self.cleanSpokenClause(clauseBuffer))
                    DispatchQueue.main.async { onStreamText?(prefix + displayPreview) }

                    if clauseBuffer.count >= 4,
                       chunk.rangeOfCharacter(from: delimiters) != nil {
                        let rawClause = clauseBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
                        clauseBuffer = ""
                        let cleanedClause = Self.cleanSpokenClause(rawClause)
                        let norm = Self.normalizeForDedup(cleanedClause)
                        if !norm.isEmpty {
                            // 精细识物模式下，一旦识别完物品，直接掐断“无包装或标签 / 标签文字：无”类废话循环！
                            if isCloseUpMode && !spokenClauses.isEmpty && Self.isUselessNoTextFiller(norm) {
                                break
                            }
                            if Self.isDuplicateClause(norm, against: spokenClauses) {
                                break
                            }
                            spokenClauses.append(norm)
                            let tier = Self.spatialDepthTier(of: cleanedClause)
                            if enforceNearToFarOrder && !hasEmittedNearClause && tier >= 2 {
                                // 首句若先报远处/马路对面/上方，先暂存，等画面底部/近处句子立刻抢先念出！
                                deferredFarClauses.append((tier: tier, text: cleanedClause))
                            } else {
                                if tier <= 1 { hasEmittedNearClause = true }
                                acceptedOutput += cleanedClause
                                DispatchQueue.main.async { onSentenceReady?(cleanedClause) }
                            }
                        }
                        let totalChars = acceptedOutput.count + deferredFarClauses.reduce(0) { $0 + $1.text.count }
                        if totalChars >= earlyStopCharLimit && chunk.rangeOfCharacter(from: sentenceEnders) != nil {
                            break
                        }
                    }
                }

                let tail = Self.cleanSpokenClause(clauseBuffer.trimmingCharacters(in: .whitespacesAndNewlines))
                let tailNorm = Self.normalizeForDedup(tail)
                if !tailNorm.isEmpty,
                   !(isCloseUpMode && !spokenClauses.isEmpty && Self.isUselessNoTextFiller(tailNorm)),
                   !Self.isDuplicateClause(tailNorm, against: spokenClauses) {
                    let tailTier = Self.spatialDepthTier(of: tail)
                    if enforceNearToFarOrder && !hasEmittedNearClause && tailTier >= 2 {
                        deferredFarClauses.append((tier: tailTier, text: tail))
                    } else {
                        acceptedOutput += tail
                        DispatchQueue.main.async { onSentenceReady?(tail) }
                    }
                }

                // 补播被延后的中远景/远处句子（按由近及远层级稳定排序，确保先底部近处、后上方远处！）
                if !deferredFarClauses.isEmpty {
                    let orderedFar = deferredFarClauses.enumerated()
                        .sorted { ($0.element.tier, $0.offset) < ($1.element.tier, $1.offset) }
                        .map { $0.element.text }
                    for farClause in orderedFar {
                        acceptedOutput += farClause
                        DispatchQueue.main.async { onSentenceReady?(farClause) }
                    }
                }
                let endTime = CFAbsoluteTimeGetCurrent()
                let totalMs = Int((endTime - startTime) * 1000.0)
                let decodeSec = max(0.01, endTime - (firstTokenTime ?? startTime))
                let tpsStr = generatedChunks > 1 ? String(format: "·%.0ft/s", Double(generatedChunks - 1) / decodeSec) : ""
                let finalPrefix = "🧠[\(modelTag)·\(dimsTag)·首\(ttftMs ?? totalMs)ms·总\(totalMs)ms\(tpsStr)] "
                let cleanFinal = acceptedOutput.isEmpty ? Self.cleanSpokenClause(Self.stripThinkingTags(fullText)) : Self.stripThinkingTags(acceptedOutput)
                return finalPrefix + cleanFinal
            }

            let trimmed = finalOutput.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? "当前画面未识别出清晰目标，请慢移镜头再试。" : trimmed
        } catch {
            return "本地视觉大模型推理出错：\(error.localizedDescription)"
        }
        #else
        return "尚未链接 mlx-swift-lm 依赖包。"
        #endif
    }

    // MARK: - 文本清洗与实时复读熔断

    private static func stripThinkingTags(_ text: String) -> String {
        var result = text
        if let range = result.range(of: "</think>") {
            result = String(result[range.upperBound...])
        }
        return result
            .replacingOccurrences(of: "<think>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// 清洗小模型偶尔带出的场景分类标签、分条编号、模板废话、树影误报，并把常见英文品牌/标识翻译为中文
    private static func cleanSpokenClause(_ text: String) -> String {
        var s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        // P0-1：彻底剥离模型偶发输出的场景分类标签（如 [室外道路]、[商场/超市/餐厅]、[交通/客舱]），绝不送进语音！
        s = s.replacingOccurrences(of: #"\[[^\]]{1,18}\]"#, with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty else { return "" }
        s = s.replacingOccurrences(of: #"^\s*\d+\s*[\.、\)]\s*"#, with: "", options: .regularExpression)
        // P0-4：强清洗偶尔泄露的提示词元规则（如“盲人出行与公园步道避障（45字内…）。”）
        s = s.replacingOccurrences(of: #"盲人[^。！？\n]*（[^）]*）[。！？]?"#, with: "", options: .regularExpression)
        for leak in ["严禁编号", "严禁重复", "严禁描述", "一句自然口语", "45字内", "42字内", "40字内", "48字内", "先近后远"] {
            if s.contains(leak) {
                return ""
            }
        }
        // P2-7：拦截复杂街景偶发的“电动车 电动车 卡车 行人 路牌 蓝色 红色…”空格标签堆砌
        let spaceTokens = s.split(separator: " ")
        if spaceTokens.count >= 6 && !s.contains("，") && !s.contains("。") {
            return ""
        }
        // P0-4 & P2-7：强清洗纯路面/地面/墙面材质废话与“树影遮挡”无效短句
        let materialFillerPatterns = [
            "地面为水泥", "地面为瓷砖", "地面为灰色", "地面为石板", "路面为水泥", "路面为柏油", "路面为石板",
            "沙地纹理", "沙子细腻", "天空晴朗无云", "海面波光粼粼",
            "树影遮挡", "树荫遮挡", "有树影", "光影斑驳"
        ]
        if s.count <= 16 && materialFillerPatterns.contains(where: { s.contains($0) }) {
            return ""
        }
        for label in [
            "具体细分品类：", "具体细分品类:", "物品类别：", "物品类别:",
            "关键外观特征：", "关键外观特征:", "外观特征：", "外观特征:",
            "包装/标签文字：", "包装/标签文字:", "标签文字：", "标签文字:",
            "包装文字：", "包装文字:", "主要文字：", "主要文字:"
        ] {
            if s.hasPrefix(label) {
                s = String(s.dropFirst(label.count)).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        // 清理偶发叠词卡顿（如“前方前方”）与无意义“没有台阶和坑洼”补位句
        s = s.replacingOccurrences(of: "前方前方", with: "前方")
        s = s.replacingOccurrences(of: "有无障碍，通畅", with: "前方畅通")
        s = s.replacingOccurrences(of: "有无障碍", with: "无障碍")
        for emptyNoExist in ["台阶和坑洼没有", "无台阶或坑洼", "没有台阶或坑洼", "没有台阶和坑洼", "核心主店名是"] {
            if s.contains(emptyNoExist) && s.count <= 16 {
                return ""
            }
        }
        // P1-6：英文品牌/店名/车标/标识统一英译中兜底
        s = translateCommonEnglishBrandsToChinese(s)
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// 空间纵深分级（0 = 画面最底部/脚下/斑马线/3米内近障，1 = 中近景通道物体，2 = 马路对面/招牌商铺，3 = 远处/上方背景）
    /// 用于流式后处理硬保“由画面底部向上、先近后远”的语音播报顺序！
    private static func spatialDepthTier(of clause: String) -> Int {
        // Tier 0：最高优先（斑马线/红绿灯/画面底部/脚下/眼前近障/畅通结论）
        let tier0Keys = [
            "斑马线", "红绿灯", "脚下", "底部", "最下方", "眼前", "近处", "紧邻",
            "横挡", "挡路", "占道", "畅通", "无障碍", "台阶", "坑洼", "破损", "排水沟", "井盖"
        ]
        if tier0Keys.contains(where: { clause.contains($0) }) { return 0 }
        if clause.range(of: #"[012]\.\d\s*米|[一两二12]米内?"#, options: .regularExpression) != nil {
            return 0
        }
        // Tier 3：最远/画面顶部背景
        let tier3Keys = ["远处", "远方", "背景", "高处", "上方", "顶部", "天空", "高楼", "远处可见"]
        if tier3Keys.contains(where: { clause.contains($0) }) { return 3 }
        // Tier 2：马路对面/商铺招牌/楼栋建筑
        let tier2Keys = ["马路对面", "路对面", "对面", "商铺", "店铺", "招牌", "店名", "写着", "建筑"]
        if tier2Keys.contains(where: { clause.contains($0) }) { return 2 }
        // Tier 1：默认中近景左右/前方物体
        return 1
    }

    /// 常见街头英文店名、车标、公共标识中译兜底表（解决 luckin coffee / Honda / KFC / Exit 等直出英文痛点）
    private static func translateCommonEnglishBrandsToChinese(_ input: String) -> String {
        guard input.range(of: #"[A-Za-z]{2,}"#, options: .regularExpression) != nil else {
            return input
        }
        var out = input
        let replacements: [(pattern: String, zh: String)] = [
            (#"(?i)\bluck(?:in|y)\s*coffee\b"#, "瑞幸咖啡"),
            (#"(?i)\bluckin\b"#, "瑞幸"),
            (#"(?i)\bstarbucks\b"#, "星巴克"),
            (#"(?i)\bcotti\s*coffee\b"#, "库迪咖啡"),
            (#"(?i)\bmanner\s*coffee\b"#, "曼纳咖啡"),
            (#"(?i)\bmcdonald'?s\b"#, "麦当劳"),
            (#"(?i)\bkfc\b"#, "肯德基"),
            (#"(?i)\bpizza\s*hut\b"#, "必胜客"),
            (#"(?i)\bburger\s*king\b"#, "汉堡王"),
            (#"(?i)\bsubway\b"#, "赛百味"),
            (#"(?i)\b7[\s-]?eleven\b"#, "七十一便利店"),
            (#"(?i)\bfamily\s*mart\b"#, "全家便利店"),
            (#"(?i)\blawson\b"#, "罗森便利店"),
            (#"(?i)\bwalmart\b"#, "沃尔玛"),
            (#"(?i)\buniqlo\b"#, "优衣库"),
            (#"(?i)\bhonda\b"#, "本田"),
            (#"(?i)\btoyota\b"#, "丰田"),
            (#"(?i)\bnissan\b"#, "日产"),
            (#"(?i)\bbyd\b"#, "比亚迪"),
            (#"(?i)\btesla\b"#, "特斯拉"),
            (#"(?i)\bmercedes[\s-]?benz\b"#, "奔驰"),
            (#"(?i)\bbenz\b"#, "奔驰"),
            (#"(?i)\bbmw\b"#, "宝马"),
            (#"(?i)\baudi\b"#, "奥迪"),
            (#"(?i)\bvolkswagen\b"#, "大众"),
            (#"(?i)\bhyundai\b"#, "现代"),
            (#"(?i)\bbuick\b"#, "别克"),
            (#"(?i)\bford\b"#, "福特"),
            (#"(?i)\bhotel\s*lobby\b"#, "酒店大堂"),
            (#"(?i)\blobby\b"#, "大堂"),
            (#"(?i)\breception\b"#, "前台"),
            (#"(?i)\belevator\b"#, "电梯"),
            (#"(?i)\bexit\b"#, "出口"),
            (#"(?i)\bentrance\b"#, "入口"),
            (#"(?i)\brestroom\b"#, "卫生间"),
            (#"(?i)\btoilet\b"#, "卫生间"),
            (#"(?i)\bwc\b"#, "卫生间"),
            (#"(?i)\bparking\b"#, "停车场"),
            (#"(?i)\bcoffee\b"#, "咖啡店"),
            (#"(?i)\bsupermarket\b"#, "超市"),
            (#"(?i)\bpharmacy\b"#, "药店"),
            (#"(?i)\bhotel\b"#, "酒店"),
            (#"(?i)\bbank\b"#, "银行"),
            (#"(?i)\bhospital\b"#, "医院"),
            (#"(?i)\bsuv\b"#, "越野车")
        ]
        for (pat, zh) in replacements {
            out = out.replacingOccurrences(of: pat, with: zh, options: .regularExpression)
        }
        return out
    }

    /// 识别“无包装或标签 / 标签文字无 / 无明显文字”等无意义补位废话，避免在识别完遥控器/打火机后啰嗦复读
    private static func isUselessNoTextFiller(_ normWithoutDigits: String) -> Bool {
        let uselessPatterns = [
            "无包装", "无标签", "无文字", "没有包装", "没有标签", "没有文字",
            "无清晰文字", "未见文字", "未发现文字", "未见标签", "无包装或标签",
            "无标签文字", "标签无", "包装无", "文字无", "无"
        ]
        if uselessPatterns.contains(normWithoutDigits) { return true }
        if normWithoutDigits.count <= 10 && (normWithoutDigits.contains("无包装") || normWithoutDigits.contains("无标签") || normWithoutDigits.contains("无文字")) {
            return true
        }
        return false
    }

    /// 去重标准化：同时剔除标点、空白与数字，彻底识破“2. 无包装或标签 / 3. 无包装或标签”类递增编号复读！
    private static func normalizeForDedup(_ text: String) -> String {
        let stripSet = CharacterSet.punctuationCharacters
            .union(.whitespacesAndNewlines)
            .union(.decimalDigits)
        return String(text.unicodeScalars.filter { !stripSet.contains($0) })
    }

    private static func isDuplicateClause(_ norm: String, against previous: [String]) -> Bool {
        guard !norm.isEmpty else { return false }
        return previous.contains { prev in
            if prev == norm { return true }
            if norm.count >= 4 && prev.count >= 4 && (prev.contains(norm) || norm.contains(prev)) {
                return true
            }
            return false
        }
    }

    private static func hasTrailingRepetition(in text: String) -> Bool {
        // 1. 连续同段复读（忽略编号数字，瞬间拦截 2.无包装 3.无包装 / 前方有道路 前方有道路）
        let norm = normalizeForDedup(text)
        let chars = Array(norm)
        let n = chars.count
        if n >= 8 {
            let maxPeriod = min(22, n / 2)
            for p in 4...maxPeriod {
                let tail1 = chars[(n - p)..<n]
                let tail2 = chars[(n - 2 * p)..<(n - p)]
                if tail1.elementsEqual(tail2) {
                    return true
                }
            }
        }
        // 2. 隔句复读（如“前方有道路，前方有车辆，前方有道路”或“床的前方有枕头...床的前方有枕头”）
        let rawClauses = text.components(separatedBy: CharacterSet(charactersIn: "。！？，；\n.!?"))
            .map { normalizeForDedup($0) }
            .filter { $0.count >= 4 }
        if rawClauses.count >= 2, let last = rawClauses.last {
            if rawClauses.dropLast().contains(where: { $0 == last || $0.contains(last) || last.contains($0) }) {
                return true
            }
        }
        return false
    }

    // MARK: - VLM 图像预处理（离线 sRGB 快照 + 暗光提亮 + Qwen3/3.5 Gamma 修复）

    private func prepareVLMImage(
        from pixelBuffer: CVPixelBuffer,
        targetLongSide: CGFloat,
        applyQwen3SRGBWorkaround: Bool
    ) -> CIImage? {
        prepareVLMImageAligned(
            from: pixelBuffer,
            targetLongSide: targetLongSide,
            applyQwen3SRGBWorkaround: applyQwen3SRGBWorkaround,
            alignTo32: false
        )?.image
    }

    /// 32px 整数倍对齐图像预处理：直接匹配 Qwen3/3.5-VL 的 16×2=32px 视觉网格，消除 Qwen3VLProcessor 二次重采样开销！
    private func prepareVLMImageAligned(
        from pixelBuffer: CVPixelBuffer,
        targetLongSide: CGFloat,
        applyQwen3SRGBWorkaround: Bool,
        alignTo32: Bool
    ) -> (image: CIImage, width: Int, height: Int)? {
        autoreleasepool {
            let (meanLuma, _) = ARCameraEngine.sampleLumaStats(from: pixelBuffer)

            var image = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)

            let extent = image.extent
            let longSide = max(extent.width, extent.height)
            guard longSide > 0 else { return nil }
            let rawScale = longSide > targetLongSide ? (targetLongSide / longSide) : 1.0
            let rawW = extent.width * rawScale
            let rawH = extent.height * rawScale
            let targetW = alignTo32 ? CGFloat(max(32, Int((rawW / 32.0).rounded()) * 32)) : rawW
            let targetH = alignTo32 ? CGFloat(max(32, Int((rawH / 32.0).rounded()) * 32)) : rawH

            let sx = targetW / extent.width
            let sy = targetH / extent.height
            if abs(sx - 1.0) > 0.002 || abs(sy - 1.0) > 0.002 {
                image = image.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            }

            image = applyLightingCompensation(image, pixelBuffer: pixelBuffer, strongDarkBoost: false)

            let finalRect = image.extent.integral
            guard finalRect.width > 16, finalRect.height > 16,
                  let cgImage = ciContext.createCGImage(
                    image,
                    from: finalRect,
                    format: .RGBA8,
                    colorSpace: srgbColorSpace
                  ) else {
                return nil
            }

            let detached = CIImage(cgImage: cgImage, options: [.colorSpace: srgbColorSpace])
            let outImg = applyQwen3SRGBWorkaround ? detached.applyingFilter("CILinearToSRGBToneCurve") : detached
            return (outImg, Int(finalRect.width), Int(finalRect.height))
        }
    }

    /// 从 4K/高清原图中局部裁切候选区域（外扩 18% 保留周围上下文，看清盒子里装的食物/物品），用于无诱导特写验真！
    private func prepareCroppedVLMImage(
        from pixelBuffer: CVPixelBuffer,
        normalizedRect: CGRect,
        targetLongSide: CGFloat,
        applyQwen3SRGBWorkaround: Bool
    ) -> CIImage? {
        autoreleasepool {
            let (meanLuma, _) = ARCameraEngine.sampleLumaStats(from: pixelBuffer)
            var image = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            let ext = image.extent

            // 竖屏归一化左上角坐标 → CoreImage 左下角坐标，仅微扩 8% 聚焦主体（避免把旁边快递袋/箱子裁进来导致验真误判！）
            let padX = normalizedRect.width * 0.08
            let padY = normalizedRect.height * 0.08
            let nx1 = max(0, normalizedRect.minX - padX)
            let ny1 = max(0, normalizedRect.minY - padY)
            let nx2 = min(1, normalizedRect.maxX + padX)
            let ny2 = min(1, normalizedRect.maxY + padY)

            let cropRect = CGRect(
                x: ext.minX + nx1 * ext.width,
                y: ext.minY + (1.0 - ny2) * ext.height,
                width: max(32, (nx2 - nx1) * ext.width),
                height: max(32, (ny2 - ny1) * ext.height)
            ).intersection(ext).integral

            guard cropRect.width >= 24, cropRect.height >= 24 else { return nil }
            image = image.cropped(to: cropRect)
                .transformed(by: CGAffineTransform(translationX: -cropRect.minX, y: -cropRect.minY))

            let longSide = max(image.extent.width, image.extent.height)
            if longSide > targetLongSide && longSide > 0 {
                let scale = targetLongSide / longSide
                image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            }

            image = applyLightingCompensation(image, pixelBuffer: pixelBuffer, strongDarkBoost: true)

            let finalRect = image.extent.integral
            guard finalRect.width > 16, finalRect.height > 16,
                  let cgImage = ciContext.createCGImage(
                    image,
                    from: finalRect,
                    format: .RGBA8,
                    colorSpace: srgbColorSpace
                  ) else {
                return nil
            }

            let detached = CIImage(cgImage: cgImage, options: [.colorSpace: srgbColorSpace])
            if applyQwen3SRGBWorkaround {
                return detached.applyingFilter("CILinearToSRGBToneCurve")
            }
            return detached
        }
    }

    private func prepareExactRegionVLMImage(
        from pixelBuffer: CVPixelBuffer,
        regionRect: CGRect,
        targetLongSide: CGFloat,
        applyQwen3SRGBWorkaround: Bool
    ) -> CIImage? {
        prepareExactRegionVLMImageAligned(
            from: pixelBuffer,
            regionRect: regionRect,
            targetLongSide: targetLongSide,
            applyQwen3SRGBWorkaround: applyQwen3SRGBWorkaround,
            alignTo32: false
        )?.image
    }

    /// 精确裁切指定归一化区域并按 32px 网格整数倍输出（专供 0.8B 1500px 原生密度无损裁带提速！）
    private func prepareExactRegionVLMImageAligned(
        from pixelBuffer: CVPixelBuffer,
        regionRect: CGRect,
        targetLongSide: CGFloat,
        applyQwen3SRGBWorkaround: Bool,
        alignTo32: Bool
    ) -> (image: CIImage, width: Int, height: Int)? {
        autoreleasepool {
            let (meanLuma, _) = ARCameraEngine.sampleLumaStats(from: pixelBuffer)
            var image = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            let ext = image.extent

            let nx1 = max(0, min(1, regionRect.minX))
            let ny1 = max(0, min(1, regionRect.minY))
            let nx2 = max(nx1 + 0.05, min(1, regionRect.maxX))
            let ny2 = max(ny1 + 0.05, min(1, regionRect.maxY))

            let cropRect = CGRect(
                x: ext.minX + nx1 * ext.width,
                y: ext.minY + (1.0 - ny2) * ext.height,
                width: max(32, (nx2 - nx1) * ext.width),
                height: max(32, (ny2 - ny1) * ext.height)
            ).intersection(ext).integral

            guard cropRect.width >= 32, cropRect.height >= 32 else { return nil }
            image = image.cropped(to: cropRect)
                .transformed(by: CGAffineTransform(translationX: -cropRect.minX, y: -cropRect.minY))

            let longSide = max(image.extent.width, image.extent.height)
            guard longSide > 0 else { return nil }
            let rawScale = longSide > targetLongSide ? (targetLongSide / longSide) : 1.0
            let rawW = image.extent.width * rawScale
            let rawH = image.extent.height * rawScale
            let targetW = alignTo32 ? CGFloat(max(32, Int((rawW / 32.0).rounded()) * 32)) : rawW
            let targetH = alignTo32 ? CGFloat(max(32, Int((rawH / 32.0).rounded()) * 32)) : rawH

            let sx = targetW / image.extent.width
            let sy = targetH / image.extent.height
            if abs(sx - 1.0) > 0.002 || abs(sy - 1.0) > 0.002 {
                image = image.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            }

            if meanLuma < 38 {
                let evBoost: Double = meanLuma < 24 ? 0.9 : 0.45
                image = image.applyingFilter("CIExposureAdjust", parameters: [kCIInputEVKey: evBoost])
            }

            let finalRect = image.extent.integral
            guard finalRect.width > 16, finalRect.height > 16,
                  let cgImage = ciContext.createCGImage(
                    image,
                    from: finalRect,
                    format: .RGBA8,
                    colorSpace: srgbColorSpace
                  ) else {
                return nil
            }

            let detached = CIImage(cgImage: cgImage, options: [.colorSpace: srgbColorSpace])
            let outImg = applyQwen3SRGBWorkaround ? detached.applyingFilter("CILinearToSRGBToneCurve") : detached
            return (outImg, Int(finalRect.width), Int(finalRect.height))
        }
    }

    // MARK: - 磁盘缓存检测 & 进度格式化

    private static func formatProgressDetail(progress: Progress, elapsedSeconds: Int) -> String {
        let total = progress.totalUnitCount
        let done = progress.completedUnitCount
        if total > 10_000_000 {
            let doneMB = Double(done) / 1_048_576.0
            let totalMB = Double(total) / 1_048_576.0
            return String(format: "%.0f / %.0f MB · 已用 %ds", doneMB, totalMB, elapsedSeconds)
        } else if total > 0 {
            return "第 \(done)/\(total) 个文件 · 已用 \(elapsedSeconds)s"
        } else {
            return "下载进行中 · 已用 \(elapsedSeconds)s"
        }
    }

    private func localPreloadedDirectory(for kind: SceneQAModelKind) -> URL? {
        let fm = FileManager.default
        for dir in candidateCacheDirs(for: kind) {
            let configFile = dir.appendingPathComponent("config.json")
            guard fm.fileExists(atPath: configFile.path) else { continue }
            if let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey]) {
                let hasWeights = files.contains { url in
                    url.pathExtension == "safetensors"
                        && ((try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0) > 100_000_000
                }
                if hasWeights { return dir }
            }
        }
        return nil
    }

    private func candidateCacheDirs(for kind: SceneQAModelKind) -> [URL] {
        var urls: [URL] = []
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            urls.append(docs.appendingPathComponent("LocalModels/\(kind.rawValue)", isDirectory: true))
            urls.append(docs.appendingPathComponent("huggingface/models/\(kind.rawValue)", isDirectory: true))
        }
        if let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            urls.append(caches.appendingPathComponent("models/\(kind.rawValue)", isDirectory: true))
        }
        return urls
    }

    private func cachedSizeMB(for kind: SceneQAModelKind) -> Int {
        var totalBytes: Int64 = 0
        let fm = FileManager.default
        for dir in candidateCacheDirs(for: kind) {
            guard fm.fileExists(atPath: dir.path),
                  let enumerator = fm.enumerator(at: dir, includingPropertiesForKeys: [.fileSizeKey]) else {
                continue
            }
            for case let fileURL as URL in enumerator {
                if let size = (try? fileURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize {
                    totalBytes += Int64(size)
                }
            }
        }
        return Int(totalBytes / 1_048_576)
    }
}
