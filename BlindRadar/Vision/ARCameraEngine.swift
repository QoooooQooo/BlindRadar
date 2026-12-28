import Foundation
import ARKit
import AVFoundation
import CoreVideo
import simd

/// LiDAR 竖屏三区（左 / 正前 / 右）实时障碍物距离快照
struct LiDARZoneDepth: Equatable {
    let leftMeters: Float?
    let centerMeters: Float?
    let rightMeters: Float?

    var nearestObstacle: (zone: String, meters: Float)? {
        let candidates: [(String, Float?)] = [
            ("左侧", leftMeters),
            ("正前方", centerMeters),
            ("右侧", rightMeters)
        ]
        return candidates
            .compactMap { z, d in d.map { (z, $0) } }
            .min(by: { $0.1 < $1.1 })
    }

    var promptSummary: String {
        var parts: [String] = []
        if let l = leftMeters { parts.append(String(format: "左侧%.1f米", l)) }
        if let c = centerMeters { parts.append(String(format: "正前方%.1f米", c)) }
        if let r = rightMeters { parts.append(String(format: "右侧%.1f米", r)) }
        guard !parts.isEmpty else { return "" }
        return "（LiDAR最近表面测距：" + parts.joined(separator: "，") + "。安全铁律：LiDAR只能测0.5~4.5米内的最近实体表面如玻璃窗/栏杆/墙，若透过窗户或阳台看到室外远处大楼或天空，严禁把该近距离套给室外远景，应如实说明前方近处是玻璃窗或栏杆，窗外是室外远处）"
    }
}

/// ARKit + LiDAR 实时视觉采集、3D 空间反投影、自动弱光补光与防撞深度护盾引擎
final class ARCameraEngine: NSObject, FrameSource, ARSessionDelegate {
    let session = ARSession()
    var onFrame: ((CameraFramePacket) -> Void)?
    var onTrackingStatusChanged: ((ARFrame.WorldMappingStatus, ARCamera.TrackingState) -> Void)?

    private(set) var isLiDARSupported: Bool = false
    private(set) var isMeshReconstructionSupported: Bool = false
    private(set) var isMeshReconstructionEnabled: Bool = false
    private(set) var isRunning: Bool = false
    private(set) var isTorchOn: Bool = false
    private(set) var loadedPersistedWorldMap: Bool = false
    private(set) var lastWorldMappingStatus: ARFrame.WorldMappingStatus = .notAvailable
    private(set) var lastTrackingState: ARCamera.TrackingState = .notAvailable

    /// Phase 0 (F10): ARSession 回调移出主线程，避免 60FPS 深度/亮度采样挤占 SwiftUI 与 TTS 主线程
    private let arDelegateQueue = DispatchQueue(label: "com.jack.blindradar.arkit", qos: .userInteractive)

    /// Phase 0 (P0.3): 线程安全追踪 ARKit 真实地面高度 (floorY) 与竖直墙面平面（供几何先验与地面射线求交使用）
    private let planeLock = NSLock()
    private var floorPlanes: [UUID: (y: Float, area: Float)] = [:]
    private var horizontalPlanes: [UUID: (y: Float, area: Float)] = [:]
    private var verticalPlanes: [UUID: (center: SIMD3<Float>, normal: SIMD3<Float>, extent: SIMD2<Float>)] = [:]

    private static var savedWorldMapURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let dir = docs.appendingPathComponent("SavedRooms", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("default_room.arworldmap")
    }

    var hasSavedWorldMap: Bool {
        FileManager.default.fileExists(atPath: Self.savedWorldMapURL.path)
    }

    override init() {
        super.init()
        session.delegateQueue = arDelegateQueue
        session.delegate = self
        isLiDARSupported = ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth)
            || ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
        isMeshReconstructionSupported = ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification)
            || ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh)
    }

    func start() {
        guard !isRunning else { return }
        // 盲人零误导模式：每次启动永远建立全新本地坐标系，绝不自动加载其他房间的旧 ARWorldMap 导致重定位卡死与跨房漂移！
        runSession(useSavedWorldMap: false)
    }

    /// 清空旧空间坐标系与锚点，重新启动全新 ARKit 会话（用于“重新扫描”整个房间）
    func restartFreshSession() {
        deleteSavedWorldMap()
        runSession(useSavedWorldMap: false)
    }

    /// 动态开关 ARKit LiDAR 实时 3D 房间网格建模（不清空已有锚点与追踪）
    func setMeshReconstruction(enabled: Bool) {
        guard isMeshReconstructionSupported, isMeshReconstructionEnabled != enabled else { return }
        isMeshReconstructionEnabled = enabled
        guard isRunning else { return }
        let config = buildConfiguration(useSavedWorldMap: false)
        session.run(config, options: [])
    }

    private func runSession(useSavedWorldMap: Bool) {
        planeLock.lock()
        floorPlanes.removeAll()
        horizontalPlanes.removeAll()
        verticalPlanes.removeAll()
        planeLock.unlock()

        let config = buildConfiguration(useSavedWorldMap: useSavedWorldMap)
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        isRunning = true
    }

    private func buildConfiguration(useSavedWorldMap: Bool) -> ARWorldTrackingConfiguration {
        let config = ARWorldTrackingConfiguration()

        // 严格锁定 1080p（1920x1080）防 Jetsam OOM 闪退：
        // 相比 4K 可直省 ~150MB 显存/缓冲池，且对 608px VLM 与 2x 远景裁切依然 100% 无损够用！
        let formats = ARWorldTrackingConfiguration.supportedVideoFormats
        let preferred1080 = formats.filter { $0.imageResolution.width <= 1920 && $0.imageResolution.height <= 1440 }
        if let best = (preferred1080.isEmpty ? formats : preferred1080).sorted(by: { a, b in
            let areaA = a.imageResolution.width * a.imageResolution.height
            let areaB = b.imageResolution.width * b.imageResolution.height
            if areaA != areaB { return areaA > areaB }
            return a.framesPerSecond > b.framesPerSecond
        }).first {
            config.videoFormat = best
        }

        // 同时请求原始瞬时深度（.sceneDepth，移动时零时间滞后，防止行走时深度与位姿错帧导致 3D 锚点漂移！）
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics.insert(.sceneDepth)
        } else if ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
            config.frameSemantics.insert(.smoothedSceneDepth)
        }

        if isMeshReconstructionEnabled {
            if ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification) {
                config.sceneReconstruction = .meshWithClassification
            } else if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
                config.sceneReconstruction = .mesh
            }
        }

        // 开启水平+垂直平面约束（地板/桌面/墙面），可将人物室内走动时的 ARKit SLAM 视觉惯导漂移降低一个数量级！
        config.planeDetection = [.horizontal, .vertical]
        config.isLightEstimationEnabled = false

        if useSavedWorldMap {
            loadedPersistedWorldMap = false
            if let worldMap = loadSavedWorldMap() {
                config.initialWorldMap = worldMap
                loadedPersistedWorldMap = true
                print("[ARCameraEngine] 已载入持久化 ARWorldMap（含 \(worldMap.anchors.count) 个锚点）")
            }
        }
        return config
    }

    private func loadSavedWorldMap() -> ARWorldMap? {
        guard let data = try? Data(contentsOf: Self.savedWorldMapURL) else { return nil }
        return try? NSKeyedUnarchiver.unarchivedObject(ofClass: ARWorldMap.self, from: data)
    }

    /// 持久化保存当前房间的 ARWorldMap（包含所有 3D 特征点与物品 ARAnchor），下次进入同一房间自动重定位复用！
    func saveCurrentWorldMap(completion: @escaping (Bool, String) -> Void) {
        session.getCurrentWorldMap { worldMap, error in
            if let error = error {
                DispatchQueue.main.async {
                    completion(false, "空间特征尚不足，请多环视几秒再保存（\(error.localizedDescription)）")
                }
                return
            }
            guard let map = worldMap else {
                DispatchQueue.main.async {
                    completion(false, "当前空间地图尚未生成，请慢转镜头。")
                }
                return
            }
            do {
                let data = try NSKeyedArchiver.archivedData(withRootObject: map, requiringSecureCoding: true)
                try data.write(to: Self.savedWorldMapURL, options: .atomic)
                let kb = data.count / 1024
                DispatchQueue.main.async {
                    completion(true, "已持久化保存当前空间（\(map.anchors.count) 个锚点 · \(kb) KB）")
                }
            } catch {
                DispatchQueue.main.async {
                    completion(false, "保存空间文件失败：\(error.localizedDescription)")
                }
            }
        }
    }

    func deleteSavedWorldMap() {
        try? FileManager.default.removeItem(at: Self.savedWorldMapURL)
        loadedPersistedWorldMap = false
    }

    func stop() {
        guard isRunning else { return }
        setTorch(enabled: false)
        session.pause()
        isRunning = false
    }

    /// 在真实 ARSession 中钉下一枚原生 3D ARAnchor（由 ARKit 60FPS SLAM 硬件级锁死在物理空间，走动不漂移！）
    func addWorldAnchor(at position: SIMD3<Float>, objectID: UUID, name: String) -> UUID {
        var transform = matrix_identity_float4x4
        transform.columns.3 = SIMD4<Float>(position.x, position.y, position.z, 1.0)
        let anchor = ARAnchor(name: "BR_ITEM:\(objectID.uuidString):\(name)", transform: transform)
        session.add(anchor: anchor)
        return anchor.identifier
    }

    /// 清除指定的物品 ARAnchor（防止反复更新产生僵尸锚点）
    func removeWorldAnchors(ids: Set<UUID>) {
        guard !ids.isEmpty, let anchors = session.currentFrame?.anchors else { return }
        for anchor in anchors where ids.contains(anchor.identifier) {
            session.remove(anchor: anchor)
        }
    }

    /// 返回当前 ARSession 中已注册的所有原生 ARAnchor 实时 SLAM 坐标
    func currentAnchorPositions() -> [UUID: SIMD3<Float>] {
        guard let anchors = session.currentFrame?.anchors else { return [:] }
        var map: [UUID: SIMD3<Float>] = [:]
        map.reserveCapacity(anchors.count)
        for a in anchors {
            map[a.identifier] = SIMD3<Float>(a.transform.columns.3.x, a.transform.columns.3.y, a.transform.columns.3.z)
        }
        return map
    }

    /// 返回当前 ARSession 的实时空间建图尺度状态文案（原地旋转无视差时为 limited，挪动半步建立基线后即进入 mapped/extending！）
    var mappingScaleStatusText: String {
        switch lastWorldMappingStatus {
        case .mapped:
            return "✅ 空间3D尺度已锁定（走动不变形）"
        case .extending:
            return "✅ 空间尺度稳定扩展中"
        case .limited:
            return "⚠️ 原地旋转无视差：请先挪动半步让雷达校准空间尺度"
        case .notAvailable:
            return "⚠️ 正在初始化空间特征，请缓慢移动半步"
        @unknown default:
            return "正在校准空间尺度"
        }
    }

    /// 【防变形核心】：使用 Apple 原生 ARSession.raycast 将竖屏归一化点 (nx, ny) 精准钉到真实墙面/桌面/地板上！
    /// 优先级：1. 已识别的真实平面几何 (.existingPlaneGeometry) → 2. 估算表面 (.estimatedPlane) → 3. 65% 分位表面 LiDAR 深度反投影
    func raycastSurfaceWorldPosition(
        portraitNormX nx: CGFloat,
        portraitNormY ny: CGFloat,
        packet: CameraFramePacket,
        fallbackSurfaceDepth: Float?
    ) -> SIMD3<Float>? {
        let u = ny
        let v = 1.0 - nx

        if let frame = session.currentFrame {
            let pt = CGPoint(x: max(0.05, min(0.95, u)), y: max(0.05, min(0.95, v)))
            // 1. 优先命中真实检测到的墙面/桌面/地板平面
            let exactQuery = frame.raycastQuery(from: pt, allowing: .existingPlaneGeometry, alignment: .any)
            if let hit = session.raycast(exactQuery).first {
                let p = SIMD3<Float>(hit.worldTransform.columns.3.x, hit.worldTransform.columns.3.y, hit.worldTransform.columns.3.z)
                let camPos = SIMD3<Float>(frame.camera.transform.columns.3.x, frame.camera.transform.columns.3.y, frame.camera.transform.columns.3.z)
                let d = simd_distance(camPos, p)
                if d >= 0.45 && d <= 6.5 {
                    return p
                }
            }
            // 2. 其次命中 ARKit 估算表面
            let estQuery = frame.raycastQuery(from: pt, allowing: .estimatedPlane, alignment: .any)
            if let hit = session.raycast(estQuery).first {
                let p = SIMD3<Float>(hit.worldTransform.columns.3.x, hit.worldTransform.columns.3.y, hit.worldTransform.columns.3.z)
                let camPos = SIMD3<Float>(frame.camera.transform.columns.3.x, frame.camera.transform.columns.3.y, frame.camera.transform.columns.3.z)
                let d = simd_distance(camPos, p)
                if d >= 0.45 && d <= 6.5 {
                    return p
                }
            }
        }

        // 3. 回退：使用当前帧的 65% 分位背景/家具表面真实 LiDAR 深度反投影（绝不用近处桌角防撞深度！）
        let dist = fallbackSurfaceDepth ?? 2.4
        let visionBox = CGRect(x: nx - 0.04, y: (1.0 - ny) - 0.04, width: 0.08, height: 0.08)
        return Self.worldPosition(for: visionBox, distance: dist, packet: packet)
    }

    /// 采样【高处（y=0.24，墙上开关/吊柜/空调）】与【地面/低处（y=0.78，垃圾桶/拖鞋/体重秤/大桶水）】两个竖直高度层的独立 LiDAR 深度，
    /// 彻底打破“y=0.50 单高度切片”的 2.5D 限制，实现真正高/中/低三维空间坐标写入！
    static func sampleHeightLayerDepths(
        in depthMap: CVPixelBuffer?,
        confidenceMap: CVPixelBuffer? = nil
    ) -> (highMeters: Float?, floorMeters: Float?) {
        guard let depthMap = depthMap else { return (nil, nil) }
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        if let conf = confidenceMap { CVPixelBufferLockBaseAddress(conf, .readOnly) }
        defer { if let conf = confidenceMap { CVPixelBufferUnlockBaseAddress(conf, .readOnly) } }
        guard let baseAddress = CVPixelBufferGetBaseAddress(depthMap) else { return (nil, nil) }

        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        let confBase = confidenceMap.flatMap { CVPixelBufferGetBaseAddress($0) }
        let confRowBytes = confidenceMap.map { CVPixelBufferGetBytesPerRow($0) } ?? 0

        // 竖屏 portraitY 对应原始横屏 u = portraitY；竖屏 x∈[0.25, 0.75] 对应 v∈[0.25, 0.75]
        func sampleRowBand(uMin: Float, uMax: Float) -> Float? {
            var samples: [Float] = []
            samples.reserveCapacity(25)
            for r in 0..<5 {
                let v: Float = 0.25 + 0.50 * (Float(r) + 0.5) / 5.0
                let py = min(max(Int(v * Float(height - 1)), 0), height - 1)
                let rowPtr = baseAddress.advanced(by: py * bytesPerRow).assumingMemoryBound(to: Float32.self)
                let confPtr = confBase?.advanced(by: py * confRowBytes).assumingMemoryBound(to: UInt8.self)
                for c in 0..<5 {
                    let u = uMin + (uMax - uMin) * (Float(c) + 0.5) / 5.0
                    let px = min(max(Int(u * Float(width - 1)), 0), width - 1)
                    if let cp = confPtr, cp[px] == 0 { continue }
                    let d = rowPtr[px]
                    if d.isFinite && d >= 0.30 && d <= 4.8 {
                        samples.append(d)
                    }
                }
            }
            guard samples.count >= 4 else { return nil }
            samples.sort()
            return samples[samples.count / 2]
        }

        return (
            highMeters: sampleRowBand(uMin: 0.14, uMax: 0.34),
            floorMeters: sampleRowBand(uMin: 0.68, uMax: 0.88)
        )
    }

    /// 采样【收窄核心视场（72%×76%，对应竖屏 x∈[0.14,0.86], y∈[0.12,0.88]）】内左/中/右三个窄子区的真实独立深度（50% 分位），
    /// 让每个锚点覆盖的画面范围更小、纵深更精准，左/中/右各绑各的真实纵深坐标，绝不把近处桌面与远处墙面混为一谈！
    static func sampleTightZoneDepths(
        in depthMap: CVPixelBuffer?,
        confidenceMap: CVPixelBuffer? = nil
    ) -> LiDARZoneDepth {
        guard let depthMap = depthMap else {
            return LiDARZoneDepth(leftMeters: nil, centerMeters: nil, rightMeters: nil)
        }
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        if let conf = confidenceMap {
            CVPixelBufferLockBaseAddress(conf, .readOnly)
        }
        defer {
            if let conf = confidenceMap {
                CVPixelBufferUnlockBaseAddress(conf, .readOnly)
            }
        }
        guard let baseAddress = CVPixelBufferGetBaseAddress(depthMap) else {
            return LiDARZoneDepth(leftMeters: nil, centerMeters: nil, rightMeters: nil)
        }
        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        let confBase = confidenceMap.flatMap { CVPixelBufferGetBaseAddress($0) }
        let confRowBytes = confidenceMap.map { CVPixelBufferGetBytesPerRow($0) } ?? 0

        func sampleSubZone(vMin: Float, vMax: Float) -> Float? {
            var highSamples: [Float] = []
            var medSamples: [Float] = []
            highSamples.reserveCapacity(25)
            medSamples.reserveCapacity(25)
            for r in 0..<5 {
                let v = vMin + (vMax - vMin) * (Float(r) + 0.5) / 5.0
                let py = min(max(Int(v * Float(height - 1)), 0), height - 1)
                let rowPtr = baseAddress.advanced(by: py * bytesPerRow).assumingMemoryBound(to: Float32.self)
                let confPtr = confBase?.advanced(by: py * confRowBytes).assumingMemoryBound(to: UInt8.self)
                for c in 0..<5 {
                    let u: Float = 0.22 + 0.56 * (Float(c) + 0.5) / 5.0
                    let px = min(max(Int(u * Float(width - 1)), 0), width - 1)
                    let confVal: UInt8 = confPtr?[px] ?? 2
                    if confVal == 0 { continue }
                    let d = rowPtr[px]
                    if d.isFinite && d >= 0.35 && d <= 4.8 {
                        medSamples.append(d)
                        if confVal >= 2 { highSamples.append(d) }
                    }
                }
            }
            if highSamples.count >= 4 {
                highSamples.sort()
                return highSamples[highSamples.count / 2]
            }
            if medSamples.count >= 5 {
                medSamples.sort()
                return medSamples[medSamples.count / 2]
            }
            return nil
        }

        // 竖屏窄视场 x∈[0.14,0.86] 映射到原始横屏 v = 1 - x ∈ [0.14, 0.86]：
        // 左侧 x∈[0.14,0.38] → v∈[0.62,0.86]；正前 x∈[0.38,0.62] → v∈[0.38,0.62]；右侧 x∈[0.62,0.86] → v∈[0.14,0.38]
        return LiDARZoneDepth(
            leftMeters: sampleSubZone(vMin: 0.62, vMax: 0.86),
            centerMeters: sampleSubZone(vMin: 0.38, vMax: 0.62),
            rightMeters: sampleSubZone(vMin: 0.14, vMax: 0.38)
        )
    }

    /// 【物理物品精确 3D 坐标求交（Phase 0 P0.4 升级）】：
    /// 1. 地面类物体（鞋子/拖鞋/体重秤/垃圾桶/大桶水）：LiDAR 缺失或 > 2.8m 时优先使用【检测框底边中点 + ARPlaneAnchor 真实 floorY】地面射线求交，彻底突破 4.5m 精度退化；
    /// 2. 近距（<= 2.8m）或非地面物体：优先用框内高置信度前景 LiDAR 深度反投影；
    /// 3. 回退：仅当实时帧时间差 < 80ms 时尝试 ARSession.raycast，避免转身异步错帧飘移。
    func exactObjectWorldPosition(
        for visionBox: CGRect,
        packet: CameraFramePacket,
        isFloorTarget: Bool = false
    ) -> (worldPos: SIMD3<Float>, depth: Float)? {
        let lidarDist = Self.sampleDistanceMeters(
            for: visionBox,
            in: packet.depthMap,
            confidenceMap: packet.confidenceMap
        )

        if isFloorTarget {
            // 近处（<= 2.8m）LiDAR 厘米级最准；远处（> 2.8m）或 LiDAR 缺失时，优先用真实 floorY 底边触地射线！
            if let d = lidarDist, d <= 2.8,
               let wp = Self.worldPosition(for: visionBox, distance: d, packet: packet) {
                return (wp, d)
            }
            if let fy = packet.floorY,
               let groundHit = Self.groundContactWorldPosition(
                   for: visionBox,
                   floorY: fy,
                   cameraTransform: packet.cameraTransform,
                   cameraIntrinsics: packet.cameraIntrinsics,
                   imageResolution: packet.imageResolution
               ) {
                return (groundHit.worldPos, groundHit.distance)
            }
        }

        if let realDist = lidarDist,
           let wp = Self.worldPosition(for: visionBox, distance: realDist, packet: packet) {
            return (wp, realDist)
        }

        // 回退 1：若在画面下半部且已有真实 floorY，用底边触地射线求交
        if (isFloorTarget || visionBox.minY < 0.42), let fy = packet.floorY,
           let groundHit = Self.groundContactWorldPosition(
               for: visionBox,
               floorY: fy,
               cameraTransform: packet.cameraTransform,
               cameraIntrinsics: packet.cameraIntrinsics,
               imageResolution: packet.imageResolution
           ) {
            return (groundHit.worldPos, groundHit.distance)
        }

        // 回退 2：仅当 session.currentFrame 与检测帧 packet 时间差 < 80ms（镜头未转身！）时才用实时 raycast
        let nx = visionBox.midX
        let ny = 1.0 - visionBox.midY
        if let frame = session.currentFrame, abs(frame.timestamp - packet.timestamp) < 0.08 {
            let pt = CGPoint(x: max(0.05, min(0.95, ny)), y: max(0.05, min(0.95, 1.0 - nx)))
            for targetType: ARRaycastQuery.Target in [.existingPlaneGeometry, .estimatedPlane] {
                let query = frame.raycastQuery(from: pt, allowing: targetType, alignment: .any)
                if let hit = session.raycast(query).first {
                    let p = SIMD3<Float>(hit.worldTransform.columns.3.x, hit.worldTransform.columns.3.y, hit.worldTransform.columns.3.z)
                    let camPos = SIMD3<Float>(packet.cameraTransform.columns.3.x, packet.cameraTransform.columns.3.y, packet.cameraTransform.columns.3.z)
                    let d = simd_distance(camPos, p)
                    if d >= 0.25 && d <= 5.5 {
                        return (p, d)
                    }
                }
            }
        }

        // 回退 3：地面目标尚未检出 floorY 时，仅用默认站姿地面高度兜底
        if isFloorTarget {
            let assumedFloorY = packet.cameraTransform.columns.3.y - 1.25
            if let groundHit = Self.groundContactWorldPosition(
                for: visionBox,
                floorY: assumedFloorY,
                cameraTransform: packet.cameraTransform,
                cameraIntrinsics: packet.cameraIntrinsics,
                imageResolution: packet.imageResolution
            ) {
                return (groundHit.worldPos, groundHit.distance)
            }
        }
        return nil
    }

    /// Phase 0 (P0.4): 用【检测框底边中点 (midX, minY)】与真实地面平面 y = floorY 求交，
    /// 算出地面物体触地点的准确水平位置 (X, Z) 与深度，再按物体物理高度抬升至中心 Y，
    /// 与 LiDAR 中心反投影坐标系完全统一（不会把锚点推到物体后方，也不会埋入地板下）！
    static func groundContactWorldPosition(
        for visionBox: CGRect,
        floorY: Float,
        cameraTransform: simd_float4x4,
        cameraIntrinsics: simd_float3x3,
        imageResolution: CGSize
    ) -> (worldPos: SIMD3<Float>, distance: Float)? {
        let fx = cameraIntrinsics.columns.0.x
        let fy = cameraIntrinsics.columns.1.y
        let cx = cameraIntrinsics.columns.2.x
        let cy = cameraIntrinsics.columns.2.y
        guard fx > 1, fy > 1, imageResolution.width > 1, imageResolution.height > 1 else { return nil }

        // Vision 坐标系左下角原点 → 底边中点 = (visionBox.midX, visionBox.minY)
        // 映射到原始横屏传感器 (u = 1 - y_vision, v = 1 - x_vision)
        let u = Float(1.0 - max(0.0, min(1.0, visionBox.minY)))
        let v = Float(1.0 - max(0.0, min(1.0, visionBox.midX)))
        let px = u * Float(imageResolution.width)
        let py = v * Float(imageResolution.height)

        let rayLocal = simd_normalize(SIMD3<Float>(
            (px - cx) / fx,
            -(py - cy) / fy,
            -1.0
        ))
        let rayWorld4 = cameraTransform * SIMD4<Float>(rayLocal.x, rayLocal.y, rayLocal.z, 0.0)
        let rayWorld = simd_normalize(SIMD3<Float>(rayWorld4.x, rayWorld4.y, rayWorld4.z))
        // 射线必须朝下射向地面，避免近水平射线吹出几十米无穷远
        guard rayWorld.y < -0.05 else { return nil }

        let camPos = SIMD3<Float>(cameraTransform.columns.3.x, cameraTransform.columns.3.y, cameraTransform.columns.3.z)
        let t = (floorY - camPos.y) / rayWorld.y
        guard t.isFinite, t >= 0.35, t <= 7.5 else { return nil }

        let contactPos = camPos + rayWorld * t
        // 按物理高度把中心 Y 抬升至底面上方约 45% 处，既对齐真实物体中心，又让 GeometricPriorGate 离地计算精准为 0m！
        let physH = Float(visionBox.height) * Float(imageResolution.width) * t / fx
        let centerY = floorY + min(0.45, max(0.03, physH * 0.45))
        let centerPos = SIMD3<Float>(contactPos.x, centerY, contactPos.z)
        let dist = simd_distance(camPos, centerPos)
        return (centerPos, dist)
    }

    // MARK: - Phase 0 (P0.3): ARPlaneAnchor 真实地面高度与竖直墙面查询

    private func updateTrackedPlanes(_ anchors: [ARAnchor]) {
        let planes = anchors.compactMap { $0 as? ARPlaneAnchor }
        guard !planes.isEmpty else { return }

        planeLock.lock()
        for plane in planes {
            let worldCenter4 = plane.transform * SIMD4<Float>(plane.center.x, plane.center.y, plane.center.z, 1.0)
            let worldCenter = SIMD3<Float>(worldCenter4.x, worldCenter4.y, worldCenter4.z)
            let extentW = plane.planeExtent.width
            let extentH = plane.planeExtent.height
            let area = extentW * extentH

            if plane.alignment == .horizontal {
                horizontalPlanes[plane.identifier] = (y: worldCenter.y, area: area)
                if plane.classification == .floor {
                    floorPlanes[plane.identifier] = (y: worldCenter.y, area: area)
                } else {
                    floorPlanes.removeValue(forKey: plane.identifier)
                }
                verticalPlanes.removeValue(forKey: plane.identifier)
            } else if plane.alignment == .vertical {
                let normal = simd_normalize(SIMD3<Float>(
                    plane.transform.columns.1.x,
                    plane.transform.columns.1.y,
                    plane.transform.columns.1.z
                ))
                verticalPlanes[plane.identifier] = (
                    center: worldCenter,
                    normal: normal,
                    extent: SIMD2<Float>(extentW, extentH)
                )
                horizontalPlanes.removeValue(forKey: plane.identifier)
                floorPlanes.removeValue(forKey: plane.identifier)
            }
        }
        planeLock.unlock()
    }

    /// 返回当前最可靠的真实地面高度 Y（世界坐标系米）：优先最大面积 .floor，其次相机下方最低水平面
    func currentFloorY(cameraY: Float) -> Float? {
        planeLock.lock()
        defer { planeLock.unlock() }

        let validFloors = floorPlanes.values.filter { $0.y < cameraY - 0.32 && $0.y > cameraY - 2.65 }
        if let bestFloor = validFloors.max(by: { $0.area < $1.area }) {
            return bestFloor.y
        }

        let lowHoriz = horizontalPlanes.values.filter { $0.y < cameraY - 0.55 && $0.y > cameraY - 2.65 && $0.area >= 0.25 }
        if let lowest = lowHoriz.min(by: { $0.y < $1.y }) {
            return lowest.y
        }

        return horizontalPlanes.values
            .filter { $0.y < cameraY - 0.65 && $0.y > cameraY - 2.65 }
            .min(by: { $0.y < $1.y })?.y
    }

    /// 检查给定 3D 世界坐标是否靠近已知 ARKit 竖直墙面（若尚未检出任何墙面则返回 nil）
    func isNearVerticalWall(_ worldPos: SIMD3<Float>, maxDist: Float = 0.28) -> Bool? {
        planeLock.lock()
        let walls = Array(verticalPlanes.values)
        planeLock.unlock()
        guard !walls.isEmpty else { return nil }

        for wall in walls {
            let delta = worldPos - wall.center
            let signedPlaneDist = simd_dot(delta, wall.normal)
            if abs(signedPlaneDist) <= maxDist {
                let inPlaneVec = delta - wall.normal * signedPlaneDist
                let maxRadius = max(wall.extent.x, wall.extent.y) * 0.65 + 0.45
                if simd_length(inPlaneVec) <= maxRadius {
                    return true
                }
            }
        }
        return false
    }

    /// 采样左/中/右三区的主体表面深度（65% 分位数，专用于空间区域大锚点落位到真实墙面/大件家具，避免被眼前 0.7m 桌角拖近产生巨大视差变形！）
    static func sampleZoneSurfaceDepths(
        in depthMap: CVPixelBuffer?,
        confidenceMap: CVPixelBuffer? = nil
    ) -> LiDARZoneDepth {
        guard let depthMap = depthMap else {
            return LiDARZoneDepth(leftMeters: nil, centerMeters: nil, rightMeters: nil)
        }
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        if let conf = confidenceMap {
            CVPixelBufferLockBaseAddress(conf, .readOnly)
        }
        defer {
            if let conf = confidenceMap {
                CVPixelBufferUnlockBaseAddress(conf, .readOnly)
            }
        }
        guard let baseAddress = CVPixelBufferGetBaseAddress(depthMap) else {
            return LiDARZoneDepth(leftMeters: nil, centerMeters: nil, rightMeters: nil)
        }
        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        let confBase = confidenceMap.flatMap { CVPixelBufferGetBaseAddress($0) }
        let confRowBytes = confidenceMap.map { CVPixelBufferGetBytesPerRow($0) } ?? 0

        func sampleSurface(vMin: Float, vMax: Float) -> Float? {
            var samples: [Float] = []
            samples.reserveCapacity(25)
            for r in 0..<5 {
                let v = vMin + (vMax - vMin) * (Float(r) + 0.5) / 5.0
                let py = min(max(Int(v * Float(height - 1)), 0), height - 1)
                let rowPtr = baseAddress.advanced(by: py * bytesPerRow).assumingMemoryBound(to: Float32.self)
                let confPtr = confBase?.advanced(by: py * confRowBytes).assumingMemoryBound(to: UInt8.self)
                for c in 0..<5 {
                    let u: Float = 0.25 + 0.50 * (Float(c) + 0.5) / 5.0
                    let px = min(max(Int(u * Float(width - 1)), 0), width - 1)
                    if let cp = confPtr, cp[px] == 0 { continue }
                    let d = rowPtr[px]
                    if d.isFinite && d >= 0.45 && d <= 4.8 {
                        samples.append(d)
                    }
                }
            }
            guard samples.count >= 5 else { return nil }
            samples.sort()
            let idx = min(samples.count - 1, (samples.count * 65) / 100)
            return samples[idx]
        }

        return LiDARZoneDepth(
            leftMeters: sampleSurface(vMin: 0.66, vMax: 0.92),
            centerMeters: sampleSurface(vMin: 0.34, vMax: 0.66),
            rightMeters: sampleSurface(vMin: 0.08, vMax: 0.34)
        )
    }

    /// 检查哪些 ARAnchor ID 当前已存在于 ARSession 中
    func activeAnchorIDs() -> Set<UUID> {
        guard let anchors = session.currentFrame?.anchors else { return [] }
        return Set(anchors.map { $0.identifier })
    }

    /// 自动弱光补光灯控制（盲人在家经常不开灯，自动开微光补光可显著提升识别率）
    func setTorch(enabled: Bool, level: Float = 0.35) {
        guard isTorchOn != enabled else { return }
        guard let device = AVCaptureDevice.default(for: .video), device.hasTorch else { return }
        do {
            try device.lockForConfiguration()
            if enabled {
                try device.setTorchModeOn(level: max(0.1, min(1.0, level)))
            } else {
                device.torchMode = .off
            }
            device.unlockForConfiguration()
            isTorchOn = enabled
        } catch {
            print("[ARCameraEngine] 补光灯控制失败: \(error.localizedDescription)")
        }
    }

    // MARK: - ARSessionDelegate

    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        updateTrackedPlanes(anchors)
    }

    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        updateTrackedPlanes(anchors)
    }

    func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
        let ids = anchors.compactMap { ($0 as? ARPlaneAnchor)?.identifier }
        guard !ids.isEmpty else { return }
        planeLock.lock()
        for id in ids {
            floorPlanes.removeValue(forKey: id)
            horizontalPlanes.removeValue(forKey: id)
            verticalPlanes.removeValue(forKey: id)
        }
        planeLock.unlock()
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        if frame.worldMappingStatus != lastWorldMappingStatus || frame.camera.trackingState != lastTrackingState {
            lastWorldMappingStatus = frame.worldMappingStatus
            lastTrackingState = frame.camera.trackingState
            onTrackingStatusChanged?(frame.worldMappingStatus, frame.camera.trackingState)
        }

        // 优先使用瞬时原始深度 sceneDepth（与当前帧 cameraTransform 严格同帧同步，绝无平滑滞后！）
        let sceneDepth = frame.sceneDepth ?? frame.smoothedSceneDepth
        let depthMap = sceneDepth?.depthMap
        let confidenceMap = sceneDepth?.confidenceMap
        let transform = frame.camera.transform

        // 计算相机水平俯仰角（前向向量为 -columns.2）
        let forwardY = max(-1.0, min(1.0, -transform.columns.2.y))
        let pitchDeg = asin(forwardY) * (180.0 / .pi)

        // 10 微秒级 Y 亮度平面采样（用于暗光自动开灯 + 手指遮挡镜头检测）
        let (meanLuma, variance) = Self.sampleLumaStats(from: frame.capturedImage)
        let floorY = currentFloorY(cameraY: transform.columns.3.y)

        let packet = CameraFramePacket(
            pixelBuffer: frame.capturedImage,
            depthMap: depthMap,
            confidenceMap: confidenceMap,
            timestamp: frame.timestamp,
            cameraTransform: transform,
            cameraIntrinsics: frame.camera.intrinsics,
            imageResolution: frame.camera.imageResolution,
            pitchDegrees: pitchDeg,
            meanLuma: meanLuma,
            lumaVariance: variance,
            floorY: floorY
        )
        onFrame?(packet)
    }

    // MARK: - 超轻量亮度统计（16 点采样 Y 平面，< 0.01ms）

    static func sampleLumaStats(from pixelBuffer: CVPixelBuffer) -> (mean: Float, variance: Float) {
        guard CVPixelBufferGetPlaneCount(pixelBuffer) > 0 else { return (128, 50) }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return (128, 50) }
        let width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        let bytes = base.assumingMemoryBound(to: UInt8.self)

        var sum: Float = 0
        var sumSq: Float = 0
        let grid = 4
        let count = Float(grid * grid)

        for r in 0..<grid {
            let py = (r + 1) * height / (grid + 1)
            for c in 0..<grid {
                let px = (c + 1) * width / (grid + 1)
                let v = Float(bytes[py * stride + px])
                sum += v
                sumSq += v * v
            }
        }
        let mean = sum / count
        let variance = max(0, sumSq / count - mean * mean)
        return (mean, variance)
    }

    /// 超轻量室外强光/高光过曝比例检测（64 点采样 Y 平面，< 0.01ms，返回亮度 >= 242 的像素占比 0..1）
    static func sampleOverexposedRatio(from pixelBuffer: CVPixelBuffer) -> Float {
        guard CVPixelBufferGetPlaneCount(pixelBuffer) > 0 else { return 0 }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return 0 }
        let width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        let bytes = base.assumingMemoryBound(to: UInt8.self)

        var brightCount = 0
        let grid = 8
        for r in 0..<grid {
            let py = (r + 1) * height / (grid + 1)
            for c in 0..<grid {
                let px = (c + 1) * width / (grid + 1)
                if bytes[py * stride + px] >= 242 {
                    brightCount += 1
                }
            }
        }
        return Float(brightCount) / Float(grid * grid)
    }

    /// 60Hz LiDAR 生命安全结构化危险检测结果（真台阶/坑沟阶跃断层 + 温和下坡区分 + 悬空撞头障碍）
    struct SpatialSafetyHazard {
        let dropoffDetected: Bool
        let dropoffDropMeters: Float
        let dropoffDistanceMeters: Float?
        let downhillSlopeDetected: Bool
        let overheadMeters: Float?
    }

    /// 基于 ARKit 重力对齐世界坐标系的 60Hz 局部地面斜率 + 阶跃突变安全扫描（< 0.06ms）：
    /// 1. 严格区分「平整缓下坡/沙滩斜坡（连续线性下降，不报警或仅轻提示“前方下坡”）」与「真下台阶/坑沟（相对脚前切面陡峭塌陷 >= 17cm 且局地坡度骤变 >= 26°）」；
    /// 2. 悬空撞头（白手杖盲区）：头胸高度（floorY + 1.32~2.05m）1.65m 内有实体障碍，而下方通道畅通。
    static func sampleSpatialSafetyHazards(packet: CameraFramePacket) -> SpatialSafetyHazard {
        guard let depthMap = packet.depthMap else {
            return SpatialSafetyHazard(dropoffDetected: false, dropoffDropMeters: 0, dropoffDistanceMeters: nil, downhillSlopeDetected: false, overheadMeters: nil)
        }

        let fx = packet.cameraIntrinsics.columns.0.x
        let fy = packet.cameraIntrinsics.columns.1.y
        let cx = packet.cameraIntrinsics.columns.2.x
        let cy = packet.cameraIntrinsics.columns.2.y
        guard fx > 1, fy > 1 else {
            return SpatialSafetyHazard(dropoffDetected: false, dropoffDropMeters: 0, dropoffDistanceMeters: nil, downhillSlopeDetected: false, overheadMeters: nil)
        }

        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        if let conf = packet.confidenceMap {
            CVPixelBufferLockBaseAddress(conf, .readOnly)
        }
        defer {
            if let conf = packet.confidenceMap {
                CVPixelBufferUnlockBaseAddress(conf, .readOnly)
            }
        }

        guard let baseAddress = CVPixelBufferGetBaseAddress(depthMap) else {
            return SpatialSafetyHazard(dropoffDetected: false, dropoffDropMeters: 0, dropoffDistanceMeters: nil, downhillSlopeDetected: false, overheadMeters: nil)
        }
        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        let confBase = packet.confidenceMap.flatMap { CVPixelBufferGetBaseAddress($0) }
        let confRowBytes = packet.confidenceMap.map { CVPixelBufferGetBytesPerRow($0) } ?? 0
        let imgW = Float(packet.imageResolution.width)
        let imgH = Float(packet.imageResolution.height)
        let camT = packet.cameraTransform
        let camX = camT.columns.3.x
        let camY = camT.columns.3.y
        let camZ = camT.columns.3.z

        @inline(__always)
        func sampleWorldPoint(u: Float, v: Float, minConf: UInt8) -> (d: Float, horiz: Float, wy: Float)? {
            let px = min(max(Int(u * Float(width - 1)), 0), width - 1)
            let py = min(max(Int(v * Float(height - 1)), 0), height - 1)
            if let cb = confBase {
                let cVal = cb.advanced(by: py * confRowBytes).assumingMemoryBound(to: UInt8.self)[px]
                if cVal < minConf { return nil }
            }
            let d = baseAddress.advanced(by: py * bytesPerRow).assumingMemoryBound(to: Float32.self)[px]
            guard d.isFinite, d >= 0.25, d <= 4.5 else { return nil }
            let xCam = (u * imgW - cx) / fx * d
            let yCam = -(v * imgH - cy) / fy * d
            let zCam = -d
            let wPos = camT * SIMD4<Float>(xCam, yCam, zCam, 1.0)
            let dx = wPos.x - camX
            let dz = wPos.z - camZ
            let horiz = sqrt(dx * dx + dz * dz)
            return (d, horiz, wPos.y)
        }

        // 1. 沿前方地面从近到远采 5 条横截面（u 从 0.86 脚前扫到 0.62 前方），拟合实时脚下切面斜率，严查陡峭阶跃断层！
        var dropDetected = false
        var maxDropM: Float = 0
        var dropDistM: Float? = nil
        var downhillSlope = false

        if packet.pitchDegrees < -10.0 {
            let uRows: [Float] = [0.86, 0.80, 0.74, 0.68, 0.62]
            var rowProfile: [(horiz: Float, y: Float, dist: Float)] = []
            for u in uRows {
                var hs: [Float] = []
                var ys: [Float] = []
                var ds: [Float] = []
                for c in 0..<5 {
                    let v: Float = 0.36 + Float(c) * 0.07
                    if let pt = sampleWorldPoint(u: u, v: v, minConf: 1), pt.d >= 0.65, pt.d <= 3.10 {
                        // 过滤非地面高墙点（高于相机下 0.45m 以上不可能是脚前地面）
                        if pt.wy <= camY - 0.50 {
                            hs.append(pt.horiz)
                            ys.append(pt.wy)
                            ds.append(pt.d)
                        }
                    }
                }
                if ys.count >= 3 {
                    hs.sort(); ys.sort(); ds.sort()
                    let mid = ys.count / 2
                    rowProfile.append((hs[mid], ys[mid], ds[mid]))
                }
            }

            if rowProfile.count >= 3 {
                // 用脚前最近两行实时估计当前脚下斜率（彻底消除旧 floorY 滞留在坡顶导致的 21 次误报！）
                let r0 = rowProfile[0]
                let r1 = rowProfile[1]
                let dh01 = max(0.18, r1.horiz - r0.horiz)
                let nearSlope = max(-0.26, min(0.18, (r1.y - r0.y) / dh01)) // 限幅在 [-14.5°, +10°] 合理缓坡内

                // 检查后续相邻横截面是否出现【陡峭阶跃突变】（台阶/坑沟/断崖）
                for idx in 1 ..< (rowProfile.count - 1) {
                    let a = rowProfile[idx]
                    let b = rowProfile[idx + 1]
                    let segDH = max(0.08, b.horiz - a.horiz)
                    let segDrop = a.y - b.y
                    let segAngleDeg = atan2(segDrop, segDH) * (180.0 / .pi)

                    // 相对脚前近距平面切线的偏离落差
                    let expectedY = r0.y + nearSlope * (b.horiz - r0.horiz)
                    let tangentDeviation = expectedY - b.y

                    // 必须同时满足：局部相邻段垂直下挫 >= 17cm + 局地陡角 >= 26° + 低于脚前斜坡切面 >= 17cm！
                    if segDrop >= 0.17 && segAngleDeg >= 26.0 && tangentDeviation >= 0.17 && b.dist <= 2.60 {
                        dropDetected = true
                        if tangentDeviation > maxDropM {
                            maxDropM = tangentDeviation
                            dropDistM = b.dist
                        }
                    }
                }

                // 若无陡峭阶跃，但整体平滑向下倾斜 5°~15°（如石板下坡小路/沙滩斜坡），标记为温和下坡！
                if !dropDetected, let last = rowProfile.last {
                    let totalDH = max(0.40, last.horiz - r0.horiz)
                    let overallSlopeDeg = atan2(r0.y - last.y, totalDH) * (180.0 / .pi)
                    if overallSlopeDeg >= 5.5 && overallSlopeDeg <= 16.0 && (r0.y - last.y) >= 0.14 {
                        downhillSlope = true
                    }
                }
            }
        }

        // 2. 悬空撞头障碍检测（树枝、雨棚、低门框、路牌：头胸高度 1.65m 内有实体，但下方通道宽敞无墙）
        var headDists: [Float] = []
        var lowerClearDists: [Float] = []
        let headMinY = packet.floorY.map { $0 + 1.32 } ?? (camY - 0.12)
        let headMaxY = packet.floorY.map { $0 + 2.05 } ?? (camY + 0.55)
        for r in 0..<3 {
            let u: Float = 0.10 + Float(r) * 0.08
            for c in 0..<4 {
                let v: Float = 0.35 + Float(c) * 0.10
                if let pt = sampleWorldPoint(u: u, v: v, minConf: 2),
                   pt.d >= 0.35, pt.d <= 1.65,
                   pt.wy >= headMinY, pt.wy <= headMaxY {
                    headDists.append(pt.d)
                }
            }
        }
        var overheadMeters: Float? = nil
        if headDists.count >= 4 {
            headDists.sort()
            let headMin = headDists[headDists.count / 4]
            for r in 0..<2 {
                let u: Float = 0.54 + Float(r) * 0.10
                for c in 0..<4 {
                    let v: Float = 0.35 + Float(c) * 0.10
                    if let pt = sampleWorldPoint(u: u, v: v, minConf: 1) {
                        lowerClearDists.append(pt.d)
                    }
                }
            }
            let lowerMedian: Float = {
                guard !lowerClearDists.isEmpty else { return 3.5 }
                let s = lowerClearDists.sorted()
                return s[s.count / 2]
            }()
            if lowerMedian >= headMin + 0.55 {
                overheadMeters = headMin
            }
        }

        return SpatialSafetyHazard(
            dropoffDetected: dropDetected,
            dropoffDropMeters: maxDropM,
            dropoffDistanceMeters: dropDistM,
            downhillSlopeDetected: downhillSlope,
            overheadMeters: overheadMeters
        )
    }

    // MARK: - LiDAR 目标距离采样 & 上半身防撞护盾

    /// 从 LiDAR 深度图中采样指定 Vision 归一化框中心区域的中位数距离（米），并过滤低置信度反光/远景噪点
    static func sampleDistanceMeters(
        for visionBox: CGRect,
        in depthMap: CVPixelBuffer?,
        confidenceMap: CVPixelBuffer? = nil
    ) -> Float? {
        guard let depthMap = depthMap else { return nil }

        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        if let conf = confidenceMap {
            CVPixelBufferLockBaseAddress(conf, .readOnly)
        }
        defer {
            if let conf = confidenceMap {
                CVPixelBufferUnlockBaseAddress(conf, .readOnly)
            }
        }

        guard let baseAddress = CVPixelBufferGetBaseAddress(depthMap) else { return nil }
        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)

        let confBase = confidenceMap.flatMap { CVPixelBufferGetBaseAddress($0) }
        let confRowBytes = confidenceMap.map { CVPixelBufferGetBytesPerRow($0) } ?? 0

        let centerU = 1.0 - visionBox.midY
        let centerV = 1.0 - visionBox.midX
        let spanU = max(0.01, visionBox.height * 0.18)
        let spanV = max(0.01, visionBox.width * 0.18)

        var highConfSamples: [Float] = []
        var medPlusSamples: [Float] = []
        highConfSamples.reserveCapacity(25)
        medPlusSamples.reserveCapacity(25)

        for rowStep in -2...2 {
            for colStep in -2...2 {
                let u = min(max(centerU + CGFloat(colStep) * spanU * 0.5, 0.0), 0.999)
                let v = min(max(centerV + CGFloat(rowStep) * spanV * 0.5, 0.0), 0.999)

                let px = Int(u * CGFloat(width - 1))
                let py = Int(v * CGFloat(height - 1))

                let confVal: UInt8 = confBase.map {
                    $0.advanced(by: py * confRowBytes).assumingMemoryBound(to: UInt8.self)[px]
                } ?? 2
                if confVal == 0 { continue }

                let rowPtr = baseAddress.advanced(by: py * bytesPerRow)
                let depth = rowPtr.assumingMemoryBound(to: Float32.self)[px]

                if depth.isFinite && depth >= 0.20 && depth <= 4.6 {
                    medPlusSamples.append(depth)
                    if confVal >= 2 {
                        highConfSamples.append(depth)
                    }
                }
            }
        }

        // 1. 优先使用高置信度（conf == 2）框内前景偏置分位数（30% 分位），
        //    锁死物体前表面深度而非穿到背后墙壁（深度错 0.6m 就会在人物侧移时产生巨大视差漂移！）
        if highConfSamples.count >= 3 {
            highConfSamples.sort()
            let idx = max(0, min(highConfSamples.count - 1, (highConfSamples.count * 30) / 100))
            return highConfSamples[idx]
        }
        // 2. 室内小物体/暗色表面常为中等置信度（conf == 1），只要深度分布紧凑（四分位差 <= 0.30m）即可精准锁定前景面！
        if medPlusSamples.count >= 4 {
            medPlusSamples.sort()
            let q1 = medPlusSamples[medPlusSamples.count / 4]
            let q3 = medPlusSamples[(medPlusSamples.count * 3) / 4]
            if (q3 - q1) <= 0.30 {
                let idx = max(0, min(medPlusSamples.count - 1, (medPlusSamples.count * 30) / 100))
                return medPlusSamples[idx]
            }
        }
        return nil
    }

    /// LiDAR 上半身防撞护盾：零 AI 算力检测正前方中心 30% 区域最近障碍物距离（20% 分位数抗噪）
    static func sampleCenterObstacleMeters(in depthMap: CVPixelBuffer?) -> Float? {
        guard let depthMap = depthMap else { return nil }

        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(depthMap) else { return nil }
        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)

        var samples: [Float] = []
        samples.reserveCapacity(25)

        for r in 0..<5 {
            let v = 0.35 + Float(r) * 0.075
            let py = Int(v * Float(height - 1))
            let rowPtr = baseAddress.advanced(by: py * bytesPerRow).assumingMemoryBound(to: Float32.self)
            for c in 0..<5 {
                let u = 0.35 + Float(c) * 0.075
                let px = Int(u * Float(width - 1))
                let d = rowPtr[px]
                if d.isFinite && d >= 0.15 && d <= 4.0 {
                    samples.append(d)
                }
            }
        }

        guard samples.count >= 5 else { return nil }
        samples.sort()
        return samples[samples.count / 5]
    }

    /// LiDAR 三区（竖屏 左 / 正前 / 右）高置信度深度扫描（< 0.03ms，自动过滤玻璃反光与窗外远景低置信度点）
    static func sampleThreeZoneObstacles(
        in depthMap: CVPixelBuffer?,
        confidenceMap: CVPixelBuffer? = nil
    ) -> LiDARZoneDepth {
        guard let depthMap = depthMap else {
            return LiDARZoneDepth(leftMeters: nil, centerMeters: nil, rightMeters: nil)
        }

        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        if let conf = confidenceMap {
            CVPixelBufferLockBaseAddress(conf, .readOnly)
        }
        defer {
            if let conf = confidenceMap {
                CVPixelBufferUnlockBaseAddress(conf, .readOnly)
            }
        }

        guard let baseAddress = CVPixelBufferGetBaseAddress(depthMap) else {
            return LiDARZoneDepth(leftMeters: nil, centerMeters: nil, rightMeters: nil)
        }
        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)

        let confBase = confidenceMap.flatMap { CVPixelBufferGetBaseAddress($0) }
        let confRowBytes = confidenceMap.map { CVPixelBufferGetBytesPerRow($0) } ?? 0

        func sampleZone(vMin: Float, vMax: Float) -> Float? {
            var samples: [Float] = []
            samples.reserveCapacity(20)
            for r in 0..<4 {
                let v = vMin + (vMax - vMin) * (Float(r) + 0.5) / 4.0
                let py = min(max(Int(v * Float(height - 1)), 0), height - 1)
                let rowPtr = baseAddress.advanced(by: py * bytesPerRow).assumingMemoryBound(to: Float32.self)
                let confPtr = confBase?.advanced(by: py * confRowBytes).assumingMemoryBound(to: UInt8.self)
                for c in 0..<5 {
                    let u: Float = 0.30 + 0.42 * (Float(c) + 0.5) / 5.0
                    let px = min(max(Int(u * Float(width - 1)), 0), width - 1)
                    // 仅保留高置信度 LiDAR 点，彻底屏蔽玻璃反光、天空和窗外远景假距离
                    if let cp = confPtr, cp[px] < 2 { continue }
                    let d = rowPtr[px]
                    if d.isFinite && d >= 0.20 && d <= 4.5 {
                        samples.append(d)
                    }
                }
            }
            guard samples.count >= 6 else { return nil }
            samples.sort()
            return samples[samples.count / 4]
        }

        let left = sampleZone(vMin: 0.66, vMax: 0.92)
        let center = sampleZone(vMin: 0.34, vMax: 0.66)
        let right = sampleZone(vMin: 0.08, vMax: 0.34)
        return LiDARZoneDepth(leftMeters: left, centerMeters: center, rightMeters: right)
    }

    // MARK: - 2D 检测框 + LiDAR 深度 → ARKit 3D 世界坐标反投影

    static func worldPosition(
        for visionBox: CGRect,
        distance: Float,
        packet: CameraFramePacket
    ) -> SIMD3<Float>? {
        guard distance.isFinite, distance >= 0.12, distance <= 6.5 else { return nil }

        let u = Float(1.0 - visionBox.midY)
        let v = Float(1.0 - visionBox.midX)
        let px = u * Float(packet.imageResolution.width)
        let py = v * Float(packet.imageResolution.height)

        let fx = packet.cameraIntrinsics.columns.0.x
        let fy = packet.cameraIntrinsics.columns.1.y
        let cx = packet.cameraIntrinsics.columns.2.x
        let cy = packet.cameraIntrinsics.columns.2.y
        guard fx > 1, fy > 1 else { return nil }

        let xCam = (px - cx) / fx * distance
        let yCam = -(py - cy) / fy * distance
        let zCam = -distance

        let localPos = SIMD4<Float>(xCam, yCam, zCam, 1.0)
        let worldPos = packet.cameraTransform * localPos
        return SIMD3<Float>(worldPos.x, worldPos.y, worldPos.z)
    }

    /// 【3D 世界坐标 → 竖屏 2D 归一化像素精准投影（< 0.001ms，worldPosition 的严格逆变换！）】
    /// 导航/纠偏阶段，直接把已知物品的 3D 坐标投到当前 1080×1920 画面上，只把目标周围一小块裁出来按 384~448px 极速推理，
    /// 用低分辨率的耗时（~0.35s）换取等效 1400px 望远镜级清晰度，彻底解决远处鞋子低分看不见的痛点！
    static func projectWorldToPortraitNormalized(
        worldPos: SIMD3<Float>,
        packet: CameraFramePacket
    ) -> (point: CGPoint, depthZ: Float)? {
        let local4 = simd_inverse(packet.cameraTransform) * SIMD4<Float>(worldPos.x, worldPos.y, worldPos.z, 1.0)
        let depthZ = -local4.z
        guard depthZ > 0.15, depthZ < 12.0 else { return nil }

        let fx = packet.cameraIntrinsics.columns.0.x
        let fy = packet.cameraIntrinsics.columns.1.y
        let cx = packet.cameraIntrinsics.columns.2.x
        let cy = packet.cameraIntrinsics.columns.2.y
        guard fx > 1, fy > 1, packet.imageResolution.width > 1, packet.imageResolution.height > 1 else { return nil }

        let px = fx * (local4.x / depthZ) + cx
        let py = cy - fy * (local4.y / depthZ)
        let u = CGFloat(px) / packet.imageResolution.width
        let v = CGFloat(py) / packet.imageResolution.height
        let portraitX = 1.0 - v
        let portraitY = u
        guard portraitX >= -0.05 && portraitX <= 1.05 && portraitY >= -0.05 && portraitY <= 1.05 else {
            return nil
        }
        return (CGPoint(x: max(0, min(1, portraitX)), y: max(0, min(1, portraitY))), depthZ)
    }

    /// 计算当前相机位置/朝向到某个历史 3D 世界坐标的水平偏转角（度，正=右转，负=左转）与直线距离（米）
    static func relativeBearingAndDistance(
        from currentTransform: simd_float4x4,
        to targetWorldPos: SIMD3<Float>
    ) -> (angleDegrees: Float, distanceMeters: Float) {
        let camPos = SIMD3<Float>(
            currentTransform.columns.3.x,
            currentTransform.columns.3.y,
            currentTransform.columns.3.z
        )
        let delta = targetWorldPos - camPos
        let distance = simd_length(delta)

        let fwd3 = -SIMD3<Float>(
            currentTransform.columns.2.x,
            currentTransform.columns.2.y,
            currentTransform.columns.2.z
        )
        let fwdXZ = SIMD2<Float>(fwd3.x, fwd3.z)
        let fwdLen = simd_length(fwdXZ)
        guard fwdLen > 1e-4 else { return (0, distance) }

        let fNorm = fwdXZ / fwdLen
        // 右手 Y-up 坐标系中，水平右侧向量 = cross(forward, up) = (-fz, fx)
        let rightNorm = SIMD2<Float>(-fNorm.y, fNorm.x)

        let targetXZ = SIMD2<Float>(delta.x, delta.z)
        let fwdDot = simd_dot(targetXZ, fNorm)
        let rightDot = simd_dot(targetXZ, rightNorm)
        let angleRad = atan2(rightDot, fwdDot) // 0 = 正前方，+90° = 正右方，-90° = 正左方，±180° = 正后方
        return (angleRad * 180.0 / .pi, distance)
    }

    /// 【任意站位 3D 完整指向角计算】：从用户当前所在任意空间坐标，计算镜头指向目标 3D 物理点所需的：
    /// - yawDeg：水平偏转角（度，正=右转，负=左转）
    /// - pitchErrDeg：竖直俯仰差（度，正=镜头需向上抬，负=镜头需向下压），严格按当前站位到目标的真实三维仰角动态重算！
    /// - horizontalDist / distance3D：水平距离与三维直线距离（米）
    static func relative3DBearing(
        from currentTransform: simd_float4x4,
        to targetWorldPos: SIMD3<Float>
    ) -> (yawDeg: Float, pitchErrDeg: Float, horizontalDist: Float, distance3D: Float) {
        let camPos = SIMD3<Float>(
            currentTransform.columns.3.x,
            currentTransform.columns.3.y,
            currentTransform.columns.3.z
        )
        let delta = targetWorldPos - camPos
        let dist3D = simd_length(delta)
        let horizDist = hypot(delta.x, delta.z)

        let fwd3 = simd_normalize(-SIMD3<Float>(
            currentTransform.columns.2.x,
            currentTransform.columns.2.y,
            currentTransform.columns.2.z
        ))

        var yawDeg: Float = 0
        let fwdXZ = SIMD2<Float>(fwd3.x, fwd3.z)
        let fwdLen = simd_length(fwdXZ)
        if fwdLen > 1e-4 && horizDist > 1e-4 {
            let fNorm = fwdXZ / fwdLen
            let rightNorm = SIMD2<Float>(-fNorm.y, fNorm.x)
            let targetXZ = SIMD2<Float>(delta.x, delta.z)
            yawDeg = atan2(simd_dot(targetXZ, rightNorm), simd_dot(targetXZ, fNorm)) * 180.0 / .pi
        }

        let currentPitchDeg = asin(max(-1.0, min(1.0, fwd3.y))) * 180.0 / .pi
        let targetElevationDeg = atan2(delta.y, max(0.05, horizDist)) * 180.0 / .pi
        let pitchErrDeg = targetElevationDeg - currentPitchDeg
        return (yawDeg, pitchErrDeg, horizDist, dist3D)
    }

    /// 纯向量加减乘除：P_local = Rᵀ * (P_obj - P_user)
    /// 将世界 3D 坐标实时变换到用户当前蹲起/移动后的镜头局部坐标系（右+/左-、高+/低-、前+/后-），耗时 < 0.001ms！
    struct CameraLocalCoords {
        let rightMeters: Float
        let upMeters: Float
        let forwardMeters: Float
        let yawDeg: Float
        let pitchErrDeg: Float
        let distance3D: Float
    }

    static func transformToCameraLocal(
        worldPos: SIMD3<Float>,
        from currentTransform: simd_float4x4
    ) -> CameraLocalCoords {
        let camPos = SIMD3<Float>(
            currentTransform.columns.3.x,
            currentTransform.columns.3.y,
            currentTransform.columns.3.z
        )
        let delta = worldPos - camPos
        let dist3D = simd_length(delta)

        // 水平地面正交基（锁死重力 Y 轴朝上，人蹲下/抬头时右/前/上直觉始终与人体对齐！）
        let fwd3 = simd_normalize(-SIMD3<Float>(
            currentTransform.columns.2.x,
            currentTransform.columns.2.y,
            currentTransform.columns.2.z
        ))
        let fwdXZ = SIMD2<Float>(fwd3.x, fwd3.z)
        let fwdLen = simd_length(fwdXZ)
        let fNorm = fwdLen > 1e-4 ? (fwdXZ / fwdLen) : SIMD2<Float>(0, -1)
        let rNorm = SIMD2<Float>(-fNorm.y, fNorm.x)

        let targetXZ = SIMD2<Float>(delta.x, delta.z)
        let forwardM = simd_dot(targetXZ, fNorm)
        let rightM = simd_dot(targetXZ, rNorm)
        let upM = delta.y

        let horizDist = hypot(delta.x, delta.z)
        let yawDeg = horizDist > 1e-4 ? atan2(rightM, forwardM) * 180.0 / .pi : 0
        let currentPitchDeg = asin(max(-1.0, min(1.0, fwd3.y))) * 180.0 / .pi
        let targetElevDeg = atan2(upM, max(0.05, horizDist)) * 180.0 / .pi
        return CameraLocalCoords(
            rightMeters: rightM,
            upMeters: upM,
            forwardMeters: forwardM,
            yawDeg: yawDeg,
            pitchErrDeg: targetElevDeg - currentPitchDeg,
            distance3D: dist3D
        )
    }

    /// 【冻结帧深度快照（仅 ~240KB 纯内存数组，立即归还 ARFrame 缓冲池，零阻塞零位姿错帧！）】
    /// 在 3 秒高清多切片精细建图期间，所有 1536px 等效切片共用同一毫秒冻结的高清图 + 同一毫秒 LiDAR 深度图 + 相机位姿！
    struct FrozenDepthSnapshot {
        let depthWidth: Int
        let depthHeight: Int
        let depths: [Float]
        let confidences: [UInt8]
        let hasConfidence: Bool
        let cameraTransform: simd_float4x4
        let cameraIntrinsics: simd_float3x3
        let imageResolution: CGSize
        let pitchDegrees: Float
        let floorY: Float?

        init(packet: CameraFramePacket) {
            self.cameraTransform = packet.cameraTransform
            self.cameraIntrinsics = packet.cameraIntrinsics
            self.imageResolution = packet.imageResolution
            self.pitchDegrees = packet.pitchDegrees
            self.floorY = packet.floorY

            if let dm = packet.depthMap {
                CVPixelBufferLockBaseAddress(dm, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(dm, .readOnly) }
                let w = CVPixelBufferGetWidth(dm)
                let h = CVPixelBufferGetHeight(dm)
                let rowBytes = CVPixelBufferGetBytesPerRow(dm)
                self.depthWidth = w
                self.depthHeight = h

                var dArr = [Float](repeating: .nan, count: w * h)
                if let base = CVPixelBufferGetBaseAddress(dm) {
                    for y in 0..<h {
                        let rowPtr = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float32.self)
                        let dstOffset = y * w
                        for x in 0..<w {
                            dArr[dstOffset + x] = rowPtr[x]
                        }
                    }
                }
                self.depths = dArr

                if let cm = packet.confidenceMap {
                    CVPixelBufferLockBaseAddress(cm, .readOnly)
                    defer { CVPixelBufferUnlockBaseAddress(cm, .readOnly) }
                    let cw = CVPixelBufferGetWidth(cm)
                    let ch = CVPixelBufferGetHeight(cm)
                    let cRowBytes = CVPixelBufferGetBytesPerRow(cm)
                    if cw == w && ch == h, let cBase = CVPixelBufferGetBaseAddress(cm) {
                        var cArr = [UInt8](repeating: 2, count: w * h)
                        for y in 0..<h {
                            let cPtr = cBase.advanced(by: y * cRowBytes).assumingMemoryBound(to: UInt8.self)
                            let dstOffset = y * w
                            for x in 0..<w {
                                cArr[dstOffset + x] = cPtr[x]
                            }
                        }
                        self.confidences = cArr
                        self.hasConfidence = true
                    } else {
                        self.confidences = []
                        self.hasConfidence = false
                    }
                } else {
                    self.confidences = []
                    self.hasConfidence = false
                }
            } else {
                self.depthWidth = 0
                self.depthHeight = 0
                self.depths = []
                self.confidences = []
                self.hasConfidence = false
            }
        }

        /// 从冻结深度快照里采样检测框内 30% 前景分位高置信度 LiDAR 距离（米）
        func sampleDistanceMeters(for visionBox: CGRect) -> Float? {
            guard depthWidth > 0, depthHeight > 0, !depths.isEmpty else { return nil }
            let centerU = 1.0 - visionBox.midY
            let centerV = 1.0 - visionBox.midX
            let spanU = max(0.01, visionBox.height * 0.18)
            let spanV = max(0.01, visionBox.width * 0.18)

            var highSamples: [Float] = []
            var medSamples: [Float] = []
            highSamples.reserveCapacity(25)
            medSamples.reserveCapacity(25)

            for rStep in -2...2 {
                for cStep in -2...2 {
                    let u = min(max(centerU + CGFloat(cStep) * spanU * 0.5, 0.0), 0.999)
                    let v = min(max(centerV + CGFloat(rStep) * spanV * 0.5, 0.0), 0.999)
                    let px = Int(u * CGFloat(depthWidth - 1))
                    let py = Int(v * CGFloat(depthHeight - 1))
                    let idx = py * depthWidth + px
                    let conf: UInt8 = hasConfidence ? confidences[idx] : 2
                    if conf == 0 { continue }
                    let d = depths[idx]
                    if d.isFinite && d >= 0.20 && d <= 4.7 {
                        medSamples.append(d)
                        if conf >= 2 { highSamples.append(d) }
                    }
                }
            }
            if highSamples.count >= 3 {
                highSamples.sort()
                return highSamples[min(highSamples.count - 1, (highSamples.count * 30) / 100)]
            }
            if medSamples.count >= 4 {
                medSamples.sort()
                let q1 = medSamples[medSamples.count / 4]
                let q3 = medSamples[(medSamples.count * 3) / 4]
                if (q3 - q1) <= 0.35 {
                    return medSamples[min(medSamples.count - 1, (medSamples.count * 30) / 100)]
                }
            }
            return nil
        }

        /// 用冻结帧精确反投影物品 3D 坐标（Phase 0 P0.4 升级）：
        /// 1. 地面物体在 LiDAR 缺失或 > 2.8m 时，优先使用【底边中点 + ARPlaneAnchor 真实 floorY】地面射线求交；
        /// 2. 近处（<= 2.8m）或非地面物体用框内实测前景 LiDAR 深度（厘米级精度）；
        /// 3. 尚未检出 floorY 时，才退回默认地面高度 camY - 1.25m 兜底。
        func exactWorldPosition(for visionBox: CGRect, allowFloorRayFallback: Bool = true) -> (worldPos: SIMD3<Float>, depth: Float, isEstimatedFar: Bool)? {
            let u = Float(1.0 - visionBox.midY)
            let v = Float(1.0 - visionBox.midX)
            let px = u * Float(imageResolution.width)
            let py = v * Float(imageResolution.height)
            let fx = cameraIntrinsics.columns.0.x
            let fy = cameraIntrinsics.columns.1.y
            let cx = cameraIntrinsics.columns.2.x
            let cy = cameraIntrinsics.columns.2.y
            guard fx > 1, fy > 1 else { return nil }

            let realZ = sampleDistanceMeters(for: visionBox)

            if allowFloorRayFallback,
               (realZ == nil || realZ! > 2.8),
               let fyReal = floorY,
               let groundHit = ARCameraEngine.groundContactWorldPosition(
                   for: visionBox,
                   floorY: fyReal,
                   cameraTransform: cameraTransform,
                   cameraIntrinsics: cameraIntrinsics,
                   imageResolution: imageResolution
               ) {
                return (groundHit.worldPos, groundHit.distance, realZ == nil)
            }

            if let z = realZ {
                let xCam = (px - cx) / fx * z
                let yCam = -(py - cy) / fy * z
                let world4 = cameraTransform * SIMD4<Float>(xCam, yCam, -z, 1.0)
                return (SIMD3<Float>(world4.x, world4.y, world4.z), z, false)
            }

            if allowFloorRayFallback {
                let targetFloorY = floorY ?? (cameraTransform.columns.3.y - 1.25)
                if let groundHit = ARCameraEngine.groundContactWorldPosition(
                    for: visionBox,
                    floorY: targetFloorY,
                    cameraTransform: cameraTransform,
                    cameraIntrinsics: cameraIntrinsics,
                    imageResolution: imageResolution
                ) {
                    return (groundHit.worldPos, groundHit.distance, true)
                }
            }
            return nil
        }
    }

    /// 提取当前镜头相对于 (0,0,0) 世界原点的实时 3D 位姿遥测（用于调试显示人蹲下/走动的 X, Y, Z 与偏航/俯仰角）
    static func cameraPoseTelemetry(from transform: simd_float4x4) -> (pos: SIMD3<Float>, yawDeg: Float, pitchDeg: Float) {
        let pos = SIMD3<Float>(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
        let fwd = simd_normalize(-SIMD3<Float>(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z))
        let pitchDeg = asin(max(-1.0, min(1.0, fwd.y))) * 180.0 / .pi
        let yawDeg = atan2(fwd.x, -fwd.z) * 180.0 / .pi
        return (pos, yawDeg, pitchDeg)
    }
}
