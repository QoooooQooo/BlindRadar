import Foundation
import CoreVideo
import CoreImage
import UIKit
import ARKit
import simd

/// 空间 3D 物品锚点图谱 & 10 分钟关键视角缓存（内存占用 < 3 MB，绝不触发 Jetsam 闪退）：
/// 1. RememberedObject：把场景扫描或定向寻物发现的每一个物体绑定到真实 ARKit ARAnchor + 3D 世界坐标（保留 30 分钟）
/// 2. MemoryKeyframe：按视角变化门控（转角 >= 25° 或移动 >= 0.45m）保存最近 10 分钟最多 80 张轻量 JPEG（每张 ~35KB），
///    随时支持“先全屋扫描建锚点 → 再直接按锚点找物指路”以及“刚才有没有看到剪刀”历史回溯！
final class SpatialMemoryBuffer {

    struct RememberedObject: Identifiable {
        let id: UUID
        let arAnchorID: UUID?
        let name: String
        let detailLabel: String
        var worldPosition: SIMD3<Float>
        let timestamp: Date
        /// 多次观测收敛后的 3D 位置标准差（米），越小越稳
        var stdDevMeters: Float? = nil
        var observationCount: Int = 1
    }

    /// 【真三维空间体素坐标系节点（0.45m 立体格 + Welford 均值/方差在线收敛 + 高/中/低分层）】
    /// - 以初始站立点为 (0,0,0) 原点，直接按真实三维坐标 (X, Y, Z) 存储文字与物体观测
    /// - 多角度反复扫描同一物理空间时，自动汇入同一个 3D 体素格并通过 Welford 方差算法收窄坐标误差、踢出 >2.5σ 异常跳点
    /// - 人蹲下、起身、移动到任意角落，纯向量 Rᵀ(P_obj - P_user) <0.02ms 实时重算所有体素相对镜头的三维坐标与仰角！
    struct SpatialVoxelNode: Identifiable, Codable {
        let id: UUID
        let voxelKey: String
        /// 收敛后的 3D 均值世界坐标（米）
        var meanX: Float
        var meanY: Float
        var meanZ: Float
        /// Welford 在线方差累积平方和（用于 O(1) 实时计算方差与踢除噪点）
        var m2X: Float
        var m2Y: Float
        var m2Z: Float
        var observationCount: Int
        /// 高度层标签（高处 / 中层 / 地面）
        var heightTier: String
        /// 该三维体素格内记录的纯中文物品/描述词条（多视角自动去重融合）
        var entries: [String]
        /// 固定大件骨架词
        var landmarks: [String]
        /// 是否经过 Qwen bbox_2d + 特写验真锁定过真实物理物体
        var isVerifiedObject: Bool
        var arAnchorID: UUID?
        var lastUpdated: Date

        var worldPosition: SIMD3<Float> { SIMD3<Float>(meanX, meanY, meanZ) }

        /// 3D 合成位置标准差 σ（米）：单次观测默认 0.18m，多次收敛后迅速缩窄至 0.02~0.06m！
        var stdDevMeters: Float {
            guard observationCount >= 2 else { return isVerifiedObject ? 0.06 : 0.18 }
            let denom = Float(observationCount - 1)
            let v = max(0, (m2X + m2Y + m2Z) / denom)
            return min(0.60, sqrt(v))
        }

        var shortTitle: String {
            let first = entries.first ?? "空间格"
            let clause = first.components(separatedBy: CharacterSet(charactersIn: "，,、；;。")).first ?? first
            return String(clause.prefix(6))
        }

        var compactCoordTag: String {
            String(format: "(%.1f,%.1f,%.1f)", meanX, meanY, meanZ)
        }
    }

    /// 永久固定大件骨架词库（ConceptGraphs + Khronos：大件不会自己走路，用来做相对关系锚定 & 4-DoF 走动漂移自校准！）
    static let staticLandmarkKeywords: [String] = [
        "冰箱", "冰柜", "防盗门", "门", "门把手", "窗户", "阳台",
        "餐桌", "书桌", "茶几", "桌子", "沙发", "床", "衣柜", "鞋柜", "床头柜", "柜子",
        "电视", "洗衣机", "空调", "油烟机", "燃气灶", "微波炉", "水龙头", "洗手池", "马桶",
        "灯开关", "开关", "插座", "楼梯"
    ]

    static func isStaticLandmark(_ name: String) -> Bool {
        staticLandmarkKeywords.contains(where: { name.contains($0) })
    }

    /// 从区域文字描述里自动抽取出该区域内最醒目的固定大件骨架（如“桌子”、“冰箱”、“沙发”、“门”）
    static func extractLandmarks(fromText text: String) -> [String] {
        var found: [String] = []
        for lm in staticLandmarkKeywords {
            if text.contains(lm) && !found.contains(lm) {
                found.append(lm)
            }
            if found.count >= 4 { break }
        }
        return found
    }

    /// 【窄视野深度挂钩空间区域锚点（Tight-FOV Depth-Coupled Zone Card + ConceptGraphs + Khronos）】
    /// 左侧 / 正前 / 右侧 三个窄子区各自独立绑定自己的 LiDAR 纵深 3D 表面坐标（绝不共用一个镜头中心点！），
    /// 寻物时先从任意站位把镜头对准目标子区 3D 坐标原地搜索，锁定真实物品后再引导走近！
    struct SpatialCaptionCard: Identifiable, Codable {
        let id: UUID
        var arAnchorID: UUID?
        let zoneIndex: Int
        let pitchTag: String
        let pitchDegrees: Float
        /// 正前窄子区的真实 3D 表面坐标（随 ARKit SLAM 闭环与 4-DoF 地标自校准实时同步！）
        var anchorX: Float
        var anchorY: Float
        var anchorZ: Float
        /// 左侧窄子区的独立深度挂钩 3D 表面坐标
        var leftAnchorX: Float
        var leftAnchorY: Float
        var leftAnchorZ: Float
        /// 右侧窄子区的独立深度挂钩 3D 表面坐标
        var rightAnchorX: Float
        var rightAnchorY: Float
        var rightAnchorZ: Float
        let camX: Float
        let camY: Float
        let camZ: Float
        let fwdX: Float
        let fwdY: Float
        let fwdZ: Float
        let rightX: Float
        let rightY: Float
        let rightZ: Float
        let leftText: String
        let centerText: String
        let rightText: String
        let fullText: String
        /// 该区域内的固定大件骨架列表（如 ["桌子", "冰箱"]），供盲人建立“在桌子旁/冰箱旁”心理地图！
        let landmarks: [String]
        let leftDistM: Float?
        let centerDistM: Float?
        let rightDistM: Float?
        let timestamp: Date

        enum CodingKeys: String, CodingKey {
            case id, arAnchorID, zoneIndex, pitchTag, pitchDegrees
            case anchorX, anchorY, anchorZ
            case leftAnchorX, leftAnchorY, leftAnchorZ
            case rightAnchorX, rightAnchorY, rightAnchorZ
            case camX, camY, camZ, fwdX, fwdY, fwdZ, rightX, rightY, rightZ
            case leftText, centerText, rightText, fullText, landmarks
            case leftDistM, centerDistM, rightDistM, timestamp
        }

        init(
            id: UUID, arAnchorID: UUID?, zoneIndex: Int, pitchTag: String, pitchDegrees: Float,
            anchorPos: SIMD3<Float>,
            leftAnchorPos: SIMD3<Float>,
            rightAnchorPos: SIMD3<Float>,
            camX: Float, camY: Float, camZ: Float,
            fwdX: Float, fwdY: Float, fwdZ: Float,
            rightX: Float, rightY: Float, rightZ: Float,
            leftText: String, centerText: String, rightText: String, fullText: String,
            landmarks: [String],
            leftDistM: Float?, centerDistM: Float?, rightDistM: Float?, timestamp: Date
        ) {
            self.id = id; self.arAnchorID = arAnchorID; self.zoneIndex = zoneIndex; self.pitchTag = pitchTag; self.pitchDegrees = pitchDegrees
            self.anchorX = anchorPos.x; self.anchorY = anchorPos.y; self.anchorZ = anchorPos.z
            self.leftAnchorX = leftAnchorPos.x; self.leftAnchorY = leftAnchorPos.y; self.leftAnchorZ = leftAnchorPos.z
            self.rightAnchorX = rightAnchorPos.x; self.rightAnchorY = rightAnchorPos.y; self.rightAnchorZ = rightAnchorPos.z
            self.camX = camX; self.camY = camY; self.camZ = camZ
            self.fwdX = fwdX; self.fwdY = fwdY; self.fwdZ = fwdZ
            self.rightX = rightX; self.rightY = rightY; self.rightZ = rightZ
            self.leftText = leftText; self.centerText = centerText; self.rightText = rightText; self.fullText = fullText
            self.landmarks = landmarks
            self.leftDistM = leftDistM; self.centerDistM = centerDistM; self.rightDistM = rightDistM; self.timestamp = timestamp
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            id = try c.decode(UUID.self, forKey: .id)
            arAnchorID = try c.decodeIfPresent(UUID.self, forKey: .arAnchorID)
            zoneIndex = try c.decode(Int.self, forKey: .zoneIndex)
            pitchTag = try c.decode(String.self, forKey: .pitchTag)
            pitchDegrees = try c.decodeIfPresent(Float.self, forKey: .pitchDegrees) ?? 0
            camX = try c.decode(Float.self, forKey: .camX)
            camY = try c.decode(Float.self, forKey: .camY)
            camZ = try c.decode(Float.self, forKey: .camZ)
            fwdX = try c.decode(Float.self, forKey: .fwdX)
            fwdY = try c.decode(Float.self, forKey: .fwdY)
            fwdZ = try c.decode(Float.self, forKey: .fwdZ)
            rightX = try c.decode(Float.self, forKey: .rightX)
            rightY = try c.decode(Float.self, forKey: .rightY)
            rightZ = try c.decode(Float.self, forKey: .rightZ)
            leftText = try c.decode(String.self, forKey: .leftText)
            centerText = try c.decode(String.self, forKey: .centerText)
            rightText = try c.decode(String.self, forKey: .rightText)
            fullText = try c.decode(String.self, forKey: .fullText)
            landmarks = try c.decodeIfPresent([String].self, forKey: .landmarks) ?? SpatialMemoryBuffer.extractLandmarks(fromText: fullText)
            leftDistM = try c.decodeIfPresent(Float.self, forKey: .leftDistM)
            centerDistM = try c.decodeIfPresent(Float.self, forKey: .centerDistM)
            rightDistM = try c.decodeIfPresent(Float.self, forKey: .rightDistM)
            timestamp = try c.decode(Date.self, forKey: .timestamp)

            let cam = SIMD3<Float>(camX, camY, camZ)
            let fwd = simd_normalize(SIMD3<Float>(fwdX, fwdY, fwdZ))
            let right = simd_normalize(SIMD3<Float>(rightX, rightY, rightZ))
            let defaultCenter = cam + fwd * (centerDistM ?? 2.2)
            anchorX = try c.decodeIfPresent(Float.self, forKey: .anchorX) ?? defaultCenter.x
            anchorY = try c.decodeIfPresent(Float.self, forKey: .anchorY) ?? defaultCenter.y
            anchorZ = try c.decodeIfPresent(Float.self, forKey: .anchorZ) ?? defaultCenter.z

            let cPos = SIMD3<Float>(anchorX, anchorY, anchorZ)
            let fallbackSpan = max(0.25, min(0.75, (centerDistM ?? 2.0) * 0.22))
            let defLeft = cPos - right * fallbackSpan
            let defRight = cPos + right * fallbackSpan
            leftAnchorX = try c.decodeIfPresent(Float.self, forKey: .leftAnchorX) ?? defLeft.x
            leftAnchorY = try c.decodeIfPresent(Float.self, forKey: .leftAnchorY) ?? defLeft.y
            leftAnchorZ = try c.decodeIfPresent(Float.self, forKey: .leftAnchorZ) ?? defLeft.z
            rightAnchorX = try c.decodeIfPresent(Float.self, forKey: .rightAnchorX) ?? defRight.x
            rightAnchorY = try c.decodeIfPresent(Float.self, forKey: .rightAnchorY) ?? defRight.y
            rightAnchorZ = try c.decodeIfPresent(Float.self, forKey: .rightAnchorZ) ?? defRight.z
        }

        var zoneTitle: String { "区域\(zoneIndex)" }
        var anchorPosition: SIMD3<Float> { SIMD3<Float>(anchorX, anchorY, anchorZ) }
        var leftAnchorPosition: SIMD3<Float> { SIMD3<Float>(leftAnchorX, leftAnchorY, leftAnchorZ) }
        var rightAnchorPosition: SIMD3<Float> { SIMD3<Float>(rightAnchorX, rightAnchorY, rightAnchorZ) }
        var cameraPos: SIMD3<Float> { SIMD3<Float>(camX, camY, camZ) }
        var cameraForward: SIMD3<Float> { simd_normalize(SIMD3<Float>(fwdX, fwdY, fwdZ)) }
        var cameraRight: SIMD3<Float> { simd_normalize(SIMD3<Float>(rightX, rightY, rightZ)) }

        /// 返回该窄子区各自独立深度挂钩的真实 3D 表面坐标（左侧/正前/右侧各用各的实测纵深落点！）
        func estimatedWorldPosition(forZone zone: String) -> SIMD3<Float> {
            switch zone {
            case "左侧":
                return leftAnchorPosition
            case "右侧":
                return rightAnchorPosition
            default:
                return anchorPosition
            }
        }
    }

    struct MemoryKeyframe {
        let id: UUID
        let jpegData: Data
        let timestamp: Date
        let cameraTransform: simd_float4x4
        let summaryText: String
    }

    /// 关键视角帧保留时长：1200 秒（20 分钟！每张压缩至 ~25KB，最多 60 张总计 < 1.5MB，绝不触发闪退）
    let keyframeRetentionSeconds: TimeInterval = 1200.0
    /// 3D 物品空间锚点保留时长：持久化存储（最长保留 30 天，同一空间下次打开直接恢复复用！）
    let anchorRetentionSeconds: TimeInterval = 86400.0 * 30.0
    /// 最多保留 60 个不同视角关键帧（总内存 < 1.5MB，安全覆盖同一空间 20 分钟慢速扫视）
    let maxKeyframes: Int = 60

    private struct PersistedAnchorRecord: Codable {
        let id: UUID
        let arAnchorID: UUID?
        let name: String
        let detailLabel: String
        let x: Float
        let y: Float
        let z: Float
        let timestamp: Date
    }

    private static var persistedCatalogURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let dir = docs.appendingPathComponent("SavedRooms", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("default_room_anchors.json")
    }

    private static var persistedCaptionsURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let dir = docs.appendingPathComponent("SavedRooms", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("default_room_captions.json")
    }

    private static var persistedVoxelsURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let dir = docs.appendingPathComponent("SavedRooms", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("default_room_voxels.json")
    }

    private var rememberedObjects: [RememberedObject] = []
    private var captionCards: [SpatialCaptionCard] = []
    private var voxelNodes: [SpatialVoxelNode] = []
    private var keyframes: [MemoryKeyframe] = []
    private var walkingTrailXZ: [SIMD2<Float>] = []
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let srgbColorSpace = CGColorSpace(name: CGColorSpace.sRGB)!

    private var lastCaptureTransform: simd_float4x4?
    private var lastCaptureTime: Date = .distantPast

    init() {
        // 盲人安全防漂移铁律：每次启动保持全新空白空间，绝不自动载入上次启动/其他房间的历史锚点误导寻物！
    }

    var voxelCount: Int { voxelNodes.count }

    func allVoxelNodesSnapshot() -> [SpatialVoxelNode] {
        voxelNodes
    }

    func voxelNode(byID id: UUID) -> SpatialVoxelNode? {
        voxelNodes.first(where: { $0.id == id })
    }

    func voxelVarianceSummary() -> (total: Int, verified: Int, avgStdDevM: Float) {
        guard !voxelNodes.isEmpty else { return (0, 0, 0) }
        let verified = voxelNodes.filter { $0.isVerifiedObject }.count
        let sumSigma = voxelNodes.reduce(Float(0)) { $0 + $1.stdDevMeters }
        return (voxelNodes.count, verified, sumSigma / Float(voxelNodes.count))
    }

    func loadPersistedVoxels() {
        guard let data = try? Data(contentsOf: Self.persistedVoxelsURL),
              let loaded = try? JSONDecoder().decode([SpatialVoxelNode].self, from: data) else {
            return
        }
        voxelNodes = loaded
    }

    func savePersistedVoxels() {
        if let data = try? JSONEncoder().encode(voxelNodes) {
            try? data.write(to: Self.persistedVoxelsURL, options: .atomic)
        }
    }

    /// 【真 3D 坐标写入 + Welford 方差收敛】：
    /// 按 0.45m 三维体素量化，多角度观测同一空间自动融合并收窄均值/方差，偏离 >2.5σ 噪点自动拦截！
    @discardableResult
    func upsertVoxelObservation(
        worldPos: SIMD3<Float>,
        text: String,
        heightHint: String? = nil,
        isVerified: Bool = false,
        arAnchorID: UUID? = nil
    ) -> SpatialVoxelNode? {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty, clean != "无", clean != "无。" else { return nil }

        let voxelSize: Float = 0.45
        let gx = Int(floor(worldPos.x / voxelSize))
        let gy = Int(floor(worldPos.y / voxelSize))
        let gz = Int(floor(worldPos.z / voxelSize))
        let key = "\(gx)_\(gy)_\(gz)"

        let inferredHeight: String
        if let h = heightHint, !h.isEmpty {
            inferredHeight = h
        } else if worldPos.y >= 0.30 {
            inferredHeight = "高处"
        } else if worldPos.y <= -0.45 {
            inferredHeight = "地面"
        } else {
            inferredHeight = "中层"
        }

        let newLandmarks = Self.extractLandmarks(fromText: clean)

        // 先匹配同体素键，或距离 < 0.36m 的邻近同高度层体素（防正好落在网格边界裂成两个）
        let matchIdx = voxelNodes.firstIndex(where: { $0.voxelKey == key })
            ?? voxelNodes.firstIndex(where: {
                simd_distance($0.worldPosition, worldPos) < 0.36 && $0.heightTier == inferredHeight
            })

        if let idx = matchIdx {
            var node = voxelNodes[idx]
            let prevMean = node.worldPosition
            let dist = simd_distance(prevMean, worldPos)
            let sigma = node.stdDevMeters

            // 方差门控：已收敛（>=3次观测）且非验真单品时，若单帧跳点偏离 > max(0.32m, 2.5σ)，判定为反光/穿墙噪点，不拖偏坐标！
            let acceptCoordUpdate = isVerified || node.observationCount < 3 || dist <= max(0.32, sigma * 2.5)
            if acceptCoordUpdate {
                let weight: Int = isVerified ? 2 : 1
                for _ in 0..<weight {
                    node.observationCount += 1
                    let n = Float(node.observationCount)
                    let dx1 = worldPos.x - node.meanX
                    let dy1 = worldPos.y - node.meanY
                    let dz1 = worldPos.z - node.meanZ
                    node.meanX += dx1 / n
                    node.meanY += dy1 / n
                    node.meanZ += dz1 / n
                    let dx2 = worldPos.x - node.meanX
                    let dy2 = worldPos.y - node.meanY
                    let dz2 = worldPos.z - node.meanZ
                    node.m2X += dx1 * dx2
                    node.m2Y += dy1 * dy2
                    node.m2Z += dz1 * dz2
                }
            }

            if !node.entries.contains(where: { $0 == clean || ($0.count >= 4 && $0.contains(clean)) }) {
                node.entries.insert(clean, at: 0)
                if node.entries.count > 6 {
                    node.entries = Array(node.entries.prefix(6))
                }
            }
            for lm in newLandmarks where !node.landmarks.contains(lm) {
                node.landmarks.append(lm)
            }
            if isVerified { node.isVerifiedObject = true }
            if node.arAnchorID == nil, let arID = arAnchorID { node.arAnchorID = arID }
            node.lastUpdated = Date()
            voxelNodes[idx] = node
            savePersistedVoxels()
            return node
        } else {
            let newNode = SpatialVoxelNode(
                id: UUID(),
                voxelKey: key,
                meanX: worldPos.x,
                meanY: worldPos.y,
                meanZ: worldPos.z,
                m2X: 0, m2Y: 0, m2Z: 0,
                observationCount: isVerified ? 2 : 1,
                heightTier: inferredHeight,
                entries: [clean],
                landmarks: newLandmarks,
                isVerifiedObject: isVerified,
                arAnchorID: arAnchorID,
                lastUpdated: Date()
            )
            voxelNodes.append(newNode)
            if voxelNodes.count > 120 {
                // 优先淘汰未验真且最旧的体素
                if let dropIdx = voxelNodes.firstIndex(where: { !$0.isVerifiedObject }) {
                    voxelNodes.remove(at: dropIdx)
                } else {
                    voxelNodes.removeFirst()
                }
            }
            savePersistedVoxels()
            return newNode
        }
    }

    func removeVoxelNode(id: UUID) {
        voxelNodes.removeAll { $0.id == id }
        savePersistedVoxels()
    }

    /// 0.02ms 真三维体素坐标检索：用纯向量 Rᵀ(P_obj - P_user) 实时算出任意站位/蹲起姿态下的三维方位与高度层！
    func searchVoxels(
        for query: String,
        currentTransform: simd_float4x4,
        excludedIDs: Set<UUID> = []
    ) -> (node: SpatialVoxelNode, local: ARCameraEngine.CameraLocalCoords, guidance: String)? {
        guard !voxelNodes.isEmpty else { return nil }
        var candidates: [(node: SpatialVoxelNode, local: ARCameraEngine.CameraLocalCoords)] = []
        for node in voxelNodes {
            if excludedIDs.contains(node.id) { continue }
            let combined = node.entries.joined(separator: " ")
            if MLXFastVLMProvider.matchesSemanticTarget(target: query, text: combined) {
                let local = ARCameraEngine.transformToCameraLocal(worldPos: node.worldPosition, from: currentTransform)
                candidates.append((node, local))
            }
        }
        // 优先选已验真或方差最小（σ 最小、最稳）、同级选最佳观察距离（0.9~3.0m）的 3D 体素！
        guard let hit = candidates.sorted(by: { a, b in
            if a.node.isVerifiedObject != b.node.isVerifiedObject { return a.node.isVerifiedObject }
            if abs(a.node.stdDevMeters - b.node.stdDevMeters) > 0.05 {
                return a.node.stdDevMeters < b.node.stdDevMeters
            }
            return a.local.distance3D < b.local.distance3D
        }).first else { return nil }

        let aimHint = Self.formatRemoteAimGuidance(
            yawDeg: hit.local.yawDeg,
            pitchErrDeg: hit.local.pitchErrDeg,
            distance: hit.local.distance3D
        )
        let nearbyLM = hit.node.landmarks.first(where: { !query.contains($0) })
        let locPhrase = nearbyLM.map { "在\($0)旁的\(hit.node.heightTier)" } ?? "在\(hit.node.heightTier)3D坐标"
        let guidance = "\(locPhrase)记录过\(query)，\(aimHint)"
        return (hit.node, hit.local, guidance)
    }

    var keyframeCount: Int {
        pruneExpired()
        return keyframes.count
    }

    var objectCount: Int {
        pruneExpired()
        return rememberedObjects.count
    }

    var captionCardCount: Int {
        captionCards.count
    }

    func allCaptionCardsSnapshot() -> [SpatialCaptionCard] {
        captionCards
    }

    func allRememberedObjectsSnapshot() -> [RememberedObject] {
        pruneExpired()
        return rememberedObjects
    }

    func keyframePositionsSnapshot() -> [SIMD2<Float>] {
        pruneExpired()
        return keyframes.map { SIMD2<Float>($0.cameraTransform.columns.3.x, $0.cameraTransform.columns.3.z) }
    }

    func walkingTrailSnapshot() -> [SIMD2<Float>] {
        walkingTrailXZ
    }

    /// 实时记录行走轨迹（每移动 0.25m 记 1 个点，最多保留 200 点，仅几 KB）
    func recordWalkingStep(transform: simd_float4x4) {
        let pos = SIMD2<Float>(transform.columns.3.x, transform.columns.3.z)
        if let last = walkingTrailXZ.last {
            guard simd_distance(last, pos) >= 0.25 else { return }
        }
        walkingTrailXZ.append(pos)
        if walkingTrailXZ.count > 200 {
            walkingTrailXZ.removeFirst(walkingTrailXZ.count - 200)
        }
    }

    /// 清理过期记忆（历史视角图保 20 分钟，持久化 3D 锚点长期保留直到物品变动或重扫）
    func pruneExpired() {
        let anchorCutoff = Date().addingTimeInterval(-anchorRetentionSeconds)
        let kfCutoff = Date().addingTimeInterval(-keyframeRetentionSeconds)
        rememberedObjects.removeAll { $0.timestamp < anchorCutoff }
        keyframes.removeAll { $0.timestamp < kfCutoff }
    }

    /// 将持久化磁盘上的物品 3D 锚点清单加载回内存（自动把旧版英文/乱码标签洗成纯中文并去重！）
    func loadPersistedObjects() {
        guard let data = try? Data(contentsOf: Self.persistedCatalogURL),
              let records = try? JSONDecoder().decode([PersistedAnchorRecord].self, from: data) else {
            return
        }
        var cleaned: [RememberedObject] = []
        var modified = false
        for rec in records {
            guard let zhName = ChineseObjectMap.normalizeVisualLabelToChinese(rec.name)
                    ?? ChineseObjectMap.normalizeVisualLabelToChinese(rec.detailLabel) else {
                modified = true
                continue
            }
            if zhName != rec.name || zhName != rec.detailLabel {
                modified = true
            }
            let pos = SIMD3<Float>(rec.x, rec.y, rec.z)
            if let idx = cleaned.firstIndex(where: { $0.name == zhName && simd_distance($0.worldPosition, pos) < 0.65 }) {
                cleaned[idx] = RememberedObject(
                    id: cleaned[idx].id,
                    arAnchorID: rec.arAnchorID ?? cleaned[idx].arAnchorID,
                    name: zhName,
                    detailLabel: zhName,
                    worldPosition: pos,
                    timestamp: max(cleaned[idx].timestamp, rec.timestamp)
                )
                modified = true
            } else {
                cleaned.append(RememberedObject(
                    id: rec.id,
                    arAnchorID: rec.arAnchorID,
                    name: zhName,
                    detailLabel: zhName,
                    worldPosition: pos,
                    timestamp: rec.timestamp
                ))
            }
        }
        rememberedObjects = cleaned
        pruneExpired()
        if modified {
            savePersistedObjects()
        }
    }

    /// 持久化写入 JSON 到磁盘，重启 App 或重回同一空间直接复用
    func savePersistedObjects() {
        let records = rememberedObjects.map {
            PersistedAnchorRecord(
                id: $0.id,
                arAnchorID: $0.arAnchorID,
                name: $0.name,
                detailLabel: $0.detailLabel,
                x: $0.worldPosition.x,
                y: $0.worldPosition.y,
                z: $0.worldPosition.z,
                timestamp: $0.timestamp
            )
        }
        if let data = try? JSONEncoder().encode(records) {
            try? data.write(to: Self.persistedCatalogURL, options: .atomic)
        }
    }

    /// 用 ARSession 最新的 SLAM 闭环校正锚点位置，同时同步校正【3D 物品锚点】与【大区域文字卡锚点】！
    /// 即使你原地旋转后再走动触发 ARKit 空间尺度重优化，所有区域大锚点也会随真实墙面刚性同步，绝不变形错位！
    func syncPositionsFromARSession(_ anchorPositions: [UUID: SIMD3<Float>]) {
        guard !anchorPositions.isEmpty else { return }
        var objChanged = false
        for idx in rememberedObjects.indices {
            if let arID = rememberedObjects[idx].arAnchorID,
               let livePos = anchorPositions[arID],
               simd_distance(rememberedObjects[idx].worldPosition, livePos) > 0.02 {
                rememberedObjects[idx].worldPosition = livePos
                objChanged = true
            }
        }
        if objChanged {
            savePersistedObjects()
        }

        var cardChanged = false
        for idx in captionCards.indices {
            if let arID = captionCards[idx].arAnchorID,
               let livePos = anchorPositions[arID],
               simd_distance(captionCards[idx].anchorPosition, livePos) > 0.02 {
                let delta = livePos - captionCards[idx].anchorPosition
                captionCards[idx].anchorX = livePos.x
                captionCards[idx].anchorY = livePos.y
                captionCards[idx].anchorZ = livePos.z
                captionCards[idx].leftAnchorX += delta.x
                captionCards[idx].leftAnchorY += delta.y
                captionCards[idx].leftAnchorZ += delta.z
                captionCards[idx].rightAnchorX += delta.x
                captionCards[idx].rightAnchorY += delta.y
                captionCards[idx].rightAnchorZ += delta.z
                cardChanged = true
            }
        }
        if cardChanged {
            savePersistedCaptionCards()
        }
    }

    /// 【VINS-Mono 轻量 4-DoF 固定大件地标自校准（< 0.05ms，零发热！）】：
    /// 当重新高精度实测到永不移动的固定大件（如冰箱/门/桌子/沙发/灯开关）且与旧存档偏差在 0.15m~1.6m 时，
    /// 冰箱不会自己长脚走——说明是人走动累积的平动漂移！用阻尼系数 0.55 平滑回正整屋所有区域和物品锚点！
    @discardableResult
    func applyStaticLandmarkDriftCorrection(landmarkName: String, observedPos: SIMD3<Float>) -> Float? {
        guard Self.isStaticLandmark(landmarkName) else { return nil }
        // 在已记住的固定大件里找最近的一枚同名地标
        guard let existing = rememberedObjects
            .filter({ MLXFastVLMProvider.matchesSemanticTarget(target: landmarkName, text: "\($0.name) \($0.detailLabel)") })
            .min(by: { simd_distance($0.worldPosition, observedPos) < simd_distance($1.worldPosition, observedPos) }) else {
            return nil
        }

        let delta = observedPos - existing.worldPosition
        let errDist = simd_length(delta)
        // 只对合理的走动漂移区间（0.15m ~ 1.60m）做阻尼刚体平移校准；小于 15cm 属正常测量抖动，大于 1.6m 可能是另一张桌子/另一扇门
        guard errDist >= 0.15 && errDist <= 1.60 else { return nil }

        // 水平 XZ 阻尼回正 0.55，重力 Y 仅微调 0.25（遵循 VINS-Mono 4-DoF 重力锁死原则！）
        let shift = SIMD3<Float>(delta.x * 0.55, delta.y * 0.25, delta.z * 0.55)
        for idx in rememberedObjects.indices {
            rememberedObjects[idx].worldPosition += shift
        }
        for idx in captionCards.indices {
            captionCards[idx].anchorX += shift.x
            captionCards[idx].anchorY += shift.y
            captionCards[idx].anchorZ += shift.z
            captionCards[idx].leftAnchorX += shift.x
            captionCards[idx].leftAnchorY += shift.y
            captionCards[idx].leftAnchorZ += shift.z
            captionCards[idx].rightAnchorX += shift.x
            captionCards[idx].rightAnchorY += shift.y
            captionCards[idx].rightAnchorZ += shift.z
        }
        for idx in voxelNodes.indices {
            voxelNodes[idx].meanX += shift.x
            voxelNodes[idx].meanY += shift.y
            voxelNodes[idx].meanZ += shift.z
        }
        savePersistedObjects()
        savePersistedCaptionCards()
        savePersistedVoxels()
        return errDist
    }

    /// 记录或稳健更新一个 3D 物品锚点（保留既有精确锚点，避免人物走动时被远距噪声拖漂！）
    /// 返回 (objectID, 是否新增, 需要从 ARSession 删除的旧 ARAnchorID)
    @discardableResult
    func recordObject(
        name: String,
        detailLabel: String,
        worldPosition: SIMD3<Float>,
        arAnchorID: UUID? = nil,
        preferredID: UUID? = nil
    ) -> (id: UUID, isNew: Bool, obsoleteARAnchorID: UUID?) {
        pruneExpired()
        // 去重：0.80 米内已有同名/同义锚点时，【锁死原精确坐标不再随行走拖漂】，只刷新时间戳并避免创建多余僵尸 ARAnchor！
        if let idx = rememberedObjects.firstIndex(where: {
            (MLXFastVLMProvider.matchesSemanticTarget(target: name, text: "\($0.name) \($0.detailLabel)")
             || MLXFastVLMProvider.matchesSemanticTarget(target: $0.name, text: "\(name) \(detailLabel)"))
            && simd_distance($0.worldPosition, worldPosition) < 0.80
        }) {
            let prev = rememberedObjects[idx]
            // 仅在旧锚点尚无原生 ARAnchor 时才绑定新 arAnchorID；否则保留原有稳定原生 ARAnchor，丢弃新创建的重复 ARAnchor！
            let keepOldAnchor = (prev.arAnchorID != nil)
            let finalARID = keepOldAnchor ? prev.arAnchorID : arAnchorID
            let obsoleteID = keepOldAnchor ? arAnchorID : nil
            rememberedObjects[idx] = RememberedObject(
                id: prev.id,
                arAnchorID: finalARID,
                name: name,
                detailLabel: detailLabel,
                worldPosition: prev.worldPosition,
                timestamp: Date()
            )
            savePersistedObjects()
            return (prev.id, false, obsoleteID)
        } else {
            let newID = preferredID ?? UUID()
            rememberedObjects.append(RememberedObject(
                id: newID,
                arAnchorID: arAnchorID,
                name: name,
                detailLabel: detailLabel,
                worldPosition: worldPosition,
                timestamp: Date()
            ))
            savePersistedObjects()
            return (newID, true, nil)
        }
    }

    /// 绑定或更新某个物品记录的原生 ARAnchor ID
    func attachARAnchorID(_ arAnchorID: UUID, toObjectID id: UUID) {
        guard let idx = rememberedObjects.firstIndex(where: { $0.id == id }) else { return }
        let old = rememberedObjects[idx]
        rememberedObjects[idx] = RememberedObject(
            id: old.id,
            arAnchorID: arAnchorID,
            name: old.name,
            detailLabel: old.detailLabel,
            worldPosition: old.worldPosition,
            timestamp: old.timestamp
        )
        savePersistedObjects()
    }

    /// 移除已过期/物体已被移走的旧锚点，返回其对应的 ARAnchor ID 以便从 ARSession 清理
    @discardableResult
    func removeObject(id: UUID) -> UUID? {
        guard let idx = rememberedObjects.firstIndex(where: { $0.id == id }) else { return nil }
        let removed = rememberedObjects.remove(at: idx)
        savePersistedObjects()
        return removed.arAnchorID
    }

    /// 【自愈纠错核心】当高清特写验真发现某个 3D 锚点其实被建图标错了（例如把塑料袋/饮料瓶错标成“垃圾桶”）：
    /// - 自动找到该锚点（按 ID 或 1.0 米内同名误标锚点）
    /// - 若有可信的真实物名（如“塑料袋”/“饮料瓶”/“木箱”），直接把该 3D 锚点覆写修正为真实物品！
    /// - 若没有有效物名，则直接删除错误锚点。
    /// 返回 (是否修正了至少一个锚点, 被删除的旧 ARAnchor ID 列表)
    func correctMisidentifiedAnchors(
        wrongTarget: String,
        guidedAnchorID: UUID?,
        nearWorldPosition: SIMD3<Float>?,
        correctedTrueLabel: String?
    ) -> (correctedAny: Bool, removedARAnchorIDs: [UUID]) {
        pruneExpired()
        var removedIDs: [UUID] = []
        var correctedAny = false
        var updatedWorldPos: SIMD3<Float>? = nil
        var preservedARID: UUID? = nil

        // 找出所有命中的错误锚点（当前正在直导的锚点，或距误检位置 1.0m 内同样标着 wrongTarget 的锚点）
        var badIndices: [Int] = []
        for (idx, obj) in rememberedObjects.enumerated() {
            let isGuided = (guidedAnchorID != nil && obj.id == guidedAnchorID)
            let isNearbySameWrongLabel: Bool
            if let pos = nearWorldPosition {
                isNearbySameWrongLabel = simd_distance(obj.worldPosition, pos) < 1.0
                    && MLXFastVLMProvider.matchesSemanticTarget(target: wrongTarget, text: "\(obj.name) \(obj.detailLabel)")
            } else {
                isNearbySameWrongLabel = false
            }
            if isGuided || isNearbySameWrongLabel {
                badIndices.append(idx)
            }
        }

        for idx in badIndices.reversed() {
            let bad = rememberedObjects.remove(at: idx)
            correctedAny = true
            if updatedWorldPos == nil {
                updatedWorldPos = bad.worldPosition
                preservedARID = bad.arAnchorID
            } else if let arID = bad.arAnchorID {
                removedIDs.append(arID)
            }
        }

        // 如果特写验真给出了真实物名（且不是错误目标本身），原地覆写修正该 3D 锚点！
        if let trueLabel = correctedTrueLabel,
           !trueLabel.isEmpty,
           !MLXFastVLMProvider.matchesSemanticTarget(target: wrongTarget, text: trueLabel),
           let pos = nearWorldPosition ?? updatedWorldPos {
            recordObject(name: trueLabel, detailLabel: trueLabel, worldPosition: pos, arAnchorID: preservedARID)
        } else if let arID = preservedARID {
            removedIDs.append(arID)
            savePersistedObjects()
        } else if correctedAny {
            savePersistedObjects()
        }

        return (correctedAny, removedIDs)
    }

    /// 清空全部已绑定的 3D 物品锚点、空间文字记忆卡、3D 体素网格与轨迹（返回所有关联 ARAnchor ID）
    func clearAllObjects(deletePersisted: Bool = true) -> Set<UUID> {
        let ids = Set(rememberedObjects.compactMap { $0.arAnchorID } + voxelNodes.compactMap { $0.arAnchorID })
        rememberedObjects.removeAll()
        captionCards.removeAll()
        voxelNodes.removeAll()
        walkingTrailXZ.removeAll()
        if deletePersisted {
            try? FileManager.default.removeItem(at: Self.persistedCatalogURL)
            try? FileManager.default.removeItem(at: Self.persistedCaptionsURL)
            try? FileManager.default.removeItem(at: Self.persistedVoxelsURL)
        }
        return ids
    }

    // MARK: - 空间文字记忆卡持久化 & 0.1ms 文本优先检索

    func loadPersistedCaptionCards() {
        guard let data = try? Data(contentsOf: Self.persistedCaptionsURL),
              let loaded = try? JSONDecoder().decode([SpatialCaptionCard].self, from: data) else {
            return
        }
        captionCards = loaded
    }

    func savePersistedCaptionCards() {
        if let data = try? JSONEncoder().encode(captionCards) {
            try? data.write(to: Self.persistedCaptionsURL, options: .atomic)
        }
    }

    /// 记录一张【收窄视野 + 左/中/右独立深度挂钩】的空间区域文字锚点，按窄表面距离 < 0.55m 去重合并
    @discardableResult
    func recordCaptionCard(
        cameraTransform: simd_float4x4,
        pitchDegrees: Float,
        surfaceAnchorPos: SIMD3<Float>,
        leftAnchorPos: SIMD3<Float>,
        rightAnchorPos: SIMD3<Float>,
        arAnchorID: UUID?,
        leftText: String,
        centerText: String,
        rightText: String,
        fullText: String,
        zoneDepth: LiDARZoneDepth
    ) -> (card: SpatialCaptionCard, isNew: Bool, obsoleteARAnchorID: UUID?) {
        let camPos = SIMD3<Float>(cameraTransform.columns.3.x, cameraTransform.columns.3.y, cameraTransform.columns.3.z)
        let fwd = simd_normalize(-SIMD3<Float>(cameraTransform.columns.2.x, cameraTransform.columns.2.y, cameraTransform.columns.2.z))
        let worldUp = SIMD3<Float>(0, 1, 0)
        let rawRight = simd_cross(fwd, worldUp)
        let right = simd_length(rawRight) > 1e-4 ? simd_normalize(rawRight) : SIMD3<Float>(1, 0, 0)

        let pitchTag: String
        if pitchDegrees <= -20 {
            pitchTag = "朝下俯视"
        } else if pitchDegrees >= 20 {
            pitchTag = "朝上仰视"
        } else {
            pitchTag = "水平平视"
        }

        let extractedLandmarks = Self.extractLandmarks(fromText: "\(leftText) \(centerText) \(rightText) \(fullText)")

        // 缩小锚点覆盖范围：真实 3D 表面落点间距 < 0.55m 且朝向一致 < 26° 才视为同一窄物理区块
        if let idx = captionCards.firstIndex(where: { prev in
            let surfaceDist = simd_distance(prev.anchorPosition, surfaceAnchorPos)
            let dotVal = max(-1.0, min(1.0, simd_dot(prev.cameraForward, fwd)))
            let angleDeg = acos(dotVal) * (180.0 / .pi)
            return surfaceDist < 0.55 && angleDeg < 26.0
        }) {
            let existing = captionCards[idx]
            let keepOldAR = (existing.arAnchorID != nil)
            let finalARID = keepOldAR ? existing.arAnchorID : arAnchorID
            let obsoleteID = keepOldAR ? arAnchorID : nil
            let mergedLandmarks = Array(Set(existing.landmarks + extractedLandmarks)).prefix(5)
            let updatedCard = SpatialCaptionCard(
                id: existing.id,
                arAnchorID: finalARID,
                zoneIndex: existing.zoneIndex,
                pitchTag: pitchTag,
                pitchDegrees: pitchDegrees,
                anchorPos: keepOldAR ? existing.anchorPosition : surfaceAnchorPos,
                leftAnchorPos: leftText.isEmpty ? existing.leftAnchorPosition : leftAnchorPos,
                rightAnchorPos: rightText.isEmpty ? existing.rightAnchorPosition : rightAnchorPos,
                camX: camPos.x, camY: camPos.y, camZ: camPos.z,
                fwdX: fwd.x, fwdY: fwd.y, fwdZ: fwd.z,
                rightX: right.x, rightY: right.y, rightZ: right.z,
                leftText: leftText.isEmpty ? existing.leftText : leftText,
                centerText: centerText.isEmpty ? existing.centerText : centerText,
                rightText: rightText.isEmpty ? existing.rightText : rightText,
                fullText: fullText,
                landmarks: Array(mergedLandmarks),
                leftDistM: zoneDepth.leftMeters ?? existing.leftDistM,
                centerDistM: zoneDepth.centerMeters ?? existing.centerDistM,
                rightDistM: zoneDepth.rightMeters ?? existing.rightDistM,
                timestamp: Date()
            )
            captionCards[idx] = updatedCard
            savePersistedCaptionCards()
            return (updatedCard, false, obsoleteID)
        } else {
            let nextIdx = (captionCards.map { $0.zoneIndex }.max() ?? 0) + 1
            let newCard = SpatialCaptionCard(
                id: UUID(),
                arAnchorID: arAnchorID,
                zoneIndex: nextIdx,
                pitchTag: pitchTag,
                pitchDegrees: pitchDegrees,
                anchorPos: surfaceAnchorPos,
                leftAnchorPos: leftAnchorPos,
                rightAnchorPos: rightAnchorPos,
                camX: camPos.x, camY: camPos.y, camZ: camPos.z,
                fwdX: fwd.x, fwdY: fwd.y, fwdZ: fwd.z,
                rightX: right.x, rightY: right.y, rightZ: right.z,
                leftText: leftText,
                centerText: centerText,
                rightText: rightText,
                fullText: fullText,
                landmarks: extractedLandmarks,
                leftDistM: zoneDepth.leftMeters,
                centerDistM: zoneDepth.centerMeters,
                rightDistM: zoneDepth.rightMeters,
                timestamp: Date()
            )
            captionCards.append(newCard)
            if captionCards.count > 60 {
                captionCards.removeFirst(captionCards.count - 60)
            }
            savePersistedCaptionCards()
            return (newCard, true, nil)
        }
    }

    func captionCard(byID id: UUID) -> SpatialCaptionCard? {
        captionCards.first(where: { $0.id == id })
    }

    func attachARAnchorIDToCaptionCard(_ arAnchorID: UUID, cardID: UUID) {
        guard let idx = captionCards.firstIndex(where: { $0.id == cardID }) else { return }
        captionCards[idx].arAnchorID = arAnchorID
        savePersistedCaptionCards()
    }

    func removeCaptionCard(id: UUID) {
        captionCards.removeAll { $0.id == id }
        savePersistedCaptionCards()
    }

    /// 0.1ms 纯文本优先空间检索（多区域重叠优先正中 + 使用左/中/右各自深度挂钩 3D 坐标 + 任意站位原地朝向对准搜索！）
    func searchCaptionCards(
        for query: String,
        currentTransform: simd_float4x4,
        excludedCardIDs: Set<UUID> = []
    ) -> (card: SpatialCaptionCard, matchedZone: String, snippet: String, worldPos: SIMD3<Float>, angleDeg: Float, pitchErrDeg: Float, distance: Float, matchCount: Int, guidance: String)? {
        guard !captionCards.isEmpty else { return nil }
        var candidates: [(card: SpatialCaptionCard, zone: String, isCenter: Bool, snippet: String, worldPos: SIMD3<Float>, yawDeg: Float, pitchErrDeg: Float, distance: Float)] = []

        for card in captionCards.reversed() {
            if excludedCardIDs.contains(card.id) { continue }
            let zones: [(String, String, Bool)] = [
                ("正前", card.centerText, true),
                ("左侧", card.leftText, false),
                ("右侧", card.rightText, false)
            ]
            for (zoneName, text, isCenter) in zones where !text.isEmpty {
                if MLXFastVLMProvider.matchesSemanticTarget(target: query, text: text) {
                    let estPos = card.estimatedWorldPosition(forZone: zoneName)
                    let bearing = ARCameraEngine.relative3DBearing(from: currentTransform, to: estPos)
                    candidates.append((card, zoneName, isCenter, text, estPos, bearing.yawDeg, bearing.pitchErrDeg, bearing.distance3D))
                    break
                }
            }
        }

        // 多区域重叠择优策略：优先选物品出现在「正前中央」的区域，同级则选处于最佳观察距离（1.0~2.8m）或最近的区域
        guard let hit = candidates.sorted(by: { a, b in
            if a.isCenter != b.isCenter { return a.isCenter }
            let aOptimal = (a.distance >= 0.9 && a.distance <= 3.0)
            let bOptimal = (b.distance >= 0.9 && b.distance <= 3.0)
            if aOptimal != bOptimal { return aOptimal }
            return a.distance < b.distance
        }).first else { return nil }

        // 阶段 1 只引导【从当前位置转向/俯仰把镜头对准该区域锚点原地搜索】，绝不催人走到锚点脸上导致画面过小！
        let aimHint = Self.formatRemoteAimGuidance(yawDeg: hit.yawDeg, pitchErrDeg: hit.pitchErrDeg, distance: hit.distance)
        let nearbyLandmark = hit.card.landmarks.first(where: { !query.contains($0) })
        let subSectorNote = hit.zone == "正前" ? "" : hit.zone
        let placePhrase = nearbyLandmark.map { "在\(hit.card.zoneTitle)\(subSectorNote)的\($0)附近" } ?? "在\(hit.card.zoneTitle)\(subSectorNote)"
        let guidance = "\(placePhrase)记录过\(query)，\(aimHint)"
        return (hit.card, hit.zone, hit.snippet, hit.worldPos, hit.yawDeg, hit.pitchErrDeg, hit.distance, candidates.count, guidance)
    }

    /// 生成当前已绑定空间文字记忆与 3D 锚点的中文清单播报文案
    func catalogSummaryText() -> String {
        pruneExpired()
        if !captionCards.isEmpty {
            let samples = captionCards.suffix(5).map { card -> String in
                let parts = [card.leftText, card.centerText, card.rightText].filter { !$0.isEmpty }
                return parts.joined(separator: "；")
            }.filter { !$0.isEmpty }
            let joined = samples.joined(separator: "。")
            let trimmed = joined.count > 90 ? String(joined.prefix(90)) + "等" : joined
            return "已完成 \(captionCards.count) 个视角的空间文字建图，记住的内容包含：\(trimmed)。直接说“找某物”就能先搜文字再指路。"
        }
        guard !rememberedObjects.isEmpty else {
            return "当前空间还没有扫描记录，你可以说“开始扫描”或点空间建图，慢转一圈自动用文字记住所有物品。"
        }
        var seen: [String] = []
        for obj in rememberedObjects.reversed() {
            let label = obj.detailLabel.isEmpty ? obj.name : obj.detailLabel
            if !seen.contains(label) {
                seen.append(label)
            }
            if seen.count >= 12 { break }
        }
        let listText = seen.joined(separator: "、")
        return "当前空间已绑定 \(rememberedObjects.count) 个3D锚点，包含：\(listText)。直接说“找某物”就能立刻指路。"
    }

    /// 按视角变化门控静默录制 20 分钟关键视角（转角 >= 25° 或移动 >= 0.45m 或超过 10 秒才存 1 张，静止绝不浪费内存）
    func captureKeyframeIfNeeded(packet: CameraFramePacket, summaryText: String = "") {
        let now = Date()
        guard now.timeIntervalSince(lastCaptureTime) >= 2.2 else { return }

        if let prev = lastCaptureTransform {
            let prevPos = SIMD3<Float>(prev.columns.3.x, prev.columns.3.y, prev.columns.3.z)
            let curPos = SIMD3<Float>(packet.cameraTransform.columns.3.x, packet.cameraTransform.columns.3.y, packet.cameraTransform.columns.3.z)
            let movedMeters = simd_distance(prevPos, curPos)

            let prevFwd = simd_normalize(-SIMD3<Float>(prev.columns.2.x, prev.columns.2.y, prev.columns.2.z))
            let curFwd = simd_normalize(-SIMD3<Float>(packet.cameraTransform.columns.2.x, packet.cameraTransform.columns.2.y, packet.cameraTransform.columns.2.z))
            let angleDeg = acos(max(-1.0, min(1.0, simd_dot(prevFwd, curFwd)))) * (180.0 / .pi)

            let longTime = now.timeIntervalSince(lastCaptureTime) >= 10.0
            guard movedMeters >= 0.45 || angleDeg >= 25.0 || longTime else { return }
        }

        guard let jpeg = encodeCompactJPEG(from: packet.pixelBuffer, maxLongSide: 576) else { return }
        lastCaptureTransform = packet.cameraTransform
        lastCaptureTime = now

        pruneExpired()
        keyframes.append(MemoryKeyframe(
            id: UUID(),
            jpegData: jpeg,
            timestamp: now,
            cameraTransform: packet.cameraTransform,
            summaryText: summaryText
        ))
        if keyframes.count > maxKeyframes {
            keyframes.removeFirst(keyframes.count - maxKeyframes)
        }
    }

    /// 把大模型对当前画面说出的描述附着到最新关键帧（加速后续秒查）
    func attachSummaryToLatestKeyframe(_ summary: String) {
        guard !summary.isEmpty, let last = keyframes.popLast() else { return }
        let merged = last.summaryText.isEmpty ? summary : "\(last.summaryText)；\(summary)"
        keyframes.append(MemoryKeyframe(
            id: last.id,
            jpegData: last.jpegData,
            timestamp: last.timestamp,
            cameraTransform: last.cameraTransform,
            summaryText: merged
        ))
    }

    /// 0.01ms 秒查已绑定的【真实视觉锁框 + LiDAR 测距的物理物品 3D 锚点】（严格排除“区域X”视角大锚点！）
    func findBestMatchingAnchor(
        named query: String,
        currentTransform: simd_float4x4
    ) -> (object: RememberedObject, angleDeg: Float, pitchErrDeg: Float, distance: Float, secondsAgo: Int, guidance: String)? {
        pruneExpired()
        var best: (object: RememberedObject, angleDeg: Float, pitchErrDeg: Float, distance: Float, secondsAgo: Int)? = nil

        for obj in rememberedObjects {
            // 严格跳过区域视角索引，只匹配真正通过 bbox_2d + LiDAR 测出物理坐标的物品锚点！
            if obj.name.hasPrefix("区域") { continue }
            if MLXFastVLMProvider.matchesSemanticTarget(target: query, text: "\(obj.name) \(obj.detailLabel)") {
                let bearing = ARCameraEngine.relative3DBearing(
                    from: currentTransform,
                    to: obj.worldPosition
                )
                let sec = max(1, Int(Date().timeIntervalSince(obj.timestamp)))
                if let prevBest = best {
                    if bearing.distance3D < prevBest.distance {
                        best = (obj, bearing.yawDeg, bearing.pitchErrDeg, bearing.distance3D, sec)
                    }
                } else {
                    best = (obj, bearing.yawDeg, bearing.pitchErrDeg, bearing.distance3D, sec)
                }
            }
        }

        guard let hit = best else { return nil }
        let dirHint = Self.formatTurnBackDirection(angleDeg: hit.angleDeg, distance: hit.distance, pitchDiffDeg: hit.pitchErrDeg)
        let guidance = "已锁定\(hit.object.detailLabel)的物理位置，\(dirHint)"
        return (hit.object, hit.angleDeg, hit.pitchErrDeg, hit.distance, hit.secondsAgo, guidance)
    }

    /// 第一层秒查（0.01ms）：检查 3D 物品锚点与 20 分钟关键帧文字摘要
    func recallRecordedObject(
        named query: String,
        currentTransform: simd_float4x4
    ) -> (secondsAgo: Int, label: String, guidance: String)? {
        if let anchorHit = findBestMatchingAnchor(named: query, currentTransform: currentTransform) {
            return (anchorHit.secondsAgo, anchorHit.object.detailLabel, anchorHit.guidance)
        }
        // 也检查关键帧附带的文字摘要
        for kf in keyframes.reversed() where !kf.summaryText.isEmpty {
            if MLXFastVLMProvider.matchesSemanticTarget(target: query, text: kf.summaryText) {
                let sec = max(1, Int(Date().timeIntervalSince(kf.timestamp)))
                let kfPos = SIMD3<Float>(kf.cameraTransform.columns.3.x, kf.cameraTransform.columns.3.y, kf.cameraTransform.columns.3.z)
                let (angle, dist) = ARCameraEngine.relativeBearingAndDistance(
                    from: currentTransform,
                    to: kfPos
                )
                let dirHint = Self.formatTurnBackDirection(angleDeg: angle, distance: dist)
                return (sec, query, "\(Self.formatAgoText(sec))在路过的地方提到过\(query)，\(dirHint)")
            }
        }
        return nil
    }

    private static func formatAgoText(_ sec: Int) -> String {
        if sec < 60 { return "\(sec)秒前" }
        let mins = sec / 60
        return "\(mins)分钟前"
    }

    /// 返回最近 20 分钟内均匀覆盖不同视角的历史关键帧（最多 maxCount 张，最新优先）用于回溯视觉检索
    func candidateKeyframesForRecall(maxCount: Int = 8) -> [MemoryKeyframe] {
        pruneExpired()
        guard !keyframes.isEmpty else { return [] }
        if keyframes.count <= maxCount {
            return Array(keyframes.reversed())
        }
        var picked: [MemoryKeyframe] = []
        let step = Double(keyframes.count - 1) / Double(maxCount - 1)
        for i in stride(from: maxCount - 1, through: 0, by: -1) {
            let idx = min(keyframes.count - 1, max(0, Int(round(Double(i) * step))))
            let kf = keyframes[idx]
            if !picked.contains(where: { $0.id == kf.id }) {
                picked.append(kf)
            }
        }
        return picked
    }

    /// 计算从用户当前站立位置回到某张历史关键帧拍摄点的方向和步数
    static func formatTurnBackGuidance(
        from currentTransform: simd_float4x4,
        to keyframeTransform: simd_float4x4,
        secondsAgo: Int,
        targetName: String
    ) -> String {
        let kfPos = SIMD3<Float>(keyframeTransform.columns.3.x, keyframeTransform.columns.3.y, keyframeTransform.columns.3.z)
        let kfFwd = simd_normalize(-SIMD3<Float>(keyframeTransform.columns.2.x, keyframeTransform.columns.2.y, keyframeTransform.columns.2.z))
        let approxObjPos = kfPos + kfFwd * 1.2

        let (angle, dist) = ARCameraEngine.relativeBearingAndDistance(from: currentTransform, to: approxObjPos)
        let dirHint = formatTurnBackDirection(angleDeg: angle, distance: dist)
        return "有！大约\(formatAgoText(secondsAgo))看到过\(targetName)，\(dirHint)"
    }

    /// 阶段 1【任意位置先朝向区域锚点原地搜索】提示词：
    /// 只指挥旋转度数与抬头/低头度数，绝不让用户直接走到锚点脸上导致视野过小看不到物品！
    static func formatRemoteAimGuidance(yawDeg: Float, pitchErrDeg: Float, distance: Float) -> String {
        var parts: [String] = []
        parts.append(RadarGuidanceEngine.formatHorizontalTurn(yawDeg: yawDeg, inPlace: true))

        if abs(pitchErrDeg) >= 12 {
            let pDeg = max(10, Int((abs(pitchErrDeg) / 5.0).rounded()) * 5)
            parts.append(pitchErrDeg > 0 ? "镜头向上抬\(pDeg)度" : "镜头向下压\(pDeg)度")
        }

        if distance < 0.75 {
            parts.append("离该区域太近画面太小，请后退一步再扫描")
        } else if distance > 3.6 {
            parts.append(String(format: "距该区域约%.1f米，先对准扫描，看不清再往前迈一步", distance))
        } else {
            parts.append("请先原地稳住镜头，等我锁到物品位置后再走")
        }
        return parts.joined(separator: "，")
    }

    static func formatTurnBackDirection(angleDeg: Float, distance: Float, pitchDiffDeg: Float? = nil) -> String {
        var parts: [String] = []
        parts.append(RadarGuidanceEngine.formatHorizontalTurn(yawDeg: angleDeg, inPlace: false))

        if let pDiff = pitchDiffDeg, abs(pDiff) >= 12 {
            let pDeg = max(10, Int((abs(pDiff) / 5.0).rounded()) * 5)
            parts.append(pDiff > 0 ? "镜头向上抬\(pDeg)度" : "镜头向下压\(pDeg)度")
        }

        // 纵深前进距离严格单独用“往前走 X.X 米”表达，与旋转角度彻底分开！
        if distance < 0.55 {
            parts.append("距离半米内伸手可及")
        } else {
            parts.append(String(format: "再往前走%.1f米", distance))
        }
        return parts.joined(separator: "，")
    }

    private func encodeCompactJPEG(from pixelBuffer: CVPixelBuffer, maxLongSide: CGFloat) -> Data? {
        autoreleasepool {
            var ci = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            let longSide = max(ci.extent.width, ci.extent.height)
            if longSide > maxLongSide && longSide > 0 {
                let scale = maxLongSide / longSide
                ci = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            }
            guard let cg = ciContext.createCGImage(ci, from: ci.extent.integral, format: .RGBA8, colorSpace: srgbColorSpace) else {
                return nil
            }
            return UIImage(cgImage: cg).jpegData(compressionQuality: 0.58)
        }
    }
}

/// 端侧图像与推理诊断日志记录器（写入 App 沙盒 Documents/DebugLogs/，支持随时无线拉取分析）：
/// - debug_events.jsonl：逐条记录语音 ASR 原文、模型原始输出、每个检测框坐标、LiDAR 实测深度、入库/跳过原因
/// - img_HHmmss_tag.jpg：自动把检测框（绿框=已绑定/确认，红框=跳过/排除）和标签+米数画在原图上，循环保留最近 40 张（总计 < 2MB）
final class ScanDebugLogger {
    static let shared = ScanDebugLogger()

    struct BoxAnnotation {
        let normalizedRect: CGRect
        let label: String
        let accepted: Bool
    }

    private let ioQueue = DispatchQueue(label: "com.jack.blindradar.debuglog", qos: .utility)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let srgbColorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private let dailyRetentionSeconds: TimeInterval = 600.0   // 日常模式：仅滚动保留最近 10 分钟图片
    private let testModeMaxDiskBytes: Int64 = 1_500_000_000   // 测试模式：全量保留（1.5GB 硬盘保底熔断，够存 3 万+ 张）

    /// 双轨存图开关（默认 true = 测试全量留存模式；false = 日常 10 分钟滚动自动清理）
    var isTestRetentionMode: Bool {
        get {
            if UserDefaults.standard.object(forKey: "blindradar_test_retention_mode") == nil {
                return true
            }
            return UserDefaults.standard.bool(forKey: "blindradar_test_retention_mode")
        }
        set {
            UserDefaults.standard.set(newValue, forKey: "blindradar_test_retention_mode")
            ioQueue.async { [weak self] in
                self?.pruneOldImages()
            }
        }
    }

    private var logsDir: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let dir = docs.appendingPathComponent("DebugLogs", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private var jsonlURL: URL {
        logsDir.appendingPathComponent("debug_events.jsonl")
    }

    private var feedbackJsonlURL: URL {
        logsDir.appendingPathComponent("field_feedback.jsonl")
    }

    /// 室外/酒店楼道语音意见与报错永久归档（feedback_*.jpg 与 field_feedback.jsonl 绝不被日常清理误删！）
    @discardableResult
    func logFieldFeedback(
        transcript: String,
        lastAnnouncement: String,
        ocrLines: [String],
        envBadge: String,
        zoneDepth: LiDARZoneDepth,
        pitchDeg: Float,
        pixelBuffer: CVPixelBuffer?
    ) -> String {
        let imgFile: String
        if let pb = pixelBuffer {
            imgFile = saveAnnotatedSnapshot(pixelBuffer: pb, boxes: [], tag: "feedback")
        } else {
            imgFile = ""
        }
        let normalizedTranscript = ChineseObjectMap.normalizeFieldFeedbackTranscript(transcript)
        let ts = Self.tsFormatter.string(from: Date())
        let payload: [String: Any] = [
            "ts": ts,
            "type": "field_feedback",
            "transcript": normalizedTranscript,
            "rawTranscript": transcript,
            "lastAnnouncement": lastAnnouncement,
            "ocrLines": Array(ocrLines.prefix(15)),
            "envBadge": envBadge,
            "leftDistM": zoneDepth.leftMeters.map { Double($0) } ?? -1,
            "centerDistM": zoneDepth.centerMeters.map { Double($0) } ?? -1,
            "rightDistM": zoneDepth.rightMeters.map { Double($0) } ?? -1,
            "pitchDeg": Double(pitchDeg),
            "imageFile": imgFile
        ]
        logEvent(type: "field_feedback", details: payload)
        ioQueue.async { [weak self] in
            guard let self = self,
                  let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
                  var line = String(data: data, encoding: .utf8) else { return }
            line.append("\n")
            guard let lineData = line.data(using: .utf8) else { return }
            let url = self.feedbackJsonlURL
            let fm = FileManager.default
            if fm.fileExists(atPath: url.path), let fh = try? FileHandle(forWritingTo: url) {
                defer { try? fh.close() }
                _ = try? fh.seekToEnd()
                try? fh.write(contentsOf: lineData)
            } else {
                try? lineData.write(to: url, options: .atomic)
            }
        }
        return imgFile
    }

    private static let tsFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
        return f
    }()

    private static let fileFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HHmmss_SSS"
        return f
    }()

    /// 记录一条结构化 JSONL 诊断日志
    func logEvent(type: String, details: [String: Any]) {
        let ts = Self.tsFormatter.string(from: Date())
        ioQueue.async { [weak self] in
            guard let self = self else { return }
            var payload = details
            payload["ts"] = ts
            payload["type"] = type
            guard let jsonData = try? JSONSerialization.data(withJSONObject: payload, options: []),
                  var line = String(data: jsonData, encoding: .utf8) else {
                return
            }
            line.append("\n")
            guard let lineData = line.data(using: .utf8) else { return }

            let url = self.jsonlURL
            let fm = FileManager.default
            // 超过 2MB 自动轮转，永不占满手机存储
            if let attrs = try? fm.attributesOfItem(atPath: url.path),
               let size = attrs[.size] as? Int, size > 2_000_000 {
                let backup = self.logsDir.appendingPathComponent("debug_events_prev.jsonl")
                try? fm.removeItem(at: backup)
                try? fm.moveItem(at: url, to: backup)
            }

            if fm.fileExists(atPath: url.path),
               let fh = try? FileHandle(forWritingTo: url) {
                defer { try? fh.close() }
                _ = try? fh.seekToEnd()
                try? fh.write(contentsOf: lineData)
            } else {
                try? lineData.write(to: url, options: .atomic)
            }
        }
    }

    /// 将相机画面与检测框画在一起存盘（Documents/DebugLogs/img_xxx.jpg），返回文件名供日志关联
    @discardableResult
    func saveAnnotatedSnapshot(
        pixelBuffer: CVPixelBuffer,
        boxes: [BoxAnnotation],
        tag: String
    ) -> String {
        let fileName = "img_\(Self.fileFormatter.string(from: Date()))_\(tag).jpg"
        // 先在当前线程同步脱离 CVPixelBuffer 生成 640px CGImage（避免后台持有 ARFrame 内存池！）
        let detachedCG: CGImage? = autoreleasepool {
            var ci = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            let longSide = max(ci.extent.width, ci.extent.height)
            if longSide > 640 && longSide > 0 {
                let scale = 640.0 / longSide
                ci = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            }
            return ciContext.createCGImage(ci, from: ci.extent.integral, format: .RGBA8, colorSpace: srgbColorSpace)
        }
        guard let cg = detachedCG else { return "" }

        ioQueue.async { [weak self] in
            guard let self = self else { return }
            autoreleasepool {
                let size = CGSize(width: cg.width, height: cg.height)
                let renderer = UIGraphicsImageRenderer(size: size)
                let rendered = renderer.image { ctx in
                    UIImage(cgImage: cg).draw(in: CGRect(origin: .zero, size: size))
                    let cgCtx = ctx.cgContext
                    let attrsBase: [NSAttributedString.Key: Any] = [
                        .font: UIFont.boldSystemFont(ofSize: 16),
                        .foregroundColor: UIColor.white
                    ]
                    for b in boxes {
                        let r = CGRect(
                            x: b.normalizedRect.minX * size.width,
                            y: b.normalizedRect.minY * size.height,
                            width: b.normalizedRect.width * size.width,
                            height: b.normalizedRect.height * size.height
                        )
                        let color: UIColor = b.accepted ? .systemGreen : .systemRed
                        cgCtx.setStrokeColor(color.cgColor)
                        cgCtx.setLineWidth(3.0)
                        cgCtx.stroke(r)

                        let labelStr = NSString(string: b.label)
                        let textSize = labelStr.size(withAttributes: attrsBase)
                        let bgRect = CGRect(
                            x: max(2, r.minX),
                            y: max(2, r.minY - textSize.height - 4),
                            width: textSize.width + 8,
                            height: textSize.height + 4
                        )
                        cgCtx.setFillColor(color.withAlphaComponent(0.85).cgColor)
                        cgCtx.fill(bgRect)
                        labelStr.draw(at: CGPoint(x: bgRect.minX + 4, y: bgRect.minY + 2), withAttributes: attrsBase)
                    }
                }

                if let jpeg = rendered.jpegData(compressionQuality: 0.72) {
                    let fileURL = self.logsDir.appendingPathComponent(fileName)
                    try? jpeg.write(to: fileURL, options: .atomic)
                    self.pruneOldImages()
                }
            }
        }
        return fileName
    }

    private func pruneOldImages() {
        let fm = FileManager.default
        guard let urls = try? fm.contentsOfDirectory(
            at: logsDir,
            includingPropertiesForKeys: [.creationDateKey, .fileSizeKey],
            options: .skipsHiddenFiles
        ) else { return }
        // 语音吐槽/报错现场图（含 "_feedback.jpg"）永久保留，绝不自动清理！
        let jpgs = urls.filter {
            let name = $0.lastPathComponent.lowercased()
            return name.hasSuffix(".jpg") && !name.contains("_feedback.jpg")
        }
        if isTestRetentionMode {
            // 测试模式：全部保留，仅超过 1.5 GB 硬盘保底上限时清理最早批次
            var totalBytes: Int64 = 0
            let meta: [(url: URL, date: Date, size: Int64)] = jpgs.map { u in
                let vals = try? u.resourceValues(forKeys: [.creationDateKey, .fileSizeKey])
                let sz = Int64(vals?.fileSize ?? 0)
                totalBytes += sz
                return (u, vals?.creationDate ?? .distantPast, sz)
            }
            guard totalBytes > testModeMaxDiskBytes else { return }
            let sorted = meta.sorted { $0.date < $1.date }
            var freed: Int64 = 0
            let targetFree = totalBytes - (testModeMaxDiskBytes * 8 / 10)
            for item in sorted {
                try? fm.removeItem(at: item.url)
                freed += item.size
                if freed >= targetFree { break }
            }
        } else {
            // 日常模式：严格清理 10 分钟前的滚动图片缓存，绝不占盲人手机硬盘
            let cutoff = Date().addingTimeInterval(-dailyRetentionSeconds)
            for u in jpgs {
                let date = (try? u.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
                if date < cutoff {
                    try? fm.removeItem(at: u)
                }
            }
        }
    }
}

/// BlindRadar Cloudflare 512 维特征异步同步客户端（离线入队 + 4G/5G/Wi-Fi 自动静默上传，零原图零隐私泄露）
final class CloudVectorSyncClient {
    static let shared = CloudVectorSyncClient()

    private struct QueuedVectorSample: Codable {
        let deviceId: String
        let wrongTarget: String?
        let trueLabel: String
        let materialHint: String?
        let sceneEnv: String?
        let owlScore: Double?
        let negScore: Double?
        let distM: Double?
        let vectorBase64: String
        let createdAt: TimeInterval
    }

    private let endpointURL = URL(string: "https://blindradar-vector-sync.jackgametest.workers.dev/v1/feedback")!
    private let queueLock = NSLock()
    private var isFlushing = false

    private var apiKey: String {
        (Bundle.main.object(forInfoDictionaryKey: "BlindRadarSyncAPIKey") as? String ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var anonymousDeviceId: String {
        let key = "blindradar_anon_sync_device_id"
        if let existing = UserDefaults.standard.string(forKey: key), !existing.isEmpty {
            return existing
        }
        let fresh = "ios-" + UUID().uuidString.lowercased()
        UserDefaults.standard.set(fresh, forKey: key)
        return fresh
    }

    private var queueFileURL: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = base.appendingPathComponent("BlindRadarSync", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("pending_vectors.json")
    }

    var pendingCount: Int {
        queueLock.lock()
        defer { queueLock.unlock() }
        return loadQueueLocked().count
    }

    /// 入队一条 512 维纠错/原型向量（仅 2 KB Base64 Float32，绝不传原图）
    func enqueueCorrection(
        wrongTarget: String?,
        trueLabel: String,
        materialHint: String? = nil,
        sceneEnv: String? = nil,
        owlScore: Float? = nil,
        negScore: Float? = nil,
        distM: Float? = nil,
        embedding512: [Float]
    ) {
        guard embedding512.count == 512 else { return }
        let b64: String = embedding512.withUnsafeBufferPointer { ptr in
            let data = Data(bytes: ptr.baseAddress!, count: 512 * MemoryLayout<Float>.size)
            return data.base64EncodedString()
        }
        let sample = QueuedVectorSample(
            deviceId: anonymousDeviceId,
            wrongTarget: wrongTarget,
            trueLabel: trueLabel,
            materialHint: materialHint,
            sceneEnv: sceneEnv,
            owlScore: owlScore.map { Double($0) },
            negScore: negScore.map { Double($0) },
            distM: distM.map { Double($0) },
            vectorBase64: b64,
            createdAt: Date().timeIntervalSince1970
        )

        queueLock.lock()
        var items = loadQueueLocked()
        items.append(sample)
        if items.count > 200 {
            items = Array(items.suffix(200))
        }
        saveQueueLocked(items)
        queueLock.unlock()

        flushAsync()
    }

    func flushAsync() {
        let key = apiKey
        guard !key.isEmpty else { return }
        queueLock.lock()
        if isFlushing {
            queueLock.unlock()
            return
        }
        let batch = Array(loadQueueLocked().prefix(16))
        if batch.isEmpty {
            queueLock.unlock()
            return
        }
        isFlushing = true
        queueLock.unlock()

        Task.detached(priority: .background) { [weak self] in
            guard let self = self else { return }
            defer {
                self.queueLock.lock()
                self.isFlushing = false
                self.queueLock.unlock()
            }
            do {
                let payload = ["samples": batch]
                let body = try JSONEncoder().encode(payload)
                var req = URLRequest(url: self.endpointURL)
                req.httpMethod = "POST"
                req.timeoutInterval = 12.0
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.setValue(key, forHTTPHeaderField: "X-API-Key")
                req.httpBody = body

                let (_, resp) = try await URLSession.shared.data(for: req)
                if let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) {
                    self.queueLock.lock()
                    var current = self.loadQueueLocked()
                    let dropN = min(batch.count, current.count)
                    current.removeFirst(dropN)
                    self.saveQueueLocked(current)
                    let hasMore = !current.isEmpty
                    self.queueLock.unlock()
                    if hasMore {
                        self.flushAsync()
                    }
                }
            } catch {
                // 离线或弱网时静默保留在本地队列，下次连网自动补发
            }
        }
    }

    private func loadQueueLocked() -> [QueuedVectorSample] {
        guard let data = try? Data(contentsOf: queueFileURL),
              let items = try? JSONDecoder().decode([QueuedVectorSample].self, from: data) else {
            return []
        }
        return items
    }

    private func saveQueueLocked(_ items: [QueuedVectorSample]) {
        if let data = try? JSONEncoder().encode(items) {
            try? data.write(to: queueFileURL, options: .atomic)
        }
    }
}
