import Foundation
import CoreGraphics
import simd

/// Phase 0 (P0.5) 几何先验闸门（< 0.01ms 纯数学，零 GPU 耗电）：
/// 利用 LiDAR / 真实地面射线深度 + 相机内参，直接算出候选框的真实物理宽高（米）与离地高度（米），
/// 在触发 VLM 验真之前瞬间拦下明显违背物理常识的误判（例如：鞋盒当灯开关、圆桌当鞋子、纸箱当水杯）！
enum GeometricPriorGate {

    enum Verdict {
        /// 违背物理尺寸或离地高度先验 → 0.01ms 直接拒判（不进 0.45s 停顿、不跑 VLM 验真！）
        case reject(reason: String)
        /// 物理尺寸、离地高度与空间表面先验高度吻合 → 可跳过 0.45s 停顿直接快速验真！
        case highConfidencePass(summary: String)
        /// 处于合理范围或缺少地面参考 → 正常放行进入验真
        case pass(summary: String)
    }

    struct CategoryPrior {
        let name: String
        let minDimM: Float
        let maxDimM: Float
        let minHeightAboveFloorM: Float?
        let maxHeightAboveFloorM: Float?
        let isFloorObject: Bool
        let requiresWallLike: Bool
    }

    /// 常见居家高频物品物理先验表（留有适度宽容边界以防框微偏误杀，同时坚决拦截跨量级误判）
    static func prior(for target: String) -> CategoryPrior? {
        if target.contains("开关") {
            return CategoryPrior(
                name: "灯开关",
                minDimM: 0.03, maxDimM: 0.32,
                minHeightAboveFloorM: 0.65, maxHeightAboveFloorM: 2.00,
                isFloorObject: false, requiresWallLike: true
            )
        }
        if target.contains("插座") || target.contains("插排") || target.contains("排插") {
            return CategoryPrior(
                name: "插座",
                minDimM: 0.04, maxDimM: 0.52,
                minHeightAboveFloorM: -0.05, maxHeightAboveFloorM: 1.75,
                isFloorObject: false, requiresWallLike: false
            )
        }
        if target.contains("鞋") || target.contains("拖") || target.contains("靴") {
            return CategoryPrior(
                name: "鞋类",
                minDimM: 0.08, maxDimM: 0.56,
                minHeightAboveFloorM: -0.08, maxHeightAboveFloorM: 0.48,
                isFloorObject: true, requiresWallLike: false
            )
        }
        if target.contains("垃圾桶") || target.contains("废纸篓") {
            return CategoryPrior(
                name: "垃圾桶",
                minDimM: 0.12, maxDimM: 0.98,
                minHeightAboveFloorM: -0.08, maxHeightAboveFloorM: 0.42,
                isFloorObject: true, requiresWallLike: false
            )
        }
        if target.contains("秤") || target.contains("称") {
            return CategoryPrior(
                name: "体重秤",
                minDimM: 0.14, maxDimM: 0.55,
                minHeightAboveFloorM: -0.08, maxHeightAboveFloorM: 0.28,
                isFloorObject: true, requiresWallLike: false
            )
        }
        if target.contains("大桶") || target.contains("桶装") || target.contains("水桶") {
            return CategoryPrior(
                name: "大桶水",
                minDimM: 0.16, maxDimM: 0.72,
                minHeightAboveFloorM: -0.08, maxHeightAboveFloorM: 1.15,
                isFloorObject: true, requiresWallLike: false
            )
        }
        if target.contains("水杯") || target.contains("杯子") || target.contains("杯") {
            return CategoryPrior(
                name: "水杯",
                minDimM: 0.04, maxDimM: 0.36,
                minHeightAboveFloorM: 0.15, maxHeightAboveFloorM: 1.85,
                isFloorObject: false, requiresWallLike: false
            )
        }
        if target.contains("遥控") {
            return CategoryPrior(
                name: "遥控器",
                minDimM: 0.04, maxDimM: 0.36,
                minHeightAboveFloorM: 0.15, maxHeightAboveFloorM: 1.75,
                isFloorObject: false, requiresWallLike: false
            )
        }
        if target.contains("水壶") {
            return CategoryPrior(
                name: "水壶",
                minDimM: 0.09, maxDimM: 0.48,
                minHeightAboveFloorM: 0.15, maxHeightAboveFloorM: 1.85,
                isFloorObject: false, requiresWallLike: false
            )
        }
        if target.contains("纸巾") || target.contains("抽纸") || target.contains("卫生纸") {
            return CategoryPrior(
                name: "抽纸",
                minDimM: 0.07, maxDimM: 0.42,
                minHeightAboveFloorM: 0.15, maxHeightAboveFloorM: 1.85,
                isFloorObject: false, requiresWallLike: false
            )
        }
        if target.contains("手机") {
            return CategoryPrior(
                name: "手机",
                minDimM: 0.05, maxDimM: 0.30,
                minHeightAboveFloorM: nil, maxHeightAboveFloorM: nil,
                isFloorObject: false, requiresWallLike: false
            )
        }
        return nil
    }

    static func isFloorCategory(_ target: String) -> Bool {
        if let p = prior(for: target) { return p.isFloorObject }
        return ["鞋", "拖", "靴", "秤", "称", "垃圾桶", "废纸篓", "大桶", "桶装", "水桶"].contains(where: { target.contains($0) })
    }

    /// 评估候选框是否满足目标品类的真实物理尺寸、离地高度与墙面先验
    /// - Parameters:
    ///   - target: 目标中文名称
    ///   - visionBox: Vision 归一化框（左下角原点，width 为竖屏宽占比，height 为竖屏高占比）
    ///   - depthMeters: 实测深度（米）
    ///   - worldPos: 候选物体的 3D 世界坐标
    ///   - packet: 检测那一帧的 CameraFramePacket（含内参、分辨率与实时真实 floorY）
    ///   - isNearWall: 该 3D 坐标是否靠近已检测到的 ARKit 竖直墙面（可选）
    static func evaluate(
        target: String,
        visionBox: CGRect,
        depthMeters: Float?,
        worldPos: SIMD3<Float>?,
        packet: CameraFramePacket,
        isNearWall: Bool? = nil
    ) -> Verdict {
        guard let rule = prior(for: target),
              let d = depthMeters, d.isFinite, d >= 0.18, d <= 6.5 else {
            return .pass(summary: "无先验/缺深度放行")
        }

        // iPhone 原始横屏传感器 (1920×1080)：
        // - 竖屏宽 visionBox.width 对应原始高 imageResolution.height (fy)
        // - 竖屏高 visionBox.height 对应原始宽 imageResolution.width (fx)
        let fx = packet.cameraIntrinsics.columns.0.x
        let fy = packet.cameraIntrinsics.columns.1.y
        guard fx > 1, fy > 1 else {
            return .pass(summary: "内参无效放行")
        }

        let physW = Float(visionBox.width) * Float(packet.imageResolution.height) * d / fy
        let physH = Float(visionBox.height) * Float(packet.imageResolution.width) * d / fx
        let maxDim = max(physW, physH)
        let minDim = min(physW, physH)

        // 1. 物理尺寸闸门：一眼干掉“黑色圆桌当鞋子（maxDim > 0.56m）”、“整面墙/大箱子当开关（maxDim > 0.32m）”！
        if maxDim > rule.maxDimM {
            return .reject(reason: String(format: "物理尺寸过大(%.2f×%.2fm > %@上限%.2fm)", physW, physH, rule.name, rule.maxDimM))
        }
        if maxDim < rule.minDimM || minDim < rule.minDimM * 0.45 {
            return .reject(reason: String(format: "物理尺寸过小(%.2f×%.2fm < %@下限%.2fm)", physW, physH, rule.name, rule.minDimM))
        }

        // 2. 离地高度闸门（基于 ARPlaneAnchor 真实 floorY）：一眼干掉“地上鞋盒当墙上灯开关（离地 < 0.65m）”！
        var heightNote = ""
        var heightMatchedTightly = false
        if let wp = worldPos, let floorY = packet.floorY {
            let bottomY = wp.y - physH * 0.45
            let centerHeightAboveFloor = wp.y - floorY
            let bottomHeightAboveFloor = bottomY - floorY
            let checkedH = rule.isFloorObject ? bottomHeightAboveFloor : centerHeightAboveFloor
            heightNote = String(format: " 离地%.2fm", checkedH)

            if let minH = rule.minHeightAboveFloorM, checkedH < minH {
                return .reject(reason: String(format: "离地过低(%.2fm < %@下限%.2fm)", checkedH, rule.name, minH))
            }
            if let maxH = rule.maxHeightAboveFloorM, checkedH > maxH {
                return .reject(reason: String(format: "离地过高(%.2fm > %@上限%.2fm)", checkedH, rule.name, maxH))
            }
            heightMatchedTightly = true
        }

        // 3. 墙面先验软校验（仅在已有墙面且完全远离墙面时标记，避免未扫出墙时误杀）
        if rule.requiresWallLike, let nearWall = isNearWall, !nearWall {
            // 不直接硬拒（防止墙面未完全建出时误杀），但降为普通 pass 走特写验真
            return .pass(summary: String(format: "%.2f×%.2fm%@ (非已知墙面)", physW, physH, heightNote))
        }

        // 若尺寸居中且离地高度也经过真实地面验证 → 高置信放行（跳过 0.45s 停顿直接快验！）
        let sizeTight = (maxDim >= rule.minDimM * 1.25 && maxDim <= rule.maxDimM * 0.85)
        let summary = String(format: "%.2f×%.2fm%@", physW, physH, heightNote)
        if sizeTight && heightMatchedTightly {
            return .highConfidencePass(summary: summary)
        }
        return .pass(summary: summary)
    }
}
