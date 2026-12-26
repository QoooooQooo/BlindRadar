import SwiftUI
import simd

/// 俯视 2D 空间雷达小地图（开启【📍 AR锚点】时实时显示）：
/// - 蓝色箭头 + 扇形视野 = 你当前在房间里的实时位置和朝向
/// - 青色折线 = 你刚刚走过的轨迹
/// - 绿色亮点 + 标签 = Qwen 识别并钉在 ARKit 3D 空间里的物品锚点（如 📍开关、📍垃圾桶）
/// - 橙色小点 = 最近 10 分钟保存的历史视角记忆点
/// 点击小地图可在紧凑（148pt）与放大（250pt）之间切换！
struct SpatialRadarMinimapView: View {
    let userPosXZ: SIMD2<Float>
    let userForwardXZ: SIMD2<Float>
    let walkingTrailXZ: [SIMD2<Float>]
    let anchors: [SpatialMemoryBuffer.RememberedObject]
    let voxels: [SpatialMemoryBuffer.SpatialVoxelNode]
    let keyframePositionsXZ: [SIMD2<Float>]
    let highlightedAnchorID: UUID?
    @State private var isExpanded: Bool = false

    /// 缩小紧凑/放大尺寸，确保放大后绝不遮挡顶部与底部控制按钮！
    private var mapSize: CGFloat { isExpanded ? 196 : 124 }
    /// 半径覆盖范围（米）：紧凑 3.5m，放大 5.5m
    private var maxRangeMeters: Float { isExpanded ? 5.5 : 3.5 }

    var body: some View {
        let size = mapSize
        let center = CGPoint(x: size * 0.5, y: size * 0.5)
        let pxPerMeter = Float(size * 0.44) / maxRangeMeters

        // 将世界 XZ 坐标转为以用户为中心的“朝上为面朝方向”雷达坐标（方便直觉看前后左右！）
        let fwdLen = simd_length(userForwardXZ)
        let fNorm = fwdLen > 1e-4 ? (userForwardXZ / fwdLen) : SIMD2<Float>(0, -1)
        let rNorm = SIMD2<Float>(-fNorm.y, fNorm.x)

        func toMapPoint(_ worldXZ: SIMD2<Float>) -> CGPoint {
            let delta = worldXZ - userPosXZ
            let forwardM = simd_dot(delta, fNorm)
            let rightM = simd_dot(delta, rNorm)
            let x = center.x + CGFloat(rightM * pxPerMeter)
            let y = center.y - CGFloat(forwardM * pxPerMeter)
            return CGPoint(x: x, y: y)
        }

        return ZStack {
            // 背景圆盘 + 同心距离圈（1m / 2m / 3m）
            RoundedRectangle(cornerRadius: 16)
                .fill(Color.black.opacity(0.74))
                .overlay(
                    RoundedRectangle(cornerRadius: 16)
                        .stroke(Color.cyan.opacity(0.65), lineWidth: 1.5)
                )

            Canvas { ctx, canvasSize in
                let c = CGPoint(x: canvasSize.width * 0.5, y: canvasSize.height * 0.5)

                // 距离同心圆
                for ringMeters in stride(from: Float(1.0), through: maxRangeMeters, by: 1.0) {
                    let r = CGFloat(ringMeters * pxPerMeter)
                    let circleRect = CGRect(x: c.x - r, y: c.y - r, width: r * 2, height: r * 2)
                    ctx.stroke(Path(ellipseIn: circleRect), with: .color(.white.opacity(0.16)), lineWidth: 1)
                }

                // 十字参考线
                var cross = Path()
                cross.move(to: CGPoint(x: c.x, y: 8))
                cross.addLine(to: CGPoint(x: c.x, y: canvasSize.height - 8))
                cross.move(to: CGPoint(x: 8, y: c.y))
                cross.addLine(to: CGPoint(x: canvasSize.width - 8, y: c.y))
                ctx.stroke(cross, with: .color(.white.opacity(0.12)), lineWidth: 1)

                // 扇形当前视线范围（上方 ±30°）
                var cone = Path()
                cone.move(to: c)
                cone.addArc(
                    center: c,
                    radius: canvasSize.width * 0.42,
                    startAngle: .degrees(-120),
                    endAngle: .degrees(-60),
                    clockwise: false
                )
                cone.closeSubpath()
                ctx.fill(cone, with: .color(.cyan.opacity(0.16)))

                // 行走轨迹折线
                if walkingTrailXZ.count >= 2 {
                    var trail = Path()
                    for (idx, pt) in walkingTrailXZ.enumerated() {
                        let mp = toMapPoint(pt)
                        if idx == 0 { trail.move(to: mp) } else { trail.addLine(to: mp) }
                    }
                    ctx.stroke(trail, with: .color(.cyan.opacity(0.65)), lineWidth: 2)
                }

                // 初始世界原点 (0,0,0) 红色小十字标（直观看出你离开原点走动了多远！）
                let originP = toMapPoint(SIMD2<Float>(0, 0))
                var oCross = Path()
                oCross.move(to: CGPoint(x: originP.x - 5, y: originP.y))
                oCross.addLine(to: CGPoint(x: originP.x + 5, y: originP.y))
                oCross.move(to: CGPoint(x: originP.x, y: originP.y - 5))
                oCross.addLine(to: CGPoint(x: originP.x, y: originP.y + 5))
                ctx.stroke(oCross, with: .color(.red.opacity(0.9)), lineWidth: 1.5)

                // 真 3D 体素网格点（按高度分层着色：青=高处 / 绿=中层 / 琥珀=地面）
                for v in voxels {
                    let isTarget = (highlightedAnchorID == v.id)
                    let p = toMapPoint(SIMD2<Float>(v.meanX, v.meanZ))
                    let color: Color = isTarget ? .yellow : (v.heightTier == "高处" ? .cyan : (v.heightTier == "地面" ? .orange : .mint))
                    let r: CGFloat = isTarget ? 4.5 : (v.isVerifiedObject ? 3.5 : 2.5)
                    if isTarget {
                        var guideLine = Path()
                        guideLine.move(to: c)
                        guideLine.addLine(to: p)
                        ctx.stroke(guideLine, with: .color(.yellow.opacity(0.92)), style: StrokeStyle(lineWidth: 1.8, dash: [4, 3]))
                    }
                    let rect = CGRect(x: p.x - r, y: p.y - r, width: r * 2, height: r * 2)
                    ctx.fill(Path(ellipseIn: rect), with: .color(color.opacity(0.9)))
                }

                // 历史视角记忆点（小灰橙点）
                for kf in keyframePositionsXZ {
                    let p = toMapPoint(kf)
                    let dot = CGRect(x: p.x - 1.8, y: p.y - 1.8, width: 3.6, height: 3.6)
                    ctx.fill(Path(ellipseIn: dot), with: .color(.white.opacity(0.35)))
                }

                // 3D 物品锚点（普通绿点；正在导航寻找的目标高亮为大橙金点 + 虚线导航指引线）
                for obj in anchors {
                    let isTarget = (highlightedAnchorID == obj.id)
                    let p = toMapPoint(SIMD2<Float>(obj.worldPosition.x, obj.worldPosition.z))
                    if isTarget {
                        var guideLine = Path()
                        guideLine.move(to: c)
                        guideLine.addLine(to: p)
                        ctx.stroke(
                            guideLine,
                            with: .color(.yellow.opacity(0.92)),
                            style: StrokeStyle(lineWidth: 2, dash: [4, 3])
                        )
                        let glow = CGRect(x: p.x - 8, y: p.y - 8, width: 16, height: 16)
                        ctx.fill(Path(ellipseIn: glow), with: .color(.orange.opacity(0.45)))
                        let dot = CGRect(x: p.x - 4.5, y: p.y - 4.5, width: 9, height: 9)
                        ctx.fill(Path(ellipseIn: dot), with: .color(.yellow))
                    } else {
                        let glow = CGRect(x: p.x - 6, y: p.y - 6, width: 12, height: 12)
                        ctx.fill(Path(ellipseIn: glow), with: .color(.green.opacity(0.35)))
                        let dot = CGRect(x: p.x - 3.5, y: p.y - 3.5, width: 7, height: 7)
                        ctx.fill(Path(ellipseIn: dot), with: .color(.green))
                    }
                }

                // 中心蓝色箭头 = 你自己（永远面朝正上方）
                var arrow = Path()
                arrow.move(to: CGPoint(x: c.x, y: c.y - 8))
                arrow.addLine(to: CGPoint(x: c.x + 6, y: c.y + 6))
                arrow.addLine(to: CGPoint(x: c.x, y: c.y + 3))
                arrow.addLine(to: CGPoint(x: c.x - 6, y: c.y + 6))
                arrow.closeSubpath()
                ctx.fill(arrow, with: .color(.blue))
                ctx.stroke(arrow, with: .color(.white), lineWidth: 1.5)
            }
            .clipShape(RoundedRectangle(cornerRadius: 16))

            // 叠加物品文字标签
            ForEach(anchors) { obj in
                let isTarget = (highlightedAnchorID == obj.id)
                let p = toMapPoint(SIMD2<Float>(obj.worldPosition.x, obj.worldPosition.z))
                if p.x > 10 && p.x < size - 10 && p.y > 14 && p.y < size - 10 {
                    Text(isTarget ? "🎯\(obj.detailLabel)" : obj.detailLabel)
                        .font(.system(size: isTarget ? 10 : 9, weight: .bold))
                        .foregroundColor(isTarget ? .yellow : .green)
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(Color.black.opacity(0.78))
                        .cornerRadius(4)
                        .position(x: p.x, y: max(14, p.y - 11))
                }
            }

            // 顶部微标
            VStack {
                HStack {
                    Text("俯视空间图(\(Int(maxRangeMeters))m)")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundColor(.cyan)
                    Spacer()
                    Text(isExpanded ? "缩" : "扩")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundColor(.yellow)
                }
                .padding(.horizontal, 8)
                .padding(.top, 5)
                Spacer()
                HStack(spacing: 5) {
                    Text("+原").foregroundColor(.red)
                    Text("●体\(voxels.count)").foregroundColor(.mint)
                    Text("●锚\(anchors.count)").foregroundColor(.green)
                }
                .font(.system(size: 8, weight: .bold))
                .padding(.bottom, 3)
            }
        }
        .frame(width: size, height: size)
        .onTapGesture {
            withAnimation(.spring(response: 0.25)) {
                isExpanded.toggle()
            }
        }
    }
}
