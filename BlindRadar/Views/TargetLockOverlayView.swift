import SwiftUI

/// 屏幕上实时绘制的图形化目标锁定框 + AR 十字准星（供视觉确认模型锁定的到底是不是目标物体）
struct LockedVisualTarget: Equatable {
    /// 竖屏相机归一化坐标（左上角原点 0..1）
    let normalizedRect: CGRect
    /// 模型给出的具体物体标签（例如“黑色垃圾桶”）
    let label: String
    /// LiDAR 框内实测距离（米）
    let distanceMeters: Float?
    /// 当前稳定方位文案（如“前方”、“向左脚下”）
    let directionText: String
    /// 追踪状态（“Qwen锁定” 或 “60FPS追踪”）
    let sourceTag: String
    /// 竖屏相机图像分辨率（用于精确匹配 ARSCNView 的 AspectFill 裁剪）
    let portraitImageSize: CGSize
}

struct RejectedVisualCandidate: Equatable {
    let normalizedRect: CGRect
    let reason: String
    let portraitImageSize: CGSize
}

struct TargetLockOverlayView: View {
    let lockedTarget: LockedVisualTarget?
    let rejectedCandidate: RejectedVisualCandidate?
    let activeSearchTarget: String?
    let isScanning: Bool

    var body: some View {
        GeometryReader { geo in
            ZStack {
                if let rejected = rejectedCandidate, lockedTarget == nil {
                    let rRect = mapToScreenRect(
                        normRect: rejected.normalizedRect,
                        portraitImageSize: rejected.portraitImageSize,
                        viewSize: geo.size
                    )
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.orange, style: StrokeStyle(lineWidth: 2.5, dash: [6, 5]))
                        .frame(width: rRect.width, height: rRect.height)
                        .position(x: rRect.midX, y: rRect.midY)

                    Text("✗ 已排除：\(rejected.reason)")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(.black)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(Color.orange)
                        .cornerRadius(7)
                        .position(
                            x: min(max(rRect.midX, 110), geo.size.width - 110),
                            y: max(rRect.minY - 20, 115)
                        )
                }

                if let target = lockedTarget {
                    let rect = mapToScreenRect(
                        normRect: target.normalizedRect,
                        portraitImageSize: target.portraitImageSize,
                        viewSize: geo.size
                    )

                    // 1. 半透明绿色锁定填充
                    RoundedRectangle(cornerRadius: 10)
                        .fill(Color.green.opacity(0.14))
                        .frame(width: rect.width, height: rect.height)
                        .position(x: rect.midX, y: rect.midY)

                    // 2. 高亮霓虹绿主框 + 四角瞄准括号
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(Color.green, lineWidth: 3)
                        .frame(width: rect.width, height: rect.height)
                        .position(x: rect.midX, y: rect.midY)
                        .shadow(color: .black.opacity(0.7), radius: 3)

                    CornerBracketsShape()
                        .stroke(Color.yellow, style: StrokeStyle(lineWidth: 4.5, lineCap: .round))
                        .frame(width: rect.width + 6, height: rect.height + 6)
                        .position(x: rect.midX, y: rect.midY)

                    // 3. 目标中心 AR 十字准星
                    CrosshairView()
                        .position(x: rect.midX, y: rect.midY)

                    // 4. 框上方清晰标签牌（视觉一眼确认锁定的到底是不是目标！）
                    let distStr = target.distanceMeters.map { String(format: " · %.2fm", $0) } ?? ""
                    let badgeText = "🎯 \(target.label)\(distStr) · \(target.directionText) [\(target.sourceTag)]"
                    Text(badgeText)
                        .font(.system(size: 13, weight: .bold))
                        .foregroundColor(.black)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Color.green)
                        .cornerRadius(8)
                        .shadow(color: .black.opacity(0.6), radius: 3)
                        .position(
                            x: min(max(rect.midX, 110), geo.size.width - 110),
                            y: max(rect.minY - 22, 115)
                        )
                } else if let searchName = activeSearchTarget {
                    // 未锁定前在屏幕中央显示温和的扫描准星提示
                    VStack(spacing: 8) {
                        ZStack {
                            Circle()
                                .stroke(Color.yellow.opacity(0.75), style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                                .frame(width: 72, height: 72)
                            CrosshairView(color: .yellow)
                        }
                        Text(isScanning ? "🔍 正在精确定位「\(searchName)」..." : "请缓慢转动镜头寻找「\(searchName)」")
                            .font(.system(size: 13, weight: .bold))
                            .foregroundColor(.yellow)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 5)
                            .background(Color.black.opacity(0.68))
                            .cornerRadius(8)
                    }
                    .position(x: geo.size.width * 0.5, y: geo.size.height * 0.48)
                }
            }
        }
        .allowsHitTesting(false)
    }

    /// 精确对齐 ARSCNView 的 AspectFill 缩放与裁剪，确保绿框一像素不偏地套在真实物体上
    private func mapToScreenRect(
        normRect: CGRect,
        portraitImageSize: CGSize,
        viewSize: CGSize
    ) -> CGRect {
        let imgW = max(1, portraitImageSize.width)
        let imgH = max(1, portraitImageSize.height)
        let scale = max(viewSize.width / imgW, viewSize.height / imgH)
        let dispW = imgW * scale
        let dispH = imgH * scale
        let offsetX = (viewSize.width - dispW) * 0.5
        let offsetY = (viewSize.height - dispH) * 0.5

        let x = offsetX + normRect.minX * dispW
        let y = offsetY + normRect.minY * dispH
        let w = max(36, normRect.width * dispW)
        let h = max(36, normRect.height * dispH)
        return CGRect(x: x, y: y, width: w, height: h)
    }
}

private struct CrosshairView: View {
    var color: Color = .green

    var body: some View {
        ZStack {
            Rectangle()
                .fill(color)
                .frame(width: 20, height: 2.5)
            Rectangle()
                .fill(color)
                .frame(width: 2.5, height: 20)
            Circle()
                .fill(Color.white)
                .frame(width: 5, height: 5)
        }
        .shadow(color: .black.opacity(0.8), radius: 2)
    }
}

private struct CornerBracketsShape: Shape {
    func path(in rect: CGRect) -> Path {
        var p = Path()
        let len = min(22, min(rect.width, rect.height) * 0.28)

        // 左上
        p.move(to: CGPoint(x: rect.minX, y: rect.minY + len))
        p.addLine(to: CGPoint(x: rect.minX, y: rect.minY))
        p.addLine(to: CGPoint(x: rect.minX + len, y: rect.minY))
        // 右上
        p.move(to: CGPoint(x: rect.maxX - len, y: rect.minY))
        p.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))
        p.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + len))
        // 右下
        p.move(to: CGPoint(x: rect.maxX, y: rect.maxY - len))
        p.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
        p.addLine(to: CGPoint(x: rect.maxX - len, y: rect.maxY))
        // 左下
        p.move(to: CGPoint(x: rect.minX + len, y: rect.maxY))
        p.addLine(to: CGPoint(x: rect.minX, y: rect.maxY))
        p.addLine(to: CGPoint(x: rect.minX, y: rect.maxY - len))

        return p
    }
}
