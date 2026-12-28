import SwiftUI
import UIKit

/// 盲人居家寻物 & 识图体验版主界面（默认安静克制 + 双模型级联 + 常用居家快捷寻物）
struct ContentView: View {
    @StateObject private var vm = BlindRadarViewModel()
    /// 清屏调试透视模式：一键收起所有按钮，100% 露出整块镜头查看绿框/橙框/AR 3D锚点与识别准确度
    @State private var isCleanViewport: Bool = false

    var body: some View {
        ZStack {
            ARCameraPreviewView(
                session: vm.cameraEngine.session,
                showARAnchors: vm.showARAnchors,
                show3DMesh: vm.show3DMesh,
                rememberedObjects: vm.rememberedAnchors,
                highlightedAnchorID: vm.guidedAnchorObject?.id,
                onTapAnchorObjectID: { objID in
                    vm.inspectZoneCard(byID: objID)
                }
            )
            .ignoresSafeArea()

            // 建图时可视化【收窄核心锚点取景框（72%×76%）】，让你一眼看清当前锚点精确记录的窄视野范围！
            if vm.isSceneMappingEnabled {
                GeometryReader { geo in
                    let crop = MLXFastVLMProvider.tightMappingCropRect
                    ZStack {
                        RoundedRectangle(cornerRadius: 14)
                            .stroke(Color.cyan.opacity(0.85), style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                            .frame(width: geo.size.width * crop.width, height: geo.size.height * crop.height)
                            .position(
                                x: geo.size.width * crop.midX,
                                y: geo.size.height * crop.midY
                            )

                        Text("📐 锚点窄区取景范围（左｜中｜右独立纵深）")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.cyan)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Color.black.opacity(0.68))
                            .cornerRadius(6)
                            .position(x: geo.size.width * crop.midX, y: max(28, geo.size.height * crop.minY - 14))
                    }
                }
                .allowsHitTesting(false)
                .ignoresSafeArea()
            }

            // 图形化目标锁定绿框 + 橙色排除虚线框 + AR 十字准星（方便肉眼实时确认模型锁定的到底是不是目标物品！）
            TargetLockOverlayView(
                lockedTarget: vm.lockedVisualTarget,
                rejectedCandidate: vm.rejectedVisualCandidate,
                activeSearchTarget: vm.activeSearchTarget,
                isScanning: vm.isAnsweringScene
            )
            .ignoresSafeArea()

            // 非 VoiceOver 下的全屏快捷手势：开启 iOS 旁白（VoiceOver）时自动让位，改由系统原生双指双击 Magic Tap 与双指画 Z Escape 接管，零焦点冲突！
            if !UIAccessibility.isVoiceOverRunning {
                Color.clear
                    .contentShape(Rectangle())
                    .ignoresSafeArea()
                    .onTapGesture(count: 2) {
                        vm.stopAll()
                    }
                    .onTapGesture(count: 1) {
                        vm.toggleVoiceListening()
                    }
                    .onLongPressGesture(minimumDuration: 0.65) {
                        vm.readVisibleText()
                    }
                    .accessibilityHidden(true)
            }

            if isCleanViewport {
                // 清屏透视调试模式：隐藏全部面板，只留右上角极简恢复/AR锚点小胶囊 + 底部1行半透明识别字幕
                VStack {
                    HStack(spacing: 8) {
                        if vm.lastInferenceMs > 0 || vm.activeSearchTarget != nil {
                            Text(
                                vm.lastInferenceMs > 0
                                    ? String(format: "⚡ %.2f FPS · %dms · %@", vm.rollingFPS, vm.lastInferenceMs, vm.lastInputDimsText)
                                    : "⚡ 测速中..."
                            )
                            .font(.system(size: 13, weight: .heavy, design: .monospaced))
                            .foregroundColor(.green)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .background(Color.black.opacity(0.75))
                            .cornerRadius(10)
                        }
                        if vm.showARAnchors {
                            SpatialRadarMinimapView(
                                userPosXZ: vm.minimapUserPosXZ,
                                userForwardXZ: vm.minimapUserFwdXZ,
                                walkingTrailXZ: vm.minimapTrailXZ,
                                anchors: vm.rememberedAnchors,
                                voxels: vm.voxelNodes,
                                keyframePositionsXZ: vm.minimapKeyframePositionsXZ,
                                highlightedAnchorID: vm.guidedAnchorObject?.id
                            )
                        }
                        Spacer()
                        VStack(alignment: .trailing, spacing: 8) {
                            HStack(spacing: 8) {
                                Button {
                                    vm.toggleARAnchorDebugView()
                                } label: {
                                    Image(systemName: vm.showARAnchors ? "arkit" : "mappin.and.ellipse")
                                        .font(.system(size: 14, weight: .bold))
                                        .foregroundColor(vm.showARAnchors ? .black : .white)
                                        .padding(9)
                                        .background(vm.showARAnchors ? Color.yellow : Color.black.opacity(0.55))
                                        .clipShape(Circle())
                                }

                                if vm.activeSearchTarget != nil || vm.isOutdoorCruiseEnabled || vm.isSceneChangeNarrationEnabled || vm.isSceneMappingEnabled {
                                    Button {
                                        vm.stopAll()
                                    } label: {
                                        Image(systemName: "stop.fill")
                                            .font(.system(size: 13, weight: .bold))
                                            .foregroundColor(.white)
                                            .padding(9)
                                            .background(Color.red.opacity(0.9))
                                            .clipShape(Circle())
                                    }
                                }

                                Button {
                                    withAnimation(.easeInOut(duration: 0.2)) {
                                        isCleanViewport = false
                                    }
                                } label: {
                                    HStack(spacing: 4) {
                                        Image(systemName: "rectangle.compress.vertical")
                                            .font(.system(size: 12, weight: .bold))
                                        Text("展开菜单")
                                            .font(.system(size: 12, weight: .bold))
                                    }
                                    .foregroundColor(.white)
                                    .padding(.horizontal, 11)
                                    .padding(.vertical, 8)
                                    .background(Color.black.opacity(0.62))
                                    .cornerRadius(16)
                                }
                            }
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.top, 10)

                    Spacer()

                    Text(vm.assistantMessage)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundColor(.white)
                        .lineLimit(2)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 7)
                        .background(Color.black.opacity(0.52))
                        .cornerRadius(10)
                        .padding(.horizontal, 14)
                        .padding(.bottom, 16)
                }
            } else if !vm.isDebugModeEnabled {
                // Phase 2 盲人纯净无障碍模式：隐藏全部开发者/视觉调试杂音，固定 4 键肌肉记忆布局 + 100% VoiceOver 原生兼容！
                VStack(spacing: 10) {
                    topStatusBar
                    safetyBanners
                    Spacer(minLength: 8)
                    blindPureControlPanel
                }
                .padding(.horizontal, 12)
                .padding(.top, 8)
                .padding(.bottom, 14)
            } else {
                VStack(spacing: 5) {
                    topStatusBar
                    livePerformanceFPSBar
                    vlmSwitcherBar
                    if vm.showARAnchors || vm.isSceneMappingEnabled || vm.activeSearchTarget != nil || vm.isRecordingDataset {
                        camera3DCoordinateHUD
                    }
                    safetyBanners

                    if vm.showARAnchors || vm.guidedAnchorObject != nil {
                        VStack(alignment: .leading, spacing: 4) {
                            HStack(alignment: .top, spacing: 6) {
                                SpatialRadarMinimapView(
                                    userPosXZ: vm.minimapUserPosXZ,
                                    userForwardXZ: vm.minimapUserFwdXZ,
                                    walkingTrailXZ: vm.minimapTrailXZ,
                                    anchors: vm.rememberedAnchors,
                                    voxels: vm.voxelNodes,
                                    keyframePositionsXZ: vm.minimapKeyframePositionsXZ,
                                    highlightedAnchorID: vm.guidedAnchorObject?.id
                                )
                                Spacer(minLength: 4)
                                if vm.showARAnchors {
                                    VStack(alignment: .trailing, spacing: 4) {
                                        Button {
                                            vm.saveSpatialRoomMap(announce: true)
                                        } label: {
                                            Label("保存", systemImage: "externaldrive.fill.badge.checkmark")
                                                .font(.system(size: 10, weight: .bold))
                                                .foregroundColor(.black)
                                                .padding(.horizontal, 7)
                                                .padding(.vertical, 4)
                                                .background(Color.green.opacity(0.92))
                                                .cornerRadius(7)
                                        }

                                        Button {
                                            vm.rescanSceneFromScratch()
                                        } label: {
                                            Label("重扫", systemImage: "arrow.counterclockwise.circle.fill")
                                                .font(.system(size: 10, weight: .bold))
                                                .foregroundColor(.white)
                                                .padding(.horizontal, 7)
                                                .padding(.vertical, 4)
                                                .background(Color.orange.opacity(0.88))
                                                .cornerRadius(7)
                                        }

                                        Button {
                                            vm.announceSpatialCatalog()
                                        } label: {
                                            Label("朗读(\(vm.voxelNodes.count))", systemImage: "speaker.wave.2.fill")
                                                .font(.system(size: 10, weight: .bold))
                                                .foregroundColor(.white)
                                                .padding(.horizontal, 7)
                                                .padding(.vertical, 4)
                                                .background(Color.black.opacity(0.68))
                                                .cornerRadius(7)
                                        }
                                    }
                                }
                            }

                            // 可直接点开的【3D 体素坐标点】调试胶囊条：显示真实 (X,Y,Z) + 高度层，点开实时看相对你当前蹲起/站位的坐标！
                            if !vm.voxelNodes.isEmpty {
                                ScrollView(.horizontal, showsIndicators: false) {
                                    HStack(spacing: 5) {
                                        ForEach(vm.voxelNodes) { vox in
                                            let isSelected = (vm.inspectedVoxelNode?.id == vox.id)
                                            let isGuided = (vm.guidedAnchorObject?.id == vox.id)
                                            let tierIcon = vox.heightTier == "高处" ? "⬆️" : (vox.heightTier == "地面" ? "⬇️" : "▪️")
                                            Button {
                                                withAnimation(.easeInOut(duration: 0.16)) {
                                                    vm.inspectedZoneCard = nil
                                                    vm.inspectedVoxelNode = isSelected ? nil : vox
                                                }
                                            } label: {
                                                HStack(spacing: 3) {
                                                    Text(isGuided ? "🎯" : tierIcon)
                                                    Text("\(vox.shortTitle)\(vox.compactCoordTag)")
                                                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                                                }
                                                .foregroundColor((isSelected || isGuided) ? .black : .white)
                                                .padding(.horizontal, 7)
                                                .padding(.vertical, 3.5)
                                                .background(isGuided ? Color.yellow : (isSelected ? Color.mint : Color.black.opacity(0.72)))
                                                .overlay(
                                                    RoundedRectangle(cornerRadius: 7)
                                                        .stroke(vox.isVerifiedObject ? Color.green : Color.cyan.opacity(0.65), lineWidth: 1)
                                                )
                                                .cornerRadius(7)
                                            }
                                        }
                                    }
                                }
                            } else if !vm.captionCards.isEmpty {
                                ScrollView(.horizontal, showsIndicators: false) {
                                    HStack(spacing: 5) {
                                        ForEach(vm.captionCards) { card in
                                            let isSelected = (vm.inspectedZoneCard?.id == card.id)
                                            let isGuided = (vm.guidedAnchorObject?.id == card.id)
                                            Button {
                                                withAnimation(.easeInOut(duration: 0.16)) {
                                                    vm.inspectedVoxelNode = nil
                                                    vm.inspectedZoneCard = isSelected ? nil : card
                                                }
                                            } label: {
                                                HStack(spacing: 3) {
                                                    Text(isGuided ? "🎯" : "🌐")
                                                    Text("\(card.zoneTitle)(\(card.pitchTag))")
                                                        .font(.system(size: 10, weight: .bold))
                                                }
                                                .foregroundColor((isSelected || isGuided) ? .black : .white)
                                                .padding(.horizontal, 7)
                                                .padding(.vertical, 3.5)
                                                .background(isGuided ? Color.yellow : (isSelected ? Color.cyan : Color.black.opacity(0.72)))
                                                .overlay(
                                                    RoundedRectangle(cornerRadius: 7)
                                                        .stroke(Color.cyan.opacity(0.7), lineWidth: 1)
                                                )
                                                .cornerRadius(7)
                                            }
                                        }
                                    }
                                }
                            }

                            // 展开查看的【真 3D 坐标体素详情浮卡】：实时用 Rᵀ(P_obj - P_user) 显示人蹲下/移动后的三维相对位置 + 方差 σ！
                            if let vox = vm.inspectedVoxelNode {
                                let rel = ARCameraEngine.transformToCameraLocal(
                                    worldPos: vox.worldPosition,
                                    from: vm.latestCameraTransform
                                )
                                VStack(alignment: .leading, spacing: 3) {
                                    HStack {
                                        Text("📦 \(vox.heightTier) · 观测\(vox.observationCount)次 · σ=\(String(format: "%.2f", vox.stdDevMeters))m")
                                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                                            .foregroundColor(.mint)
                                        Spacer()
                                        Button {
                                            vm.deleteVoxelNode(vox)
                                        } label: {
                                            Image(systemName: "trash")
                                                .font(.system(size: 11, weight: .bold))
                                                .foregroundColor(.red)
                                        }
                                        Button {
                                            vm.inspectedVoxelNode = nil
                                        } label: {
                                            Image(systemName: "xmark.circle.fill")
                                                .font(.system(size: 13))
                                                .foregroundColor(.white.opacity(0.8))
                                        }
                                    }
                                    Text(String(format: "世界(0,0,0): X%+.2f  Y%+.2f  Z%+.2f m", vox.meanX, vox.meanY, vox.meanZ))
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .foregroundColor(.cyan)
                                    Text(String(format: "相对镜头(RᵀΔP): %@%.2fm · %@%.2fm · 前%+.2fm · 偏航%+.0f° 仰角%+.0f°",
                                                rel.rightMeters >= 0 ? "右" : "左", abs(rel.rightMeters),
                                                rel.upMeters >= 0 ? "高" : "低", abs(rel.upMeters),
                                                rel.forwardMeters, rel.yawDeg, rel.pitchErrDeg))
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .foregroundColor(.yellow)
                                    Text("物品：\(vox.entries.joined(separator: " | "))")
                                        .font(.system(size: 11))
                                        .foregroundColor(.white)
                                        .lineLimit(2)
                                }
                                .padding(8)
                                .background(Color.black.opacity(0.86))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10)
                                        .stroke(Color.mint.opacity(0.85), lineWidth: 1.2)
                                )
                                .cornerRadius(10)
                            } else if let card = vm.inspectedZoneCard {
                                VStack(alignment: .leading, spacing: 3) {
                                    HStack {
                                        Text("🌐 \(card.zoneTitle) · \(card.pitchTag)")
                                            .font(.system(size: 11, weight: .bold))
                                            .foregroundColor(.cyan)
                                        Spacer()
                                        Button {
                                            vm.deleteZoneCard(card)
                                        } label: {
                                            Image(systemName: "trash")
                                                .font(.system(size: 11, weight: .bold))
                                                .foregroundColor(.red)
                                        }
                                        Button {
                                            vm.inspectedZoneCard = nil
                                        } label: {
                                            Image(systemName: "xmark.circle.fill")
                                                .font(.system(size: 13))
                                                .foregroundColor(.white.opacity(0.8))
                                        }
                                    }
                                    if !card.leftText.isEmpty {
                                        Text("⬅️ \(card.leftText)").font(.system(size: 11)).foregroundColor(.white).lineLimit(1)
                                    }
                                    if !card.centerText.isEmpty {
                                        Text("⬆️ \(card.centerText)").font(.system(size: 11)).foregroundColor(.white).lineLimit(1)
                                    }
                                    if !card.rightText.isEmpty {
                                        Text("➡️ \(card.rightText)").font(.system(size: 11)).foregroundColor(.white).lineLimit(1)
                                    }
                                }
                                .padding(8)
                                .background(Color.black.opacity(0.86))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10)
                                        .stroke(Color.cyan.opacity(0.85), lineWidth: 1.2)
                                )
                                .cornerRadius(10)
                            }
                        }
                    }

                    Spacer(minLength: 4)
                    bottomControlPanel
                }
                .padding(.horizontal, 10)
                .padding(.top, 6)
                .padding(.bottom, 10)
            }
        }
        .accessibilityAction(.magicTap) {
            vm.handleMagicTap()
        }
        .accessibilityAction(.escape) {
            vm.stopAll()
        }
        .sheet(isPresented: $vm.isShowingModelManager) {
            ModelManagerSheet(vm: vm)
        }
        .onAppear { vm.start() }
        .onDisappear { vm.stop() }
    }

    // MARK: - 独立全宽大号实时 FPS / 毫秒耗时 / 像素尺寸仪表条（绝不被顶部按钮挤压遮挡！）

    private var livePerformanceFPSBar: some View {
        HStack(spacing: 8) {
            if vm.lastInferenceMs > 0 {
                Text(String(format: "⚡ %.2f FPS", vm.rollingFPS))
                    .font(.system(size: 16, weight: .heavy, design: .monospaced))
                    .foregroundColor(vm.rollingFPS >= 1.0 ? .green : .yellow)
                Text("\(vm.lastInferenceMs)ms")
                    .font(.system(size: 14, weight: .bold, design: .monospaced))
                    .foregroundColor(.cyan)
                if !vm.lastInputDimsText.isEmpty {
                    Text(vm.lastInputDimsText)
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundColor(.white)
                }
            } else if vm.activeSearchTarget != nil {
                ProgressView()
                    .scaleEffect(0.75)
                    .tint(.yellow)
                Text("测速中 \(vm.lastDynamicResTag)")
                    .font(.system(size: 13, weight: .bold, design: .monospaced))
                    .foregroundColor(.yellow)
            } else {
                Text("⚡ -- FPS")
                    .font(.system(size: 15, weight: .heavy, design: .monospaced))
                    .foregroundColor(.gray)
                Text(vm.searchResPreset.shortTitle)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.orange)
            }
            Spacer(minLength: 4)
            if vm.liveAvailableMemoryMB > 0 {
                Text("余\(vm.liveAvailableMemoryMB)M")
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .foregroundColor(vm.liveAvailableMemoryMB < 800 ? .red : .mint)
            }
            Text((vm.useOWLv2FastDetector && vm.isOWLv2Ready) ? "🦉OWL-v2" : vm.selectedQAModel.shortTitle)
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(.black)
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background((vm.useOWLv2FastDetector && vm.isOWLv2Ready) ? Color.green : Color.cyan)
                .cornerRadius(5)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.black.opacity(0.88))
        .overlay(
            RoundedRectangle(cornerRadius: 9)
                .stroke(vm.lastInferenceMs > 0 ? (vm.rollingFPS >= 1.0 ? Color.green : Color.yellow) : Color.cyan.opacity(0.65), lineWidth: 1.4)
        )
        .cornerRadius(9)
    }

    // MARK: - 实时镜头 3D 空间坐标 HUD（随时查看人蹲下/移动相对 (0,0,0) 原点的精确 X/Y/Z 与偏航/俯仰！）

    private var camera3DCoordinateHUD: some View {
        HStack(spacing: 6) {
            Text(String(format: "🧭 X%+.2f Y%+.2f Z%+.2f", vm.cameraWorldPos.x, vm.cameraWorldPos.y, vm.cameraWorldPos.z))
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundColor(.cyan)
            Text(String(format: "航%+.0f°仰%+.0f°", vm.cameraYawDeg, vm.cameraPitchDeg))
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .foregroundColor(.yellow)
            Spacer(minLength: 2)
            if let fy = vm.detectedFloorY {
                Text(String(format: "地%+.2fm", fy))
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(.green)
            } else {
                Text("地--")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(.orange)
            }
            Text(String(format: "📦%d", vm.voxelNodes.count))
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundColor(.mint)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(Color.black.opacity(0.70))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.cyan.opacity(0.45), lineWidth: 1)
        )
        .cornerRadius(8)
    }

    // MARK: - 顶部状态栏（紧凑小尺寸，不挤占雷达与取景视野）

    private var topStatusBar: some View {
        HStack(spacing: 6) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 5) {
                    Circle()
                        .fill(statusDotColor)
                        .frame(width: 8, height: 8)
                    Text(headerTitle)
                        .font(.system(size: 13, weight: .bold))
                        .foregroundColor(.white)
                        .lineLimit(1)
                }

                Text(statusSubtitle)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundColor(.white.opacity(0.88))
                    .lineLimit(1)
            }

            Spacer(minLength: 4)

            Button {
                withAnimation(.easeInOut(duration: 0.18)) {
                    vm.isDebugModeEnabled.toggle()
                }
            } label: {
                Image(systemName: vm.isDebugModeEnabled ? "eye.slash.fill" : "wrench.and.screwdriver.fill")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(vm.isDebugModeEnabled ? .green : .orange)
                    .padding(6)
                    .background(Color.black.opacity(0.55))
                    .clipShape(Circle())
            }
            .accessibilityLabel(vm.isDebugModeEnabled ? "切换到盲人纯净模式" : "切换到调试模式")
            .accessibilityHint("盲人纯净模式只保留固定四个大按钮，最适合旁白盲操")

            if vm.isDebugModeEnabled {
                Button {
                    withAnimation(.easeInOut(duration: 0.2)) {
                        isCleanViewport = true
                    }
                } label: {
                    Image(systemName: "viewfinder")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(.cyan)
                        .padding(6)
                        .background(Color.black.opacity(0.55))
                        .clipShape(Circle())
                }
                .accessibilityLabel("清屏透视调试模式，收起全部按钮")
            }

            Button {
                vm.toggleTorchManually()
            } label: {
                Image(systemName: vm.isTorchActive ? "flashlight.on.fill" : "flashlight.off.fill")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(vm.isTorchActive ? .yellow : .white)
                    .padding(6)
                    .background(Color.black.opacity(0.55))
                    .clipShape(Circle())
            }
            .accessibilityLabel(vm.isTorchActive ? "关闭补光灯" : "开启补光灯")

            Button {
                vm.isShowingModelManager = true
            } label: {
                Image(systemName: "cpu")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.white)
                    .padding(6)
                    .background(Color.black.opacity(0.55))
                    .clipShape(Circle())
            }
            .accessibilityLabel("视觉模型管理与安全设置")

            Button {
                vm.isSoundEffectsOn.toggle()
            } label: {
                Image(systemName: vm.isSoundEffectsOn ? "speaker.wave.2.fill" : "speaker.slash.fill")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.white)
                    .padding(6)
                    .background(Color.black.opacity(0.55))
                    .clipShape(Circle())
            }
            .accessibilityLabel(vm.isSoundEffectsOn ? "关闭提示音" : "开启提示音")
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial)
        .cornerRadius(11)
    }

    // MARK: - 换视角播报 + 原始数据采集 + 模型状态切换条（Phase 0 P0.7 隐藏重型手动建图入口，P0.8 接入原始数据采集）

    private var vlmSwitcherBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 5) {
                Button {
                    vm.toggleOutdoorCruise()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: vm.isOutdoorCruiseEnabled ? "figure.walk.motion" : "figure.walk")
                            .font(.system(size: 10, weight: .bold))
                        Text(vm.isOutdoorCruiseEnabled ? "🚶巡航中" : "🚶实时巡航")
                            .font(.system(size: 10, weight: .bold))
                    }
                    .foregroundColor(vm.isOutdoorCruiseEnabled ? .black : .white)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(vm.isOutdoorCruiseEnabled ? Color.green : Color.orange.opacity(0.92))
                    .cornerRadius(8)
                }
                .accessibilityLabel(vm.isOutdoorCruiseEnabled ? "关闭实时安全巡航" : "开启实时安全巡航")

                Button {
                    vm.toggleOWLv2FastDetector()
                } label: {
                    Text(vm.isOWLv2Ready ? (vm.useOWLv2FastDetector ? "🦉OWL-v2·开" : "🦉OWL-v2·关") : "🦉OWL未装")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor((vm.isOWLv2Ready && vm.useOWLv2FastDetector) ? .black : .white)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background((vm.isOWLv2Ready && vm.useOWLv2FastDetector) ? Color.green : Color.purple.opacity(0.80))
                        .cornerRadius(8)
                }
                .accessibilityLabel(vm.useOWLv2FastDetector ? "当前使用 OWL-v2 纯视觉极速寻物，轻点切回 Qwen 对比" : "轻点开启 OWL-v2 纯视觉极速寻物")

                Button {
                    vm.cycleSceneEnvironmentMode()
                } label: {
                    Text(vm.preferredSceneEnvironment.shortTitle)
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(.white)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(Color.indigo.opacity(0.92))
                        .cornerRadius(8)
                }
                .accessibilityLabel("切换全景导览环境模式，当前\(vm.preferredSceneEnvironment.voiceTitle)")

                Button {
                    vm.toggleStrong2BForInspection()
                } label: {
                    Text(vm.useStrong2BForInspection ? "💎2B精判·开" : "💎2B精判·关")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(vm.useStrong2BForInspection ? .black : .white)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(vm.useStrong2BForInspection ? Color.cyan : Color.gray.opacity(0.75))
                        .cornerRadius(8)
                }
                .accessibilityLabel(vm.useStrong2BForInspection ? "全景导览与精细识物已开启2B强模型" : "已关闭自动切2B强模型")

                Button {
                    vm.cycleSearchResPreset()
                } label: {
                    HStack(spacing: 3) {
                        Text(vm.searchResPreset.shortTitle)
                            .font(.system(size: 10, weight: .bold))
                    }
                    .foregroundColor(.black)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(Color.orange)
                    .cornerRadius(8)
                }
                .accessibilityLabel("切换寻物分辨率，当前\(vm.searchResPreset.shortTitle)")

                Button {
                    vm.useClockFaceGuidance.toggle()
                } label: {
                    Text(vm.useClockFaceGuidance ? "🕒 时钟方位" : "📐 精准角度")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(vm.useClockFaceGuidance ? .black : .white)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(vm.useClockFaceGuidance ? Color.mint : Color.gray.opacity(0.75))
                        .cornerRadius(8)
                }
                .accessibilityLabel(vm.useClockFaceGuidance ? "当前使用时钟方位提示，轻点切换精准角度" : "当前使用精准角度提示，轻点切换时钟方位")

                Button {
                    vm.toggleDatasetRecording()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: vm.isRecordingDataset ? "record.circle.fill" : "camera.shutter.button")
                            .font(.system(size: 10, weight: .bold))
                        Text(vm.isRecordingDataset ? "⏹ 采集中(\(vm.recordedDatasetFrames))" : "📸 采集")
                            .font(.system(size: 10, weight: .bold))
                    }
                    .foregroundColor(.white)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(vm.isRecordingDataset ? Color.red : Color.teal.opacity(0.90))
                    .cornerRadius(8)
                }

                Button {
                    vm.toggleARAnchorDebugView()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: vm.showARAnchors ? "arkit" : "mappin.and.ellipse")
                            .font(.system(size: 10, weight: .bold))
                        Text(vm.showARAnchors ? "AR·开(\(vm.voxelNodes.count))" : "📍 AR坐标")
                            .font(.system(size: 10, weight: .bold))
                    }
                    .foregroundColor(vm.showARAnchors ? .black : .white)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(vm.showARAnchors ? Color.yellow : Color.blue.opacity(0.85))
                    .cornerRadius(8)
                }

                if vm.cameraEngine.isMeshReconstructionSupported {
                    Button {
                        vm.toggle3DMeshView()
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "cube.fill")
                                .font(.system(size: 10, weight: .bold))
                            Text(vm.show3DMesh ? "网格·开" : "🧊 网格")
                                .font(.system(size: 10, weight: .bold))
                        }
                        .foregroundColor(vm.show3DMesh ? .black : .white)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(vm.show3DMesh ? Color.cyan : Color.indigo.opacity(0.88))
                        .cornerRadius(8)
                    }
                }

                Button {
                    vm.toggleSceneChangeNarration()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: vm.isSceneChangeNarrationEnabled ? "pause.fill" : "eye.circle.fill")
                            .font(.system(size: 10, weight: .bold))
                        Text(vm.isSceneChangeNarrationEnabled ? "播报中" : "换视角")
                            .font(.system(size: 10, weight: .bold))
                    }
                    .foregroundColor(vm.isSceneChangeNarrationEnabled ? .black : .white)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(vm.isSceneChangeNarrationEnabled ? Color.green : Color.purple.opacity(0.85))
                    .cornerRadius(8)
                }
            }
        }
    }

    // MARK: - 安全预警 & 进度条

    @ViewBuilder
    private var safetyBanners: some View {
        if let guide = vm.anchorGuidanceBanner {
            HStack(spacing: 8) {
                Image(systemName: "location.north.line.fill")
                    .foregroundColor(.black)
                Text(guide)
                    .font(.system(size: 13, weight: .bold))
                    .foregroundColor(.black)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 7)
            .padding(.horizontal, 10)
            .background(Color.yellow)
            .cornerRadius(10)
        }

        if vm.suggestRescanBanner {
            Button {
                vm.rescanSceneFromScratch()
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "arrow.triangle.2.circlepath.circle.fill")
                        .foregroundColor(.white)
                    Text("检测到房间物品布局已变化，点此重新扫描空间")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(.white)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 7)
                .padding(.horizontal, 10)
                .background(Color.orange.opacity(0.92))
                .cornerRadius(10)
            }
        }

        if let mapBadge = vm.roomMapStatusBadge, vm.anchorGuidanceBanner == nil {
            Text(mapBadge)
                .font(.system(size: 11, weight: .semibold))
                .foregroundColor(.cyan)
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
                .background(Color.black.opacity(0.62))
                .cornerRadius(8)
        }

        if let alertText = vm.collisionAlertText {
            HStack(spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundColor(.yellow)
                Text("LiDAR 急停防撞：\(alertText)")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundColor(.white)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 7)
            .background(Color.red.opacity(0.9))
            .cornerRadius(10)
        }

        if let coach = vm.cameraCoachHint {
            Text(coach)
                .font(.system(size: 13, weight: .bold))
                .foregroundColor(.black)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 6)
                .background(Color.orange)
                .cornerRadius(10)
        }

        if let dlKind = vm.activeDownloadingVLM,
           case .downloading(let progress, let detail) = vm.vlmState(for: dlKind) {
            Button {
                vm.isShowingModelManager = true
            } label: {
                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 8) {
                        ProgressView().scaleEffect(0.8).tint(.cyan)
                        Text("\(dlKind.shortTitle) · \(Int(progress * 100))%")
                            .font(.system(size: 13, weight: .bold))
                            .foregroundColor(.white)
                        Spacer()
                        Text("点此管理").font(.system(size: 11, weight: .semibold)).foregroundColor(.cyan)
                    }
                    ProgressView(value: progress).tint(.cyan)
                    Text(detail).font(.system(size: 11, design: .monospaced)).foregroundColor(.white.opacity(0.85))
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color.black.opacity(0.88))
                .cornerRadius(12)
            }
        }
    }

    // MARK: - 标题与状态文案

    private var statusDotColor: Color {
        if vm.isSceneMappingEnabled { return .teal }
        if vm.isOutdoorCruiseEnabled { return .green }
        if vm.activeSearchTarget != nil { return .orange }
        if vm.isSceneChangeNarrationEnabled { return .mint }
        if vm.isDualCascadeActive { return .cyan }
        return .yellow
    }

    private var headerTitle: String {
        if vm.isSceneMappingEnabled {
            return "📝 空间文字建图（已记 \(vm.captionCards.count) 视角）"
        }
        if vm.isOutdoorCruiseEnabled {
            return "🚶 实时安全巡航（1.8s事件 · 来车/坑沟守护）"
        }
        if let target = vm.activeSearchTarget {
            return vm.guidedAnchorObject != nil ? "🧭 空间文字直导：\(target)" : "🔍 静默寻物：\(target)"
        }
        if vm.isDualCascadeActive {
            return "⚡ 双模型级联（0.8B+2B）· 安静待命"
        }
        let state = vm.vlmState(for: vm.selectedQAModel)
        return "🧠 \(vm.selectedQAModel.shortTitle) · \(state.shortBadge)"
    }

    private var statusSubtitle: String {
        let l = vm.zoneDepth.leftMeters.map { String(format: "%.1fm", $0) } ?? "--"
        let c = vm.zoneDepth.centerMeters.map { String(format: "%.1fm", $0) } ?? "--"
        let r = vm.zoneDepth.rightMeters.map { String(format: "%.1fm", $0) } ?? "--"
        if vm.activeSearchTarget != nil && vm.lastInferenceMs > 0 {
            let fpsStr = String(format: "%.2fFPS", vm.rollingFPS)
            let dim = vm.lastInputDimsText.isEmpty ? "" : "(\(vm.lastInputDimsText))"
            return "\(vm.lastDynamicResTag)\(dim) · \(vm.lastInferenceMs)ms · \(fpsStr) · 中\(c)"
        }
        let modeText = (vm.activeSearchTarget != nil || vm.isSceneMappingEnabled)
            ? vm.lastDynamicResTag
            : "\(vm.searchResPreset.shortTitle) · \(vm.rememberedAnchors.count)锚"
        return "\(modeText) · 左\(l)|中\(c)|右\(r)"
    }

    // MARK: - 底部高频居家快捷按钮 + 紧凑停止键 + 紧凑语音按钮（放大雷达也绝不遮挡！）

    private var bottomControlPanel: some View {
        VStack(spacing: 6) {
            VStack(alignment: .leading, spacing: 3) {
                if !vm.liveTranscript.isEmpty {
                    Text(vm.liveTranscript)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(.yellow)
                        .lineLimit(1)
                }

                Text(vm.assistantMessage)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundColor(.white)
                    .lineLimit(2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 9)
            .padding(.vertical, 7)
            .background(Color.black.opacity(0.78))
            .cornerRadius(11)

            // 物理彻底分离的三大主功能入口：左=连续实时巡航（1.8秒事件+来车/坑沟），中=单次看前方，右=精细识物/读字
            HStack(spacing: 5) {
                Button {
                    vm.toggleOutdoorCruise()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: vm.isOutdoorCruiseEnabled ? "stop.fill" : "figure.walk")
                            .font(.system(size: 12, weight: .bold))
                        Text(vm.isOutdoorCruiseEnabled ? "⏹ 巡航中" : "🚶 实时巡航")
                            .font(.system(size: 11, weight: .bold))
                            .lineLimit(1)
                    }
                    .foregroundColor(vm.isOutdoorCruiseEnabled ? .black : .white)
                    .frame(maxWidth: .infinity)
                    .frame(height: 36)
                    .background(vm.isOutdoorCruiseEnabled ? Color.green : Color.orange.opacity(0.92))
                    .cornerRadius(10)
                }
                .accessibilityLabel(vm.isOutdoorCruiseEnabled ? "关闭室外与楼道实时巡航" : "开启室外与楼道实时巡航")
                .accessibilityHint("每1.8秒自动静默监测路障、来车、坑沟、门牌与电梯指引牌，无事静音")

                Button {
                    vm.runPanoramicGuide()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "safari.fill")
                            .font(.system(size: 12, weight: .bold))
                        Text("🧭 单次看前方")
                            .font(.system(size: 11, weight: .bold))
                            .lineLimit(1)
                    }
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .frame(height: 36)
                    .background(Color.purple.opacity(0.92))
                    .cornerRadius(10)
                }
                .accessibilityLabel("单次看前方全景导览")
                .accessibilityHint("手动触发一次当前画面全景描述，与连续巡航完全分开")

                Button {
                    vm.runCloseUpDetailInspect()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "sparkle.magnifyingglass")
                            .font(.system(size: 12, weight: .bold))
                        Text("🔍 精细识物")
                            .font(.system(size: 11, weight: .bold))
                            .lineLimit(1)
                    }
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .frame(height: 36)
                    .background(Color.teal.opacity(0.92))
                    .cornerRadius(10)
                }
                .accessibilityLabel("精细识物与读文字")
                .accessibilityHint("调用强模型精准区分遥控器、剃须刀、水杯细节，并高清读取包装和药盒文字")
            }

            // 视障居家与户外高频一键寻物条（OWL-v2 4.5 FPS 高速找物）
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 5) {
                    quickChip(title: "找鞋子", icon: "shoeprints.fill", color: .orange) {
                        vm.startSearch(targetChinese: "鞋子")
                    }
                    quickChip(title: "找遥控器", icon: "av.remote.fill", color: .pink) {
                        vm.startSearch(targetChinese: "遥控器")
                    }
                    quickChip(title: "找剃须刀", icon: "wand.and.rays", color: .cyan) {
                        vm.startSearch(targetChinese: "剃须刀")
                    }
                    quickChip(title: "找水杯", icon: "cup.and.saucer.fill", color: .green) {
                        vm.startSearch(targetChinese: "水杯")
                    }
                    quickChip(title: "找开关", icon: "lightswitch.on", color: .yellow) {
                        vm.startSearch(targetChinese: "灯开关")
                    }
                    quickChip(title: "找插座", icon: "poweroutlet.type.b.fill", color: .indigo) {
                        vm.startSearch(targetChinese: "插座")
                    }
                    quickChip(title: "找垃圾桶", icon: "trash.fill", color: .orange) {
                        vm.startSearch(targetChinese: "垃圾桶")
                    }
                    quickChip(title: "找红绿灯", icon: "trafficlight", color: .red) {
                        vm.startSearch(targetChinese: "红绿灯")
                    }
                    quickChip(title: "找斑马线", icon: "road.lanes", color: .blue) {
                        vm.startSearch(targetChinese: "斑马线")
                    }
                    quickChip(title: "找电梯", icon: "arrow.up.arrow.down.square.fill", color: .mint) {
                        vm.startSearch(targetChinese: "电梯")
                    }
                    quickChip(title: "找冰箱", icon: "refrigerator.fill", color: .mint) {
                        vm.startSearch(targetChinese: "冰箱")
                    }
                    quickChip(title: "刚有剪刀?", icon: "clock.arrow.circlepath", color: .brown) {
                        vm.recallMemory(targetChinese: "剪刀")
                    }
                }
            }

            HStack(spacing: 6) {
                if vm.activeSearchTarget != nil || vm.isOutdoorCruiseEnabled || vm.isSceneChangeNarrationEnabled || vm.isSceneMappingEnabled {
                    Button {
                        if vm.isSceneMappingEnabled {
                            vm.toggleSceneMapping()
                        } else {
                            vm.stopAll()
                        }
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "stop.circle.fill")
                                .font(.system(size: 14, weight: .bold))
                            Text(
                                vm.isSceneMappingEnabled
                                    ? "完成建图(\(vm.voxelNodes.count)格)"
                                    : (vm.isOutdoorCruiseEnabled ? "停巡航" : (vm.activeSearchTarget != nil ? "停找「\(vm.activeSearchTarget!)」" : "停播报"))
                            )
                                .font(.system(size: 13, weight: .bold))
                                .lineLimit(1)
                        }
                        .foregroundColor(.white)
                        .padding(.horizontal, 12)
                        .frame(height: 38)
                        .background(vm.isSceneMappingEnabled ? Color.teal : Color.red)
                        .cornerRadius(11)
                    }
                    .accessibilityLabel("停止当前任务")
                }

                Button {
                    vm.toggleVoiceListening()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: vm.isListening ? "waveform.circle.fill" : "mic.fill")
                            .font(.system(size: 15, weight: .bold))
                        Text(vm.isListening ? "正在听你说..." : "说话（找xx · 记录问题 · 不是这个 · 停）")
                            .font(.system(size: 12, weight: .bold))
                            .lineLimit(1)
                    }
                    .foregroundColor(.black)
                    .frame(maxWidth: .infinity)
                    .frame(height: 38)
                    .background(vm.isListening ? Color.yellow : Color.green)
                    .cornerRadius(11)
                }
                .accessibilityLabel(vm.isListening ? "正在聆听语音指令" : "语音提问按钮")
            }
        }
    }

    /// Phase 2 盲人纯净无障碍固定 4 键主操作区（严格稳定位置构建肌肉记忆，零调试杂音，原生 VoiceOver 友好）
    private var blindPureControlPanel: some View {
        VStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 4) {
                if !vm.liveTranscript.isEmpty {
                    Text(vm.liveTranscript)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundColor(.yellow)
                        .lineLimit(2)
                }
                Text(vm.assistantMessage)
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundColor(.white)
                    .lineLimit(3)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
            .background(Color.black.opacity(0.84))
            .cornerRadius(14)
            .accessibilityElement(children: .combine)
            .accessibilityLabel("当前播报状态：\(vm.assistantMessage)")

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    quickChip(title: "找鞋子", icon: "shoeprints.fill", color: .orange) { vm.startSearch(targetChinese: "鞋子") }
                    quickChip(title: "找水杯", icon: "cup.and.saucer.fill", color: .green) { vm.startSearch(targetChinese: "水杯") }
                    quickChip(title: "找开关", icon: "lightswitch.on", color: .yellow) { vm.startSearch(targetChinese: "灯开关") }
                    quickChip(title: "找插座", icon: "poweroutlet.type.b.fill", color: .indigo) { vm.startSearch(targetChinese: "插座") }
                    quickChip(title: "找垃圾桶", icon: "trash.fill", color: .brown) { vm.startSearch(targetChinese: "垃圾桶") }
                    quickChip(title: "找遥控器", icon: "av.remote.fill", color: .pink) { vm.startSearch(targetChinese: "遥控器") }
                }
            }

            HStack(spacing: 8) {
                Button {
                    vm.toggleOutdoorCruise()
                } label: {
                    VStack(spacing: 4) {
                        Image(systemName: vm.isOutdoorCruiseEnabled ? "stop.fill" : "figure.walk").font(.system(size: 19, weight: .bold))
                        Text(vm.isOutdoorCruiseEnabled ? "停止巡航" : "实时巡航").font(.system(size: 13, weight: .bold))
                    }
                    .foregroundColor(vm.isOutdoorCruiseEnabled ? .black : .white)
                    .frame(maxWidth: .infinity, minHeight: 62)
                    .background(vm.isOutdoorCruiseEnabled ? Color.green : Color.orange.opacity(0.92))
                    .cornerRadius(14)
                }
                .accessibilityLabel(vm.isOutdoorCruiseEnabled ? "停止实时安全巡航" : "开启室外与楼道实时安全巡航")
                .accessibilityHint("每1.8秒静默扫描障碍、来车、坑沟、门牌与电梯指引，无事静音")

                Button {
                    vm.runPanoramicGuide()
                } label: {
                    VStack(spacing: 4) {
                        Image(systemName: "safari.fill").font(.system(size: 19, weight: .bold))
                        Text("单次看前方").font(.system(size: 13, weight: .bold))
                    }
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity, minHeight: 62)
                    .background(Color.purple.opacity(0.92))
                    .cornerRadius(14)
                }
                .accessibilityLabel("单次看前方")
                .accessibilityHint("单点触发一次完整画面描述，与连续巡航分开")

                Button {
                    vm.runCloseUpDetailInspect()
                } label: {
                    VStack(spacing: 4) {
                        Image(systemName: "sparkle.magnifyingglass").font(.system(size: 19, weight: .bold))
                        Text("精细识物").font(.system(size: 13, weight: .bold))
                    }
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity, minHeight: 62)
                    .background(Color.teal.opacity(0.92))
                    .cornerRadius(14)
                }
                .accessibilityLabel("精细识物与读文字")
                .accessibilityHint("用强模型精细区分空调电视遥控器、剃须刀、水杯，并高清读取药盒包装文字")
            }

            HStack(spacing: 10) {
                Button {
                    vm.toggleVoiceListening()
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: vm.isListening ? "waveform.circle.fill" : "mic.fill")
                            .font(.system(size: 20, weight: .bold))
                        Text(vm.isListening ? "正在听你说..." : "语音找物")
                            .font(.system(size: 16, weight: .bold))
                    }
                    .foregroundColor(.black)
                    .frame(maxWidth: .infinity, minHeight: 60)
                    .background(vm.isListening ? Color.yellow : Color.green)
                    .cornerRadius(14)
                }
                .accessibilityLabel(vm.isListening ? "正在聆听，轻点结束说话" : "语音找物")
                .accessibilityHint("也可随时双指双击屏幕开始或停止")

                Button {
                    vm.stopAll()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "stop.circle.fill")
                            .font(.system(size: 20, weight: .bold))
                        Text("停止")
                            .font(.system(size: 16, weight: .bold))
                    }
                    .foregroundColor(.white)
                    .frame(width: 112, height: 60)
                    .background(Color.red.opacity(0.92))
                    .cornerRadius(14)
                }
                .accessibilityLabel("停止播报与寻物")
                .accessibilityHint("也可双指画 Z 字立即停止")
            }
        }
    }

    private func quickChip(title: String, icon: String, color: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: icon)
                    .font(.system(size: 10, weight: .semibold))
                Text(title)
                    .font(.system(size: 11, weight: .semibold))
            }
            .foregroundColor(.white)
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .background(color.opacity(0.85))
            .cornerRadius(8)
        }
    }
}
