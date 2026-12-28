import SwiftUI

/// 纯端侧视觉大模型管理与盲人安全设置面板（零 YOLO）
struct ModelManagerSheet: View {
    @ObservedObject var vm: BlindRadarViewModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            List {
                // 1. 本地多模态视觉大模型独立管理卡片
                Section(header: Text("本地视觉大模型（同一时间只下 1 个，下完永久离线）")) {
                    ForEach(SceneQAModelKind.allCases) { qaKind in
                        vlmModelCard(for: qaKind)
                    }

                    Toggle("使用备用镜像（默认关闭，官方源最稳）", isOn: $vm.useChinaMirror)
                        .font(.subheadline)
                }

                // 2. Phase 2 真实盲人无障碍与空间听觉设置
                Section(header: Text("盲人无障碍与 3D 空间听觉（Phase 2）"), footer: Text("提示：可在 iPhone「设置 → 操作按钮 → 快捷指令」绑定“盲人雷达：开始说话”，实现息屏侧边键一键盲操；开启旁白(VoiceOver)时支持双指双击魔术手势与双指画 Z 急停，戴 AirPods 默认保持高清立体声 A2DP 3D 听声辨位。")) {
                    Toggle("时钟方位引导（如“2点钟方向”，关闭切精准度数）", isOn: $vm.useClockFaceGuidance)
                        .font(.subheadline)
                    Toggle("开发者调试模式（关闭即进入极简固定4键盲人纯净界面）", isOn: $vm.isDebugModeEnabled)
                        .font(.subheadline)
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("播报语速（非旁白模式）")
                                .font(.subheadline)
                            Spacer()
                            Text(String(format: "%.2fx", vm.speechRate / 0.50))
                                .font(.caption.monospaced())
                                .foregroundColor(.secondary)
                        }
                        Slider(value: $vm.speechRate, in: 0.42...0.65, step: 0.02)
                    }
                    Toggle("口袋模式用蓝牙耳机麦（说话时会临时切单声道）", isOn: $vm.preferBluetoothMic)
                        .font(.subheadline)
                }

                // 3. 盲人安全守护与硬件辅助
                Section(header: Text("盲人安全守护与硬件控制")) {
                    Toggle("实体音量键盲操（关闭即可正常调音量）", isOn: $vm.isVolumeKeyBlindControlEnabled)
                        .font(.subheadline)
                    Toggle("LiDAR 防撞/来车TTC/坑沟跌落/防碰头守护", isOn: $vm.isCollisionShieldEnabled)
                        .font(.subheadline)
                    Toggle("暗光自动微亮补光灯（防黑屋看不清）", isOn: $vm.isAutoTorchEnabled)
                        .font(.subheadline)
                }

                // 4. 室外实测数据留存 & Cloudflare 向量同步
                Section(header: Text("实测存图策略 & Cloudflare 特征同步"), footer: Text("测试模式全量留存所有巡航帧与语音报错图（上限 1.5GB 熔断）；关闭后自动切回日常模式，仅滚动保留最近 10 分钟图片，绝不占盲人手机硬盘。")) {
                    Toggle("🧪 测试全量存图（关=日常10分钟自动清理）", isOn: $vm.isTestRetentionMode)
                        .font(.subheadline)
                    HStack {
                        Text("已录语音实测反馈")
                            .font(.subheadline)
                        Spacer()
                        Text("\(vm.fieldFeedbackCount) 条")
                            .font(.caption.monospaced())
                            .foregroundColor(.secondary)
                    }
                    HStack {
                        Text("待同步 512 维纠错向量")
                            .font(.subheadline)
                        Spacer()
                        Text("\(vm.cloudQueuedVectors) 条")
                            .font(.caption.monospaced())
                            .foregroundColor(.secondary)
                    }
                }
            }
            .navigationTitle("视觉大模型与安全设置")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("完成") { dismiss() }
                }
            }
            .onAppear {
                vm.refreshVLMCacheStatus()
            }
        }
    }

    // MARK: - 独立清晰的 VLM 模型卡片

    @ViewBuilder
    private func vlmModelCard(for kind: SceneQAModelKind) -> some View {
        let state = vm.vlmState(for: kind)
        let isSelected = (vm.selectedQAModel == kind)
        let anotherDownloading = (vm.activeDownloadingVLM != nil && vm.activeDownloadingVLM != kind)

        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(kind.displayName)
                        .font(.system(size: 16, weight: .bold))
                        .foregroundColor(.primary)
                    Text(kind.sizeHint)
                        .font(.caption)
                        .foregroundColor(.secondary)
                }
                Spacer()
                statusPill(text: state.shortBadge, color: pillColor(for: state))
            }

            switch state {
            case .downloading(let progress, let detail):
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        ProgressView()
                            .scaleEffect(0.85)
                        Text(detail)
                            .font(.system(size: 13, weight: .medium, design: .monospaced))
                            .foregroundColor(.blue)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    ProgressView(value: progress)
                        .tint(.blue)
                }

            case .loadingIntoMemory:
                HStack(spacing: 8) {
                    ProgressView()
                        .scaleEffect(0.85)
                    Text("模型已下载完成，正在加载到 A19 Pro 内存...")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundColor(.orange)
                }

            case .failed(let err):
                Text("错误详情：\(err)")
                    .font(.system(size: 12))
                    .foregroundColor(.red)
                    .fixedSize(horizontal: false, vertical: true)

            case .ready:
                Text(isSelected ? "✅ 当前正在使用此模型（100% 离线运行）" : "已加载就绪，点击可切回使用")
                    .font(.system(size: 13))
                    .foregroundColor(.green)

            case .cachedOnDisk(let mb):
                Text("手机本地已缓存约 \(mb) MB，点击即可秒加载离线运行")
                    .font(.system(size: 13))
                    .foregroundColor(.teal)

            case .notDownloaded:
                Text("未下载，点击下方按钮开始下载（建议连 Wi-Fi）")
                    .font(.system(size: 13))
                    .foregroundColor(.secondary)

            case .sdkNotInstalled:
                Text("缺少 mlx-swift-lm 依赖包")
                    .font(.system(size: 13))
                    .foregroundColor(.red)
            }

            HStack(spacing: 10) {
                switch state {
                case .downloading:
                    Button(role: .destructive) {
                        vm.cancelVLMDownload()
                    } label: {
                        Label("取消下载", systemImage: "xmark.circle.fill")
                            .font(.system(size: 14, weight: .bold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)

                case .loadingIntoMemory:
                    Button {
                        vm.cancelVLMDownload()
                    } label: {
                        Text("取消加载")
                            .font(.system(size: 14, weight: .semibold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)

                case .ready:
                    if !isSelected {
                        Button {
                            vm.selectOrLoadVLM(kind)
                        } label: {
                            Label("切换到此模型", systemImage: "checkmark.circle.fill")
                                .font(.system(size: 14, weight: .bold))
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.green)
                    } else {
                        Label("当前使用中", systemImage: "checkmark.seal.fill")
                            .font(.system(size: 14, weight: .bold))
                            .foregroundColor(.green)
                    }
                    Button(role: .destructive) {
                        vm.clearVLMCache(kind)
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.bordered)

                case .cachedOnDisk:
                    Button {
                        vm.downloadAndLoadVLM(kind, keepPeer: true, makePrimary: true)
                    } label: {
                        Label("加载使用", systemImage: "bolt.fill")
                            .font(.system(size: 14, weight: .bold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.teal)
                    .disabled(anotherDownloading)

                    Button(role: .destructive) {
                        vm.clearVLMCache(kind)
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.bordered)

                case .notDownloaded, .failed:
                    Button {
                        vm.downloadAndLoadVLM(kind)
                    } label: {
                        Label(
                            anotherDownloading ? "请先等当前下载完成或取消" : (state == .notDownloaded ? "下载并加载" : "重试下载"),
                            systemImage: "arrow.down.circle.fill"
                        )
                        .font(.system(size: 14, weight: .bold))
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.blue)
                    .disabled(anotherDownloading)

                case .sdkNotInstalled:
                    EmptyView()
                }
            }
        }
        .padding(.vertical, 6)
    }

    private func pillColor(for state: VLMDownloadState) -> Color {
        switch state {
        case .ready: return .green
        case .cachedOnDisk: return .teal
        case .downloading: return .blue
        case .loadingIntoMemory: return .orange
        case .failed, .sdkNotInstalled: return .red
        case .notDownloaded: return .gray
        }
    }

    private func statusPill(text: String, color: Color) -> some View {
        Text(text)
            .font(.system(size: 11, weight: .bold))
            .foregroundColor(.white)
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(color)
            .cornerRadius(6)
    }
}
