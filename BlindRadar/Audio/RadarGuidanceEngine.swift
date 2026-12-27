import Foundation
import AVFoundation
import CoreHaptics
import CoreMotion
import UIKit

/// 3D 空间音频（听声辨位）+ 三种语义触觉震动引导引擎
/// 1. 3D 空间音效（AVAudioEnvironmentNode）：戴蓝牙耳机/AirPods 时，雷达嘀嘀声直接从目标所在的真实三维方位传过来！
/// 2. 语义化震动（CoreHaptics）：
///    - 清脆双震 + 上扬双音 = 首次锁定目标（停下转身！）
///    - 节奏渐快轻震 + 高频嘀嘀 = 正在靠近目标（倒车雷达）
///    - 低沉长震（180ms）+ 低频嗡鸣 = LiDAR 上半身防撞护盾警告（前方 0.75m 内有悬空障碍物/柜门/桌角！）
final class RadarGuidanceEngine {

    private let audioEngine = AVAudioEngine()
    private let environmentNode = AVAudioEnvironmentNode()
    private let playerNode = AVAudioPlayerNode()
    private let sampleRate: Double = 44100.0
    private var monoFormat: AVAudioFormat!
    private var isEngineStarted = false

    private var hapticEngine: CHHapticEngine?
    private let fallbackImpact = UIImpactFeedbackGenerator(style: .medium)
    private let warningImpact = UIImpactFeedbackGenerator(style: .heavy)

    private var lastPingTime: Date = .distantPast
    private var lastBeaconTime: Date = .distantPast
    private var lastCollisionWarningTime: Date = .distantPast
    private var wasLocked: Bool = false

    /// Phase 2: AirPods (Pro / Max / 3 / 4) 实时头部追踪，让 3D 听声辨位声场在转头时锁死物理方向！
    private let headphoneMotion = CMHeadphoneMotionManager()
    private let motionQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "com.jack.blindradar.headphoneMotion"
        q.maxConcurrentOperationCount = 1
        return q
    }()
    private var headBaselineYawRad: Double?
    private(set) var isHeadTrackingActive: Bool = false

    /// 全局方位播报习惯（true = 盲人认知负担最低的“时钟方位 1~12点”，false = 精准角度度数）
    static var useClockFaceGuidance: Bool = true

    var isEnabled: Bool = true

    init() {
        monoFormat = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)

        // 构建 3D 空间音频管线：playerNode (mono) -> environmentNode (3D HRTF) -> mainMixerNode
        environmentNode.listenerPosition = AVAudio3DPoint(x: 0, y: 0, z: 0)
        environmentNode.listenerAngularOrientation = AVAudio3DAngularOrientation(yaw: 0, pitch: 0, roll: 0)
        environmentNode.distanceAttenuationParameters.referenceDistance = 0.5
        environmentNode.distanceAttenuationParameters.maximumDistance = 6.0

        playerNode.renderingAlgorithm = .HRTFHQ
        playerNode.sourceMode = .spatializeIfMono

        audioEngine.attach(playerNode)
        audioEngine.attach(environmentNode)
        audioEngine.connect(playerNode, to: environmentNode, format: monoFormat)
        audioEngine.connect(environmentNode, to: audioEngine.mainMixerNode, format: nil)

        setupHaptics()
    }

    func start() {
        guard !isEngineStarted else { return }
        do {
            try audioEngine.start()
            playerNode.play()
            isEngineStarted = true
        } catch {
            print("[RadarGuidance] 3D 音频引擎启动失败: \(error.localizedDescription)")
        }
        startHeadphoneTrackingIfAvailable()
    }

    func stop() {
        wasLocked = false
        stopHeadphoneTracking()
        if isEngineStarted {
            playerNode.stop()
            audioEngine.stop()
            isEngineStarted = false
        }
    }

    private func startHeadphoneTrackingIfAvailable() {
        guard headphoneMotion.isDeviceMotionAvailable, !headphoneMotion.isDeviceMotionActive else { return }
        headBaselineYawRad = nil
        headphoneMotion.startDeviceMotionUpdates(to: motionQueue) { [weak self] motion, _ in
            guard let self = self, let m = motion else { return }
            let yawRad = m.attitude.yaw
            if self.headBaselineYawRad == nil {
                self.headBaselineYawRad = yawRad
            }
            let relYawDeg = Float((yawRad - (self.headBaselineYawRad ?? yawRad)) * 180.0 / .pi)
            let pitchDeg = Float(m.attitude.pitch * 180.0 / .pi)
            let rollDeg = Float(m.attitude.roll * 180.0 / .pi)
            self.environmentNode.listenerAngularOrientation = AVAudio3DAngularOrientation(
                yaw: relYawDeg,
                pitch: max(-45, min(45, pitchDeg)),
                roll: max(-30, min(30, rollDeg))
            )
            self.isHeadTrackingActive = true
        }
    }

    private func stopHeadphoneTracking() {
        if headphoneMotion.isDeviceMotionActive {
            headphoneMotion.stopDeviceMotionUpdates()
        }
        headBaselineYawRad = nil
        isHeadTrackingActive = false
        environmentNode.listenerAngularOrientation = AVAudio3DAngularOrientation(yaw: 0, pitch: 0, roll: 0)
    }

    /// 每次切换寻物或重新对准时，重置耳机相对朝向零点，保持与手机朝向一致
    func recenterHeadTracking() {
        headBaselineYawRad = nil
    }

    /// Phase 2 (Soundscape / Making Objects Speak 3D 空间信标)：
    /// 目标尚未进入镜头但已知其 3D 方位时，发射柔和的 3D 方向信标音（AirPods A2DP 立体声下直接从真实方位传出！）：
    /// - 偏离 > 18°：低疲劳单脉冲从目标真实左右/后方响起，引导自然转身；
    /// - 对准正前方（<= 18°）：清脆上扬和声双音，一听就知道“脸朝对了”！
    func update3DDirectionBeacon(relativeYawDeg: Float, relativePitchDeg: Float, distanceMeters: Float) {
        guard isEnabled else { return }
        let now = Date()
        let absYaw = abs(relativeYawDeg)
        let isAligned = absYaw <= 18.0
        let interval: TimeInterval = isAligned ? 0.85 : 1.15
        guard now.timeIntervalSince(lastBeaconTime) >= interval else { return }
        lastBeaconTime = now

        if !isEngineStarted { start() }
        let yawRad = relativeYawDeg * (.pi / 180.0)
        let pitchRad = max(-45, min(45, relativePitchDeg)) * (.pi / 180.0)
        let r = max(0.6, min(4.0, distanceMeters))
        let x = sin(yawRad) * cos(pitchRad) * r
        let y = sin(pitchRad) * r
        let z = -cos(yawRad) * cos(pitchRad) * r
        playerNode.position = AVAudio3DPoint(x: x, y: y, z: z)

        if isAligned {
            playTone(frequency: 784.0, duration: 0.045, volume: 0.24)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.055) { [weak self] in
                self?.playTone(frequency: 1046.5, duration: 0.055, volume: 0.26)
            }
        } else {
            let freq = absYaw >= 120 ? 392.0 : 523.25
            playTone(frequency: freq, duration: 0.05, volume: 0.22)
        }
    }

    // MARK: - Phase 2: 盲人低认知负荷时钟方位格式化（1~12点）与精准角度双模式

    /// 将水平偏转角（正=右，负=左，0=正前）转为盲人最直觉的时钟方位（如“2点钟方向”）
    static func clockFaceLabel(for yawDeg: Float) -> String {
        // 归一化到 [-180, 180]
        var a = yawDeg.truncatingRemainder(dividingBy: 360.0)
        if a > 180 { a -= 360 }
        if a < -180 { a += 360 }

        // 每 30° 对应 1 个钟点，0°=12点，+30°=1点，+90°=3点，±180°=6点，-90°=9点
        let normalized = a < 0 ? (a + 360.0) : a
        let hour = (Int((normalized / 30.0).rounded()) % 12)
        switch hour {
        case 0: return "12点钟正前方"
        case 3: return "3点钟正右方"
        case 6: return "6点钟正后方"
        case 9: return "9点钟正左方"
        default: return "\(hour)点钟方向"
        }
    }

    /// 统一生成水平转向提示（默认时钟方位，可切换精准角度）
    static func formatHorizontalTurn(
        yawDeg: Float,
        useClockFace: Bool = useClockFaceGuidance,
        inPlace: Bool = false
    ) -> String {
        let absYaw = abs(yawDeg)
        if absYaw <= 18 {
            return inPlace ? "方向已对准" : "已在正前方"
        }
        if useClockFace {
            let clock = clockFaceLabel(for: yawDeg)
            if absYaw >= 160 {
                return inPlace ? "在\(clock)，请原地向后转" : "在\(clock)，请向后转"
            }
            let side = yawDeg > 0 ? "向右转" : "向左转"
            return inPlace ? "在\(clock)，请原地\(side)" : "在\(clock)，请\(side)"
        } else {
            let rounded = max(10, Int((absYaw / 5.0).rounded()) * 5)
            if absYaw >= 160 {
                return inPlace ? "请原地向后转180度对准" : "请向后转180度"
            }
            let dir = yawDeg > 0 ? "向右转" : "向左转"
            return inPlace ? "请原地\(dir)\(rounded)度对准" : "请\(dir)\(rounded)度"
        }
    }

    func resetLockState() {
        wasLocked = false
    }

    /// 锁定目标后的【触觉微调震动引导 + 3D 方位微音】：
    /// - 首次锁定：清脆双震 + “叮-咚”提醒停下
    /// - 镜头偏离中心：柔和慢震（引导手腕微调）
    /// - 对准镜头正中：清脆高频脉冲震动，距离越近节奏越紧凑，盲人不用听废话、靠手感就能对准并靠近！
    func updateLockedHapticAim(normalizedCenterX: CGFloat, normalizedCenterY: CGFloat, distanceMeters: Float?) {
        let now = Date()

        if !wasLocked {
            wasLocked = true
            lastPingTime = now
            if isEnabled { playLockChime() }
            triggerDoubleLockHaptic()
            return
        }

        let offset = min(1.0, abs(normalizedCenterX - 0.5) * 2.0) // 0 = 正中, 1 = 边缘
        let isCentered = (offset <= 0.34) // 画面中间 34% 舒适区 = 已对准
        let dist = Double(distanceMeters ?? 1.2)
        let closeness = max(0.0, min(1.0, (2.2 - dist) / 1.9))

        // 对准正中时节奏更清晰、越近越快（0.55s → 0.18s）；偏边时慢震（0.65s）提示微调
        let interval = isCentered ? (0.55 - closeness * 0.37) : 0.65
        guard now.timeIntervalSince(lastPingTime) >= interval else { return }
        lastPingTime = now

        if isCentered {
            triggerTransientHaptic(
                intensity: Float(0.55 + closeness * 0.45),
                sharpness: 0.90
            )
        } else {
            triggerTransientHaptic(
                intensity: 0.35,
                sharpness: 0.25
            )
        }

        if isEnabled {
            if !isEngineStarted { start() }
            let spatialX = Float((normalizedCenterX - 0.5) * 2.4)
            let spatialY = Float((0.5 - normalizedCenterY) * 1.0)
            let spatialZ = -Float(max(0.25, min(3.0, distanceMeters ?? 1.0)))
            playerNode.position = AVAudio3DPoint(x: spatialX, y: spatialY, z: spatialZ)
            let freq = isCentered ? (820.0 + closeness * 240.0) : 500.0
            playTone(frequency: freq, duration: 0.04, volume: isCentered ? 0.30 : 0.16)
        }
    }

    /// LiDAR 上半身防撞护盾警告：低沉 240Hz 警告音 + 180ms 沉重长震
    func triggerCollisionWarning() {
        let now = Date()
        guard now.timeIntervalSince(lastCollisionWarningTime) >= 1.1 else { return }
        lastCollisionWarningTime = now

        if isEnabled {
            if !isEngineStarted { start() }
            playerNode.position = AVAudio3DPoint(x: 0, y: 0, z: -0.4)
            playTone(frequency: 240.0, duration: 0.16, volume: 0.42)
        }
        triggerHeavyCollisionHaptic()
    }

    /// 首次锁定目标的清脆“叮-咚”上扬提示音
    func playLockChime() {
        if !isEngineStarted { start() }
        playTone(frequency: 880, duration: 0.055, volume: 0.50)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.065) { [weak self] in
            self?.playTone(frequency: 1320, duration: 0.075, volume: 0.54)
        }
    }

    /// “开始聆听”提示音
    func playListenCue() {
        if !isEngineStarted { start() }
        playerNode.position = AVAudio3DPoint(x: 0, y: 0, z: -0.6)
        playTone(frequency: 660, duration: 0.06, volume: 0.36)
        triggerTransientHaptic(intensity: 0.6, sharpness: 0.5)
    }

    /// 切换模式/手势确认轻音
    func playSwitchCue() {
        if !isEngineStarted { start() }
        playerNode.position = AVAudio3DPoint(x: 0, y: 0, z: -0.6)
        playTone(frequency: 740, duration: 0.045, volume: 0.30)
        triggerTransientHaptic(intensity: 0.5, sharpness: 0.8)
    }

    // MARK: - 实时正弦波合成

    private func playTone(frequency: Double, duration: Double, volume: Float) {
        guard isEngineStarted else { return }
        let frameCount = AVAudioFrameCount(sampleRate * duration)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: frameCount) else { return }
        buffer.frameLength = frameCount

        guard let samples = buffer.floatChannelData?[0] else { return }
        let twoPi = 2.0 * Double.pi
        let fadeSamples = max(1, Int(sampleRate * 0.006))

        for i in 0..<Int(frameCount) {
            let phase = twoPi * frequency * Double(i) / sampleRate
            var envelope: Float = 1.0
            if i < fadeSamples {
                envelope = Float(i) / Float(fadeSamples)
            } else if i > Int(frameCount) - fadeSamples {
                envelope = Float(Int(frameCount) - i) / Float(fadeSamples)
            }
            samples[i] = Float(sin(phase)) * volume * envelope
        }

        playerNode.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
    }

    // MARK: - CoreHaptics 语义化震动设计

    private func setupHaptics() {
        guard CHHapticEngine.capabilitiesForHardware().supportsHaptics else { return }
        do {
            hapticEngine = try CHHapticEngine()
            hapticEngine?.resetHandler = { [weak self] in
                try? self?.hapticEngine?.start()
            }
            try hapticEngine?.start()
        } catch {
            hapticEngine = nil
        }
    }

    private func triggerTransientHaptic(intensity: Float, sharpness: Float) {
        guard let engine = hapticEngine else {
            DispatchQueue.main.async { [weak self] in
                self?.fallbackImpact.impactOccurred(intensity: CGFloat(intensity))
            }
            return
        }
        let event = CHHapticEvent(
            eventType: .hapticTransient,
            parameters: [
                CHHapticEventParameter(parameterID: .hapticIntensity, value: intensity),
                CHHapticEventParameter(parameterID: .hapticSharpness, value: sharpness)
            ],
            relativeTime: 0
        )
        playHapticEvents([event], on: engine)
    }

    /// 锁定目标：清脆短双震
    private func triggerDoubleLockHaptic() {
        guard let engine = hapticEngine else {
            DispatchQueue.main.async { [weak self] in
                self?.warningImpact.impactOccurred(intensity: 1.0)
            }
            return
        }
        let e1 = CHHapticEvent(
            eventType: .hapticTransient,
            parameters: [
                CHHapticEventParameter(parameterID: .hapticIntensity, value: 1.0),
                CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.95)
            ],
            relativeTime: 0
        )
        let e2 = CHHapticEvent(
            eventType: .hapticTransient,
            parameters: [
                CHHapticEventParameter(parameterID: .hapticIntensity, value: 1.0),
                CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.95)
            ],
            relativeTime: 0.08
        )
        playHapticEvents([e1, e2], on: engine)
    }

    /// 防撞护盾警告：低沉 180ms 持续震动
    private func triggerHeavyCollisionHaptic() {
        guard let engine = hapticEngine else {
            DispatchQueue.main.async { [weak self] in
                self?.warningImpact.impactOccurred(intensity: 1.0)
            }
            return
        }
        let heavy = CHHapticEvent(
            eventType: .hapticContinuous,
            parameters: [
                CHHapticEventParameter(parameterID: .hapticIntensity, value: 1.0),
                CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.15)
            ],
            relativeTime: 0,
            duration: 0.18
        )
        playHapticEvents([heavy], on: engine)
    }

    private func playHapticEvents(_ events: [CHHapticEvent], on engine: CHHapticEngine) {
        do {
            let pattern = try CHHapticPattern(events: events, parameters: [])
            let player = try engine.makePlayer(with: pattern)
            try player.start(atTime: 0)
        } catch {
            try? engine.start()
        }
    }
}
