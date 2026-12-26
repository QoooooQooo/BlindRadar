import Foundation
import AVFoundation
import CoreHaptics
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
    private var lastCollisionWarningTime: Date = .distantPast
    private var wasLocked: Bool = false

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
    }

    func stop() {
        wasLocked = false
        if isEngineStarted {
            playerNode.stop()
            audioEngine.stop()
            isEngineStarted = false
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
