import Foundation
import AVFoundation
import UIKit

/// 中文离线语音播报引擎（Phase 2 VoiceOver 原生共存版）：
/// 1. 自动感知 UIAccessibility.isVoiceOverRunning：开启旁白（VoiceOver）时自动改走原生 Accessibility Announcement，彻底消除“双声道叠音”！
/// 2. 支持用户自定义语速（盲人熟手通常偏好更快语速 0.52~0.62）与即时打断、防回声状态回调、防重复刷屏。
final class SpeechFeedbackEngine: NSObject, AVSpeechSynthesizerDelegate {
    private let synthesizer = AVSpeechSynthesizer()
    private(set) var isSpeaking: Bool = false
    var onSpeakingStateChanged: ((Bool) -> Void)?

    /// 语音播报速率（AVSpeechUtteranceRate，范围 0.42~0.65，默认 0.50）
    var speechRate: Float = 0.50

    private var lastSpokenText: String = ""
    private var lastSpokenTime: Date = .distantPast
    private var voObserver: NSObjectProtocol?
    private var voFallbackTimer: Timer?

    override init() {
        super.init()
        synthesizer.delegate = self
        voObserver = NotificationCenter.default.addObserver(
            forName: UIAccessibility.announcementDidFinishNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            guard let self = self else { return }
            self.voFallbackTimer?.invalidate()
            self.voFallbackTimer = nil
            if self.isSpeaking && UIAccessibility.isVoiceOverRunning {
                self.isSpeaking = false
                self.onSpeakingStateChanged?(false)
            }
        }
    }

    deinit {
        if let obs = voObserver {
            NotificationCenter.default.removeObserver(obs)
        }
        voFallbackTimer?.invalidate()
    }

    /// 播报中文语音（VoiceOver 开启时原生路由防双声道打架）
    /// - Parameters:
    ///   - text: 播报内容
    ///   - interrupt: true 时立刻打断当前播报（适合紧急提醒或新指令响应）
    ///   - minRepeatInterval: 相同内容的最短重复间隔，防止雷达播报刷屏
    func speak(_ text: String, interrupt: Bool = true, minRepeatInterval: TimeInterval = 0) {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }

        let now = Date()
        if minRepeatInterval > 0,
           clean == lastSpokenText,
           now.timeIntervalSince(lastSpokenTime) < minRepeatInterval {
            return
        }

        lastSpokenText = clean
        lastSpokenTime = now

        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }

            // Phase 2 核心无障碍修复：旁白（VoiceOver）开启时绝不与 AVSpeechSynthesizer 叠音！
            if UIAccessibility.isVoiceOverRunning {
                if self.synthesizer.isSpeaking {
                    self.synthesizer.stopSpeaking(at: .immediate)
                }
                self.isSpeaking = true
                self.onSpeakingStateChanged?(true)
                let attr = NSAttributedString(
                    string: clean,
                    attributes: [
                        .accessibilitySpeechQueueAnnouncement: !interrupt,
                        .accessibilitySpeechLanguage: "zh-CN"
                    ]
                )
                UIAccessibility.post(notification: .announcement, argument: attr)

                // 安全兜底：防止系统取消 announcement 通知未送达导致麦克风长时间静音
                self.voFallbackTimer?.invalidate()
                let estSec = max(1.2, min(7.0, Double(clean.count) * 0.14 + 0.8))
                self.voFallbackTimer = Timer.scheduledTimer(withTimeInterval: estSec, repeats: false) { [weak self] _ in
                    guard let self = self else { return }
                    if self.isSpeaking {
                        self.isSpeaking = false
                        self.onSpeakingStateChanged?(false)
                    }
                }
                return
            }

            if interrupt {
                // 无条件立即清空队列并截断当前播报（防止 iOS AVSpeechSynthesizer 刚入队但 isSpeaking 尚未变 true 时漏截断！）
                self.synthesizer.stopSpeaking(at: .immediate)
                self.isSpeaking = false
                self.onSpeakingStateChanged?(false)
            }

            let utterance = AVSpeechUtterance(string: clean)
            utterance.voice = AVSpeechSynthesisVoice(language: "zh-CN")
            utterance.rate = max(0.40, min(0.65, self.speechRate))
            utterance.pitchMultiplier = 1.0
            utterance.volume = 1.0
            self.synthesizer.speak(utterance)
        }
    }

    func stop() {
        // 同步清空播报状态，避免点击麦克风说“停止/取消”时被 isMutedForTTS 吞掉声音！
        isSpeaking = false
        onSpeakingStateChanged?(false)
        voFallbackTimer?.invalidate()
        voFallbackTimer = nil
        if Thread.isMainThread {
            synthesizer.stopSpeaking(at: .immediate)
        } else {
            DispatchQueue.main.async { [weak self] in
                self?.synthesizer.stopSpeaking(at: .immediate)
            }
        }
    }

    // MARK: - AVSpeechSynthesizerDelegate

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        isSpeaking = true
        onSpeakingStateChanged?(true)
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        isSpeaking = false
        onSpeakingStateChanged?(false)
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        isSpeaking = false
        onSpeakingStateChanged?(false)
    }
}
