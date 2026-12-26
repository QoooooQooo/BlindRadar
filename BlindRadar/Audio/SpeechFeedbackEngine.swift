import Foundation
import AVFoundation

/// 中文离线语音播报引擎（支持即时打断、防回声状态回调、防重复刷屏）
final class SpeechFeedbackEngine: NSObject, AVSpeechSynthesizerDelegate {
    private let synthesizer = AVSpeechSynthesizer()
    private(set) var isSpeaking: Bool = false
    var onSpeakingStateChanged: ((Bool) -> Void)?

    private var lastSpokenText: String = ""
    private var lastSpokenTime: Date = .distantPast

    override init() {
        super.init()
        synthesizer.delegate = self
    }

    /// 播报中文语音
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
            if interrupt && self.synthesizer.isSpeaking {
                self.synthesizer.stopSpeaking(at: .immediate)
            }

            let utterance = AVSpeechUtterance(string: clean)
            utterance.voice = AVSpeechSynthesisVoice(language: "zh-CN")
            // 沉稳清晰、不急躁的语速，让视障用户一听就懂方位与距离
            utterance.rate = 0.46
            utterance.pitchMultiplier = 1.0
            utterance.volume = 1.0
            self.synthesizer.speak(utterance)
        }
    }

    func stop() {
        // 同步清空播报状态，避免点击麦克风说“停止/取消”时被 isMutedForTTS 吞掉声音！
        isSpeaking = false
        onSpeakingStateChanged?(false)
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
