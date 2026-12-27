import Foundation
import Speech
import AVFoundation

/// 中文离线语音指令监听引擎
/// 特性：
/// 1. 优先使用 iOS 端侧离线中文识别（requiresOnDeviceRecognition），零网速延迟
/// 2. 静音停顿约 0.8 秒自动截断并提交完整语句，用户无需手动点“结束说话”
/// 3. 内置防回声保护：App 自己开口播报时自动忽略麦克风回音
final class VoiceCommandEngine: NSObject {

    private let speechRecognizer = SFSpeechRecognizer(locale: Locale(identifier: "zh-CN"))
    private let audioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?

    private var silenceTimer: Timer?
    private var latestTranscript: String = ""
    private var isListeningInternal = false

    /// 播报期间置为 true，避免 App 听见自己播报的声音造成死循环
    var isMutedForTTS: Bool = false

    var onPartialTranscript: ((String) -> Void)?
    var onFinalCommand: ((String) -> Void)?
    var onListeningStateChanged: ((Bool) -> Void)?
    var onError: ((String) -> Void)?

    /// 请求麦克风与语音识别权限
    func requestAuthorization(completion: @escaping (Bool) -> Void) {
        SFSpeechRecognizer.requestAuthorization { speechStatus in
            AVAudioApplication.requestRecordPermission { micGranted in
                let ok = (speechStatus == .authorized) && micGranted
                DispatchQueue.main.async {
                    completion(ok)
                }
            }
        }
    }

    /// 开始一次语音提问（说完自动停顿提交）
    func startListening() {
        stopListening()
        if BlindRadarAudioSession.preferBluetoothMic {
            BlindRadarAudioSession.configure(forVoiceListening: true)
        }

        guard let recognizer = speechRecognizer, recognizer.isAvailable else {
            onError?("中文语音识别暂不可用")
            return
        }

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        // 注入居家高频物品与固定指令词典偏置（Apple 官方 contextualStrings），
        // 从声学解码源头防止“找锅→找郭”、“找碗→找晚”、“找体重秤→找城”等中文同音字误识！
        request.contextualStrings = ChineseObjectMap.asrContextualHints
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }
        self.recognitionRequest = request
        self.latestTranscript = ""

        let inputNode = audioEngine.inputNode
        let recordingFormat = inputNode.outputFormat(forBus: 0)
        guard recordingFormat.sampleRate > 0, recordingFormat.channelCount > 0 else {
            onError?("麦克风音频通道暂不可用，请重试")
            stopListening()
            return
        }
        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: recordingFormat) { [weak self] buffer, _ in
            guard let self = self, !self.isMutedForTTS else { return }
            self.recognitionRequest?.append(buffer)
        }

        do {
            audioEngine.prepare()
            try audioEngine.start()
            isListeningInternal = true
            DispatchQueue.main.async { [weak self] in
                self?.onListeningStateChanged?(true)
            }
        } catch {
            onError?("麦克风启动失败：\(error.localizedDescription)")
            stopListening()
            return
        }

        recognitionTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
            guard let self = self else { return }

            if let result = result {
                let text = result.bestTranscription.formattedString
                if !text.isEmpty && !self.isMutedForTTS {
                    self.latestTranscript = text
                    DispatchQueue.main.async {
                        self.onPartialTranscript?(text)
                        // 说出“停止/取消/找到了”时零延迟立刻提交，不等 0.85 秒静音！
                        if ChineseObjectMap.isImmediateStopPhrase(text) {
                            self.commitTranscriptIfNeeded()
                        } else {
                            self.resetSilenceTimer()
                        }
                    }
                }

                if result.isFinal {
                    DispatchQueue.main.async {
                        self.commitTranscriptIfNeeded()
                    }
                }
            }

            if error != nil {
                DispatchQueue.main.async {
                    self.commitTranscriptIfNeeded()
                }
            }
        }
    }

    func stopListening() {
        silenceTimer?.invalidate()
        silenceTimer = nil

        if audioEngine.isRunning {
            audioEngine.stop()
            audioEngine.inputNode.removeTap(onBus: 0)
        }

        recognitionRequest?.endAudio()
        recognitionRequest = nil
        recognitionTask?.cancel()
        recognitionTask = nil

        if isListeningInternal {
            isListeningInternal = false
            if BlindRadarAudioSession.preferBluetoothMic {
                BlindRadarAudioSession.configure(forVoiceListening: false)
            }
            DispatchQueue.main.async { [weak self] in
                self?.onListeningStateChanged?(false)
            }
        }
    }

    // MARK: - 静音自动提交（说完停顿 0.85 秒立即响应）

    private func resetSilenceTimer() {
        silenceTimer?.invalidate()
        silenceTimer = Timer.scheduledTimer(withTimeInterval: 0.85, repeats: false) { [weak self] _ in
            self?.commitTranscriptIfNeeded()
        }
    }

    private func commitTranscriptIfNeeded() {
        let finalText = latestTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        latestTranscript = ""
        stopListening()
        guard !finalText.isEmpty else { return }
        onFinalCommand?(finalText)
    }
}
