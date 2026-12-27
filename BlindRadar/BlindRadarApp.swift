import SwiftUI
import AVFoundation

/// Phase 2 音频会话管理器：
/// 默认严格采用 A2DP 高清立体声（不启用 HFP 单声道通话协议），保住 AirPods / 耳机完整的 3D HRTF 空间听声辨位！
/// 同时保持机身麦克风随时可收音，零蓝牙协议切换卡顿；仅当用户显式开启“口袋模式用耳机麦”时才允许 HFP。
enum BlindRadarAudioSession {
    static var preferBluetoothMic: Bool = false

    static func configure(forVoiceListening: Bool = false) {
        let session = AVAudioSession.sharedInstance()
        do {
            var options: AVAudioSession.CategoryOptions = [.defaultToSpeaker, .allowBluetoothA2DP, .duckOthers]
            if forVoiceListening && preferBluetoothMic {
                options.insert(.allowBluetoothHFP)
            }
            try session.setCategory(.playAndRecord, mode: .default, options: options)
            try session.setActive(true, options: .notifyOthersOnDeactivation)
        } catch {
            print("[AudioSession] 配置失败: \(error.localizedDescription)")
        }
    }
}

@main
struct BlindRadarApp: App {
    init() {
        BlindRadarAudioSession.configure(forVoiceListening: false)
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
                .preferredColorScheme(.dark)
        }
    }
}
