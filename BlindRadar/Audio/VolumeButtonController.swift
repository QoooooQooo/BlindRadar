import Foundation
import AVFoundation
import MediaPlayer
import UIKit

/// 实体音量键盲操控制器（单手拿盲杖/雨天隔衣盲操必备！）
/// - 按一下 音量+ 键：立刻开始/停止语音提问
/// - 按一下 音量- 键：立刻停止雷达并静音打断播报
final class VolumeButtonController: NSObject {

    var onVolumeUpPressed: (() -> Void)?
    var onVolumeDownPressed: (() -> Void)?

    private var observation: NSKeyValueObservation?
    private var lastVolume: Float = 0.5
    private var isResetting = false
    private var hiddenVolumeView: MPVolumeView?

    func start() {
        let session = AVAudioSession.sharedInstance()
        lastVolume = session.outputVolume

        // 挂载一个不可见的 MPVolumeView 用于压制系统大音量弹窗，并支持回调后复位音量
        DispatchQueue.main.async { [weak self] in
            guard let self = self, self.hiddenVolumeView == nil else { return }
            let mv = MPVolumeView(frame: CGRect(x: -2000, y: -2000, width: 1, height: 1))
            mv.alpha = 0.01
            if let scene = UIApplication.shared.connectedScenes.first as? UIWindowScene,
               let window = scene.windows.first {
                window.addSubview(mv)
            }
            self.hiddenVolumeView = mv
        }

        observation = session.observe(\.outputVolume, options: [.new, .old]) { [weak self] _, change in
            guard let self = self, !self.isResetting else { return }
            guard let newVal = change.newValue, let oldVal = change.oldValue, abs(newVal - oldVal) > 0.001 else {
                return
            }

            let pressedUp = newVal > oldVal
            DispatchQueue.main.async {
                if pressedUp {
                    self.onVolumeUpPressed?()
                } else {
                    self.onVolumeDownPressed?()
                }
                // 温和复位到中间基准音量，确保连续多次按音量+或音量-依然能触发
                let targetReset = min(max(oldVal, 0.25), 0.75)
                self.resetVolumeSilently(to: targetReset)
            }
        }
    }

    func stop() {
        observation?.invalidate()
        observation = nil
        DispatchQueue.main.async { [weak self] in
            self?.hiddenVolumeView?.removeFromSuperview()
            self?.hiddenVolumeView = nil
        }
    }

    private func resetVolumeSilently(to value: Float) {
        guard let slider = hiddenVolumeView?.subviews.first(where: { $0 is UISlider }) as? UISlider else {
            return
        }
        isResetting = true
        slider.setValue(value, animated: false)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) { [weak self] in
            self?.isResetting = false
        }
    }
}
