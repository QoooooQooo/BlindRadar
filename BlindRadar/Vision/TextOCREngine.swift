import Foundation
import Vision
import CoreVideo
import CoreImage

/// 带画面水平位置信息的离线 OCR 结果（支持酒店门牌号、大堂/电梯指示牌左右方向定位）
struct PositionedOCRLine: Sendable {
    let text: String
    /// 竖屏归一化水平中心点（0 = 最左, 0.5 = 正前, 1 = 最右）
    let midX: CGFloat
    /// 竖屏归一化垂直中心点（0 = 顶部, 1 = 底部）
    let midY: CGFloat

    var directionTag: String {
        if midX < 0.34 { return "左侧" }
        if midX > 0.66 { return "右侧" }
        return "前方"
    }
}

/// 苹果原生离线中英文 OCR 引擎（使用独立 CGImage 快照 + autoreleasepool，防止占用 ARKit 帧缓冲或内存飙升）
final class TextOCREngine {
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    func recognizeText(in pixelBuffer: CVPixelBuffer) async -> [String] {
        let positioned = await recognizePositionedText(in: pixelBuffer)
        return positioned.map { $0.text }
    }

    func recognizePositionedText(in pixelBuffer: CVPixelBuffer) async -> [PositionedOCRLine] {
        // 先同步快照为独立 CGImage（1440px 兼顾户外招牌/车牌/门牌清晰度与低显存防 Jetsam 闪退）
        let snapshot: CGImage? = autoreleasepool {
            var ci = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            // 室外强光过曝时轻压高光，让逆光白底门牌/指引牌字迹清晰可读
            let overRatio = ARCameraEngine.sampleOverexposedRatio(from: pixelBuffer)
            if overRatio >= 0.08 {
                ci = ci.applyingFilter("CIHighlightShadowAdjust", parameters: [
                    "inputHighlightAmount": 0.40,
                    "inputShadowAmount": 0.15
                ])
            }
            let longSide = max(ci.extent.width, ci.extent.height)
            if longSide > 1440 {
                let scale = 1440.0 / longSide
                ci = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            }
            return ciContext.createCGImage(ci, from: ci.extent.integral)
        }
        guard let cgImage = snapshot else { return [] }

        return await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                autoreleasepool {
                    let request = VNRecognizeTextRequest()
                    request.recognitionLevel = .accurate
                    request.recognitionLanguages = ["zh-Hans", "en-US"]
                    request.usesLanguageCorrection = true

                    let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
                    do {
                        try handler.perform([request])
                        let observations = request.results ?? []
                        let lines: [PositionedOCRLine] = observations.compactMap { obs in
                            guard let text = obs.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines),
                                  !text.isEmpty else { return nil }
                            // Vision boundingBox 原点在左下角，转换为竖屏左上角 midY
                            let box = obs.boundingBox
                            return PositionedOCRLine(
                                text: text,
                                midX: box.midX,
                                midY: 1.0 - box.midY
                            )
                        }
                        continuation.resume(returning: lines)
                    } catch {
                        print("[TextOCREngine] OCR 失败: \(error.localizedDescription)")
                        continuation.resume(returning: [])
                    }
                }
            }
        }
    }
}
