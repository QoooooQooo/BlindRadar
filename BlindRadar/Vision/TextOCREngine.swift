import Foundation
import Vision
import CoreVideo
import CoreImage

/// 苹果原生离线中英文 OCR 引擎（使用独立 CGImage 快照 + autoreleasepool，防止占用 ARKit 帧缓冲或内存飙升）
final class TextOCREngine {
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    func recognizeText(in pixelBuffer: CVPixelBuffer) async -> [String] {
        // 先同步快照为独立 CGImage（并限制最大边 1280px，大幅降低 Vision 峰值显存防 Jetsam 闪退）
        let snapshot: CGImage? = autoreleasepool {
            var ci = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            let longSide = max(ci.extent.width, ci.extent.height)
            if longSide > 1280 {
                let scale = 1280.0 / longSide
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
                        let lines = observations.compactMap { $0.topCandidates(1).first?.string }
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
