import Foundation
import CoreVideo
import CoreImage
import UIKit

/// 可选的 OpenAI 兼容多模态接口（可对接局域网电脑 Ollama，或云端 Gemini / GPT-4o / 通义千问 VL）
/// 默认关闭（endpoint 为空），不配置任何 Key 即可 100% 离线使用本地引擎
final class CloudVLMProvider: SceneQAProvider {
    let providerName = "OpenAI 兼容 VLM 接口（可选）"

    var endpointURL: String = ""
    var apiKey: String = ""
    var modelName: String = "qwen2.5-vl"

    var isAvailable: Bool {
        !endpointURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    func answer(
        context: SceneQAContext,
        onStreamText: ((String) -> Void)? = nil,
        onSentenceReady: ((String) -> Void)? = nil
    ) async -> String {
        guard isAvailable,
              let url = URL(string: endpointURL),
              let pixelBuffer = context.currentFrame,
              let base64Image = encodeJPEG(pixelBuffer: pixelBuffer) else {
            return "未配置外部多模态接口。"
        }

        let payload: [String: Any] = [
            "model": modelName,
            "max_tokens": 120,
            "messages": [
                [
                    "role": "system",
                    "content": "你是视障人士的实时视觉辅助助手。请用极简、直接、温暖的中文回答（50字以内），优先说明方位和距离。"
                ],
                [
                    "role": "user",
                    "content": [
                        ["type": "text", "text": context.question],
                        ["type": "image_url", "image_url": ["url": "data:image/jpeg;base64,\(base64Image)"]]
                    ]
                ]
            ]
        ]

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 10
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }

        do {
            request.httpBody = try JSONSerialization.data(withJSONObject: payload)
            let (data, _) = try await URLSession.shared.data(for: request)
            if let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
               let choices = json["choices"] as? [[String: Any]],
               let message = choices.first?["message"] as? [String: Any],
               let content = message["content"] as? String {
                let text = content.trimmingCharacters(in: .whitespacesAndNewlines)
                onStreamText?(text)
                onSentenceReady?(text)
                return text
            }
            return "接口返回格式无法解析。"
        } catch {
            return "外部视觉接口请求失败：\(error.localizedDescription)"
        }
    }

    private func encodeJPEG(pixelBuffer: CVPixelBuffer) -> String? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
        let context = CIContext(options: nil)
        guard let cgImage = context.createCGImage(ciImage, from: ciImage.extent) else { return nil }
        let uiImage = UIImage(cgImage: cgImage)
        // 压缩到合理尺寸减少传输延迟
        let maxSide: CGFloat = 768
        let scale = min(1.0, maxSide / max(uiImage.size.width, uiImage.size.height))
        let targetSize = CGSize(width: uiImage.size.width * scale, height: uiImage.size.height * scale)
        let renderer = UIGraphicsImageRenderer(size: targetSize)
        let resized = renderer.image { _ in
            uiImage.draw(in: CGRect(origin: .zero, size: targetSize))
        }
        return resized.jpegData(compressionQuality: 0.65)?.base64EncodedString()
    }
}
