// LFM3-VL UserInputProcessor adapted for BlindRadar's local mlx-swift-lm package.

import AVFoundation
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Tokenizers

public struct LFM3VLProcessorConfiguration: Codable, Sendable {
    public struct Image: Codable, Sendable {
        public struct Size: Codable, Sendable {
            public let shortest: Int
            public let longest: Int
            enum CodingKeys: String, CodingKey {
                case shortest = "shortest_edge"
                case longest = "longest_edge"
            }
        }
        public let patchSize: Int
        public let temporalPatchSize: Int
        public let mergeSize: Int
        public let mean: [CGFloat]
        public let std: [CGFloat]
        public let size: Size
        enum CodingKeys: String, CodingKey {
            case patchSize = "patch_size"
            case temporalPatchSize = "temporal_patch_size"
            case mergeSize = "merge_size"
            case mean = "image_mean"
            case std = "image_std"
            case size
        }
    }

    public struct Video: Codable, Sendable {
        public let fps: Double
        public let minFrames: Int
        public let maxFrames: Int
        public let size: Image.Size
        enum CodingKeys: String, CodingKey {
            case fps, size
            case minFrames = "min_frames"
            case maxFrames = "max_frames"
        }
    }

    public let image: Image
    public let video: Video?

    enum CodingKeys: String, CodingKey {
        case image = "image_processor"
        case video = "video_processor"
    }
}

/// Message generator for LFM3-VL: places images and videos BEFORE text content,
/// matching upstream `LFM3VLMessageGenerator` (`imagesThenVideosThenText`).
public struct LFM3VLMessageGenerator: MessageGenerator {
    public init() {}

    public func generate(message: Chat.Message) -> MLXLMCommon.Message {
        var parts: [[String: any Sendable]] = []
        parts.append(contentsOf: message.images.map { _ in ["type": "image"] })
        parts.append(contentsOf: message.videos.map { _ in ["type": "video"] })
        if !message.content.isEmpty {
            parts.append(["type": "text", "text": message.content])
        }
        return [
            "role": message.role.rawValue,
            "content": parts,
        ]
    }
}

public struct LFM3VLProcessor: UserInputProcessor {
    public let config: LFM3VLProcessorConfiguration
    public let tokenizer: any Tokenizer

    public init(_ config: LFM3VLProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let c = config.image
        guard c.patchSize > 0, c.mergeSize > 0, c.temporalPatchSize > 0,
            c.patchSize <= Int.max / c.mergeSize,
            c.mean.count == 3, c.std.count == 3,
            c.mean.allSatisfy(\.isFinite), c.std.allSatisfy({ $0.isFinite && $0 > 0 }),
            c.size.shortest > 0, c.size.longest >= c.size.shortest
        else {
            throw VLMError.processing("Invalid LFM3-VL image processor configuration")
        }

        let messages = LFM3VLMessageGenerator().generate(from: input)
        let prompt: [Int]
        do {
            prompt = try tokenizer.applyChatTemplate(
                messages: messages,
                tools: input.tools,
                additionalContext: input.additionalContext
            )
        } catch {
            // Deterministic fallback matching LiquidAI/LFM3-VL-2B chat_template.jinja
            prompt = try buildFallbackPromptTokens(input: input, messages: messages)
        }

        guard let imageToken = tokenizer.convertTokenToId("<|image|>") else {
            throw VLMError.processing("LFM3-VL tokenizer has no <|image|> token")
        }

        var patches = [MLXArray]()
        var frames = [THW]()
        for image in input.images {
            let source = MediaProcessing.apply(try image.asCIImage(), processing: input.processing)
            let size = source.extent.size
            guard size.width.isFinite, size.height.isFinite, size.width > 0, size.height > 0,
                size.width < CGFloat(Int.max), size.height < CGFloat(Int.max)
            else {
                throw VLMError.processing("LFM3-VL image must have finite positive dimensions")
            }
            let (height, width) = try Self.targetSize(
                height: Int(size.height), width: Int(size.width),
                factor: c.patchSize * c.mergeSize,
                minPixels: c.size.shortest,
                maxPixels: c.size.longest
            )
            let (pixels, grid) = try patchify([source], height: height, width: width)
            patches.append(pixels)
            frames.append(grid)
        }

        var tokens = [Int]()
        tokens.reserveCapacity(prompt.count + frames.reduce(0) { $0 + $1.product / c.mergeSize / c.mergeSize })
        var imageIndex = 0
        for token in prompt {
            if token == imageToken {
                guard imageIndex < frames.count else {
                    throw VLMError.processing("Missing LFM3-VL image for placeholder token")
                }
                let count = frames[imageIndex].product / c.mergeSize / c.mergeSize
                tokens.append(contentsOf: repeatElement(imageToken, count: count))
                imageIndex += 1
            } else {
                tokens.append(token)
            }
        }
        guard imageIndex == frames.count else {
            throw VLMError.processing("Unused LFM3-VL images: expected \(frames.count), consumed \(imageIndex)")
        }

        return LMInput(
            text: .init(tokens: MLXArray(tokens).expandedDimensions(axis: 0)),
            image: patches.isEmpty ? nil : .init(pixels: concatenated(patches), frames: frames),
            video: nil
        )
    }

    private func buildFallbackPromptTokens(
        input: UserInput, messages: [MLXLMCommon.Message]
    ) throws -> [Int] {
        guard let bos = tokenizer.convertTokenToId("<|startoftext|>"),
            let imStart = tokenizer.convertTokenToId("<|im_start|>"),
            let imEnd = tokenizer.convertTokenToId("<|im_end|>"),
            let visionStart = tokenizer.convertTokenToId("<|vision_start|>"),
            let imageTok = tokenizer.convertTokenToId("<|image|>"),
            let visionEnd = tokenizer.convertTokenToId("<|vision_end|>")
        else {
            throw VLMError.processing("LFM3-VL tokenizer missing required special tokens")
        }
        let enableThinking = (input.additionalContext?["enable_thinking"] as? Bool) ?? true
        let newlineTokens = tokenizer.encode(text: "\n", addSpecialTokens: false)

        var out: [Int] = [bos]
        for msg in messages {
            let role = (msg["role"] as? String) ?? "user"
            out.append(imStart)
            out.append(contentsOf: tokenizer.encode(text: "\(role)\n", addSpecialTokens: false))
            if let str = msg["content"] as? String {
                out.append(contentsOf: tokenizer.encode(text: str.trimmingCharacters(in: .whitespacesAndNewlines), addSpecialTokens: false))
            } else if let parts = msg["content"] as? [[String: any Sendable]] {
                for part in parts {
                    let type = (part["type"] as? String) ?? "text"
                    if type == "image" {
                        out.append(contentsOf: [visionStart, imageTok, visionEnd])
                    } else if type == "text", let text = part["text"] as? String {
                        out.append(contentsOf: tokenizer.encode(text: text.trimmingCharacters(in: .whitespacesAndNewlines), addSpecialTokens: false))
                    }
                }
            }
            out.append(imEnd)
            out.append(contentsOf: newlineTokens)
        }
        out.append(imStart)
        out.append(contentsOf: tokenizer.encode(text: "assistant\n", addSpecialTokens: false))
        if let thinkOpen = tokenizer.convertTokenToId("<think>") {
            out.append(thinkOpen)
            if !enableThinking, let thinkClose = tokenizer.convertTokenToId("</think>") {
                out.append(thinkClose)
            }
        }
        return out
    }

    public static func targetSize(
        height: Int, width: Int, factor: Int, frames: Int = 1, temporalFactor: Int = 1,
        minPixels: Int, maxPixels: Int
    ) throws -> (Int, Int) {
        guard height > 0, width > 0, factor > 0, temporalFactor > 0, frames >= temporalFactor,
            minPixels > 0, maxPixels >= minPixels,
            Double(max(height, width)) / Double(min(height, width)) <= 200
        else {
            throw VLMError.processing("Invalid LFM3-VL resize dimensions or pixel budget")
        }
        let h = Double(height)
        let w = Double(width)
        let f = Double(factor)
        let t = Double(frames)
        let roundedFrames =
            (t / Double(temporalFactor)).rounded(.toNearestOrEven) * Double(temporalFactor)
        var roundedH = (h / f).rounded(.toNearestOrEven) * f
        var roundedW = (w / f).rounded(.toNearestOrEven) * f
        if roundedFrames * roundedH * roundedW > Double(maxPixels) {
            let scale = sqrt(t * h * w / Double(maxPixels))
            roundedH = max(f, floor(h / scale / f) * f)
            roundedW = max(f, floor(w / scale / f) * f)
        } else if roundedFrames * roundedH * roundedW < Double(minPixels) {
            let scale = sqrt(Double(minPixels) / (t * h * w))
            roundedH = ceil(h * scale / f) * f
            roundedW = ceil(w * scale / f) * f
        }
        guard roundedH >= f, roundedW >= f,
            roundedH < Double(Int.max), roundedW < Double(Int.max)
        else {
            throw VLMError.processing("Invalid LFM3-VL resized dimensions")
        }
        return (Int(roundedH), Int(roundedW))
    }

    private func patchify(_ images: [CIImage], height: Int, width: Int) throws -> (MLXArray, THW) {
        let c = config.image
        let pixels = images.map { image in
            MediaProcessing.asMLXArray(
                Self.normalized(image, size: CGSize(width: width, height: height), config: c))
        }
        return try QwenVL.patchify(
            images: pixels, mergeSize: c.mergeSize,
            patchSize: c.patchSize, temporalPatchSize: c.temporalPatchSize)
    }

    private static func normalized(
        _ image: CIImage, size: CGSize, config c: LFM3VLProcessorConfiguration.Image
    ) -> CIImage {
        let srgb = MediaProcessing.inSRGBToneCurveSpace(image)
        let resized: CIImage
        if Int(srgb.extent.width.rounded()) == Int(size.width.rounded())
            && Int(srgb.extent.height.rounded()) == Int(size.height.rounded())
        {
            resized = srgb
        } else {
            resized = MediaProcessing.resampleBicubic(srgb, to: size)
        }
        return MediaProcessing.normalize(
            resized, mean: (c.mean[0], c.mean[1], c.mean[2]),
            std: (c.std[0], c.std[1], c.std[2]))
    }
}
