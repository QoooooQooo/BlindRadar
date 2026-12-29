// LFM3-VL architecture from LiquidAI/LFM3-VL-2B.
// Adapted for BlindRadar's local mlx-swift-lm package with low-memory chunked prefill
// and last-token-only vocabulary projection.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct LFM3VLConfiguration: Codable, Sendable {
    public let text: LFM3Configuration
    public let vision: LFM3VisionConfiguration
    public let imageToken: Int
    public let videoToken: Int
    public let downsample: Int
    public let projectorSize: Int
    public let projectorBias: Bool
    public let projectorEps: Float
    public let activation: String

    enum CodingKeys: String, CodingKey {
        case text = "text_config"
        case vision = "vision_config"
        case imageToken = "image_token_id"
        case videoToken = "video_token_id"
        case downsample = "downsample_factor"
        case projectorSize = "projector_hidden_size"
        case projectorBias = "projector_bias"
        case projectorEps = "projector_layer_norm_eps"
        case activation = "projector_hidden_act"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        text = try c.decode(LFM3Configuration.self, forKey: .text)
        vision = try c.decode(LFM3VisionConfiguration.self, forKey: .vision)
        imageToken = try c.decode(Int.self, forKey: .imageToken)
        videoToken = try c.decode(Int.self, forKey: .videoToken)
        downsample = try c.decode(Int.self, forKey: .downsample)
        projectorSize = try c.decode(Int.self, forKey: .projectorSize)
        projectorBias = try c.decode(Bool.self, forKey: .projectorBias)
        projectorEps = try c.decode(Float.self, forKey: .projectorEps)
        activation = try c.decodeIfPresent(String.self, forKey: .activation) ?? "gelu"
        guard activation == "gelu", downsample == vision.mergeSize,
            projectorSize > 0, projectorEps.isFinite, projectorEps > 0,
            imageToken >= 0, imageToken < text.vocabularySize,
            videoToken >= 0, videoToken < text.vocabularySize, imageToken != videoToken
        else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: decoder.codingPath,
                    debugDescription: "Invalid LFM3-VL projector or media token configuration"))
        }
    }
}

final class LFM3VisionProjector: Module {
    @ModuleInfo(key: "layer_norm") var norm: LayerNorm
    @ModuleInfo(key: "linear_1") var first: Linear
    @ModuleInfo(key: "linear_2") var second: Linear
    let inputSize: Int

    init(_ c: LFM3VLConfiguration) {
        inputSize = c.vision.hiddenSize * c.downsample * c.downsample
        _norm.wrappedValue = LayerNorm(dimensions: c.vision.hiddenSize, eps: c.projectorEps)
        _first.wrappedValue = Linear(inputSize, c.projectorSize, bias: c.projectorBias)
        _second.wrappedValue = Linear(c.projectorSize, c.text.hiddenSize, bias: c.projectorBias)
    }

    func callAsFunction(_ features: MLXArray) -> MLXArray {
        second(gelu(first(norm(features).reshaped(-1, inputSize))))
    }
}

final class LFM3VLLanguageModel: Module {
    let model: LFM3ModelInner
    @ModuleInfo(key: "lm_head") var head: Linear?

    init(_ c: LFM3Configuration) {
        model = LFM3ModelInner(c)
        if !c.tieWordEmbeddings {
            _head.wrappedValue = Linear(c.hiddenSize, c.vocabularySize, bias: false)
        }
    }

    func logits(_ hidden: MLXArray) -> MLXArray {
        model.projectLogits(hidden, lmHead: head)
    }
}

public final class LFM3VL: Module, VLMModel, KVCacheDimensionProvider {
    public let config: LFM3VLConfiguration
    @ModuleInfo(key: "language_model") var languageModel: LFM3VLLanguageModel
    @ModuleInfo(key: "vision_tower") var visionTower: LFM3VisionModel
    @ModuleInfo(key: "multi_modal_projector") var multiModalProjector: LFM3VisionProjector

    public var vocabularySize: Int { config.text.vocabularySize }
    public var kvHeads: [Int] {
        config.text.layerTypes.map { $0 == .conv ? 0 : config.text.kvHeads }
    }
    public var loraLayers: [Module] {
        languageModel.model.layers.map { $0 as Module }
    }

    public init(_ c: LFM3VLConfiguration) {
        config = c
        _languageModel.wrappedValue = LFM3VLLanguageModel(c.text)
        _visionTower.wrappedValue = LFM3VisionModel(c.vision)
        _multiModalProjector.wrappedValue = LFM3VisionProjector(c)
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        languageModel.model.newCache(parameters: parameters)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let hidden = languageModel.model(inputs, cache: cache)
        return languageModel.logits(hidden)
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], windowSize: Int?
    ) throws -> PrepareResult {
        let tokens =
            input.text.tokens.ndim == 1
            ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        guard tokens.ndim == 2, tokens.dim(0) == 1, tokens.dim(1) > 0,
            cache.count == config.text.hiddenLayers
        else {
            throw VLMError.processing("LFM3-VL expects one nonempty prompt and one cache per layer")
        }

        let ids = tokens.asArray(Int.self)
        let embeddings = languageModel.model.embed(tokens)

        func insert(pixels: MLXArray?, frames: [THW]?, token: Int) throws {
            let indices = ids.indices.filter { ids[$0] == token }
            guard let pixels else {
                guard indices.isEmpty else {
                    throw VLMError.processing("Missing LFM3-VL media for placeholder tokens")
                }
                return
            }
            guard let frames else {
                throw VLMError.processing("Missing LFM3-VL media grid")
            }
            let visionOut = try visionTower(pixels, frames: frames)
            let features = multiModalProjector(visionOut)
            // Materialize projected vision features and drop ViT intermediates before LLM prefill.
            eval(features)
            guard indices.count == features.dim(0) else {
                throw VLMError.processing(
                    "LFM3-VL media token count (\(indices.count)) != projected features (\(features.dim(0)))"
                )
            }
            embeddings[0, MLXArray(indices), 0...] = features.asType(embeddings.dtype)
        }

        try insert(
            pixels: input.image?.pixels, frames: input.image?.frames, token: config.imageToken)
        try insert(
            pixels: input.video?.pixels, frames: input.video?.frames, token: config.videoToken)

        // Chunked prefill + last-token-only logits projection to keep iOS peak memory ultra-low.
        let total = tokens.dim(1)
        let stepSize = max(128, windowSize ?? 512)
        var consumed = 0
        while total - consumed > stepSize {
            let end = min(consumed + stepSize, total - 1)
            let chunkHidden = languageModel.model(
                embeddings: embeddings[0..., consumed ..< end, 0...], cache: cache)
            eval(chunkHidden, cache)
            consumed = end
        }
        let finalHidden = languageModel.model(
            embeddings: embeddings[0..., consumed..., 0...], cache: cache)
        let lastHidden = finalHidden[0..., (-1)..., 0...]
        let logits = languageModel.logits(lastHidden)
        return .logits(.init(logits: logits))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = [String: MLXArray](minimumCapacity: weights.count)
        for (rawKey, rawValue) in weights {
            var name = rawKey.hasPrefix("model.") ? String(rawKey.dropFirst(6)) : rawKey
            if name.hasPrefix("language_model."),
                name != "language_model.model",
                name != "language_model.lm_head",
                !name.hasPrefix("language_model.model."),
                !name.hasPrefix("language_model.lm_head.")
            {
                name = "language_model.model." + name.dropFirst("language_model.".count)
            } else if name == "lm_head" || name.hasPrefix("lm_head.") {
                name = "language_model." + name
            }
            if config.text.tieWordEmbeddings && name.hasPrefix("language_model.lm_head.") {
                continue
            }
            var value = rawValue
            if name.hasSuffix("conv.conv.weight"), value.ndim == 3, value.dim(1) == 1 {
                value = value.transposed(0, 2, 1)
            } else if name.hasSuffix("spatial_conv.weight"), value.ndim == 4, value.dim(1) == 1 {
                value = value.transposed(0, 2, 3, 1)
            }
            result[name] = value
        }
        return result
    }
}
