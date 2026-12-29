//
//  LFM3.swift
//  mlx-swift-lm
//
//  Port of LiquidAI/LFM3 backbone (short-conv + sliding-window + full-attention hybrid)
//  adapted for BlindRadar's local mlx-swift-lm package.
//

import Foundation
import MLX
import MLXNN

public struct LFM3Configuration: Codable, Sendable {
    public enum LayerType: String, Codable, Sendable {
        case conv
        case fullAttention = "full_attention"
        case slidingAttention = "sliding_attention"
    }

    public struct RopeParameters: Codable, Sendable {
        public let ropeType: String
        public let ropeTheta: Float
        public let partialRotaryFactor: Float
        public let factor: Float

        enum CodingKeys: String, CodingKey {
            case ropeType = "rope_type"
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
            case factor
        }

        public init(ropeTheta: Float, partialRotaryFactor: Float = 1.0) {
            self.ropeType = "default"
            self.ropeTheta = ropeTheta
            self.partialRotaryFactor = partialRotaryFactor
            self.factor = 1.0
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.ropeType =
                try container.decodeIfPresent(String.self, forKey: .ropeType) ?? "default"
            self.ropeTheta = try container.decode(Float.self, forKey: .ropeTheta)
            self.partialRotaryFactor =
                try container.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 1.0
            self.factor =
                ropeType == "proportional"
                ? try container.decodeIfPresent(Float.self, forKey: .factor) ?? 1.0 : 1.0
        }
    }

    public let modelType: String
    public let vocabularySize: Int
    public let hiddenSize: Int
    public let hiddenLayers: Int
    public let attentionHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let intermediateSize: Int
    public let maxPositionEmbeddings: Int?
    public let normEps: Float
    public let convBias: Bool
    public let convLCache: Int
    public let layerTypes: [LayerType]
    public let slidingWindow: Int
    public let useSandwichNorm: Bool
    public let tieWordEmbeddings: Bool
    public let ropeParameters: [String: RopeParameters]

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case normEps = "norm_eps"
        case convBias = "conv_bias"
        case convLCache = "conv_L_cache"
        case layerTypes = "layer_types"
        case slidingWindow = "sliding_window"
        case useSandwichNorm = "use_sandwich_norm"
        case tieWordEmbeddings = "tie_word_embeddings"
        case ropeParameters = "rope_parameters"
    }

    private enum AltCodingKeys: String, CodingKey {
        case tieEmbedding = "tie_embedding"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm3"
        self.vocabularySize =
            try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 128_000
        self.hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        self.hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        self.attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        self.kvHeads = try container.decode(Int.self, forKey: .kvHeads)
        for (key, value) in [
            (CodingKeys.hiddenSize, hiddenSize), (.attentionHeads, attentionHeads),
            (.kvHeads, kvHeads),
        ] where value <= 0 {
            throw DecodingError.dataCorruptedError(
                forKey: key, in: container, debugDescription: "\(key.rawValue) must be positive")
        }
        guard attentionHeads % kvHeads == 0 else {
            throw DecodingError.dataCorruptedError(
                forKey: .kvHeads, in: container,
                debugDescription: "num_attention_heads must be divisible by num_key_value_heads")
        }
        self.headDim =
            try container.decodeIfPresent(Int.self, forKey: .headDim)
            ?? hiddenSize / attentionHeads
        self.intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        self.maxPositionEmbeddings = try container.decodeIfPresent(
            Int.self, forKey: .maxPositionEmbeddings)
        self.normEps = try container.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
        self.convBias = try container.decodeIfPresent(Bool.self, forKey: .convBias) ?? false
        self.convLCache = try container.decodeIfPresent(Int.self, forKey: .convLCache) ?? 7
        self.slidingWindow =
            try container.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 256
        self.useSandwichNorm =
            try container.decodeIfPresent(Bool.self, forKey: .useSandwichNorm) ?? true
        let alt = try decoder.container(keyedBy: AltCodingKeys.self)
        self.tieWordEmbeddings =
            try alt.decodeIfPresent(Bool.self, forKey: .tieEmbedding)
            ?? container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true

        guard headDim > 0, headDim % 2 == 0, normEps.isFinite, normEps > 0 else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: decoder.codingPath, debugDescription: "Invalid LFM3 text config"))
        }

        let hiddenLayers = self.hiddenLayers
        self.layerTypes =
            try container.decodeIfPresent([LayerType].self, forKey: .layerTypes)
            ?? (0 ..< hiddenLayers).map { i in
                i % 4 == 2 ? .fullAttention : (i % 4 == 0 && i > 0 ? .slidingAttention : .conv)
            }
        guard layerTypes.count == hiddenLayers else {
            throw DecodingError.dataCorruptedError(
                forKey: .layerTypes, in: container,
                debugDescription: "layer_types count must match num_hidden_layers")
        }

        self.ropeParameters =
            try container.decodeIfPresent([String: RopeParameters].self, forKey: .ropeParameters)
            ?? [
                LayerType.fullAttention.rawValue: .init(
                    ropeTheta: 1_000_000, partialRotaryFactor: 0.5),
                LayerType.slidingAttention.rawValue: .init(ropeTheta: 10_000),
            ]
        for layerType in Set(layerTypes) where layerType != .conv {
            guard let rope = ropeParameters[layerType.rawValue],
                rope.ropeType == "default" || rope.ropeType == "proportional",
                rope.ropeTheta.isFinite, rope.ropeTheta > 0,
                rope.partialRotaryFactor.isFinite, (0 ... 1).contains(rope.partialRotaryFactor),
                rope.factor.isFinite, rope.factor > 0
            else {
                throw DecodingError.dataCorruptedError(
                    forKey: .ropeParameters, in: container,
                    debugDescription: "Invalid or unsupported LFM3 rope_parameters")
            }
        }
    }
}

class LFM3Attention: Module {
    let attentionHeads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "gate_proj") var gateProj: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPELayer

    init(_ args: LFM3Configuration, layerType: LFM3Configuration.LayerType) {
        self.attentionHeads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.headDim = args.headDim
        self.scale = pow(Float(headDim), -0.5)

        let dim = args.hiddenSize
        _qProj.wrappedValue = Linear(dim, attentionHeads * headDim, bias: false)
        _kProj.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(attentionHeads * headDim, dim, bias: false)
        _gateProj.wrappedValue = Linear(dim, attentionHeads, bias: false)

        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.normEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.normEps)

        let ropeCfg = args.ropeParameters[layerType.rawValue]!
        if ropeCfg.ropeType == "proportional" || ropeCfg.partialRotaryFactor < 1 {
            self.rope = initializeRope(
                dims: headDim, base: ropeCfg.ropeTheta, traditional: false,
                scalingConfig: [
                    "type": .string("proportional"),
                    "partial_rotary_factor": .float(ropeCfg.partialRotaryFactor),
                    "factor": .float(ropeCfg.factor),
                ],
                maxPositionEmbeddings: nil)
        } else {
            self.rope = RoPE(dimensions: headDim, traditional: false, base: ropeCfg.ropeTheta)
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = qNorm(qProj(x).reshaped(B, L, attentionHeads, -1)).transposed(0, 2, 1, 3)
        var keys = kNorm(kProj(x).reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.offset ?? 0
        queries = rope(queries, offset: offset)
        keys = rope(keys, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)

        // One sigmoid gate per attention head, computed from the block input.
        let gate = sigmoid(gateProj(x)).expandedDimensions(axis: -1)
        return oProj((output * gate).reshaped(B, L, -1))
    }
}

class LFM3ShortConv: Module {
    let hiddenSize: Int
    let lCache: Int

    @ModuleInfo(key: "conv") var conv: Conv1d
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: LFM3Configuration) {
        self.hiddenSize = args.hiddenSize
        self.lCache = args.convLCache

        _conv.wrappedValue = Conv1d(
            inputChannels: hiddenSize,
            outputChannels: hiddenSize,
            kernelSize: lCache,
            groups: hiddenSize,
            bias: args.convBias
        )
        _inProj.wrappedValue = Linear(hiddenSize, 3 * hiddenSize, bias: args.convBias)
        _outProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: args.convBias)
    }

    func callAsFunction(_ x: MLXArray, cache: MambaCache?) -> MLXArray {
        let BCx = inProj(x).split(parts: 3, axis: -1)
        let (B, C) = (BCx[0], BCx[1])
        var Bx = B * BCx[2]
        if let mask = cache?.makeMask(N: x.dim(1)) {
            Bx = which(mask[.ellipsis, .newAxis], Bx, 0)
        }

        // The cache holds the last `lCache - 1` inputs, so the conv needs no padding.
        let state =
            cache?[0] ?? MLXArray.zeros([Bx.dim(0), lCache - 1, hiddenSize], dtype: Bx.dtype)
        Bx = concatenated([state, Bx], axis: -2)
        if let cache {
            cache[0] = contiguous(Bx[0..., (Bx.dim(1) - (lCache - 1))..., 0...])
        }

        return outProj(C * conv(Bx))
    }
}

class LFM3MLP: Module, UnaryLayer {
    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w2") var w2: Linear
    @ModuleInfo(key: "w3") var w3: Linear

    init(dim: Int, hiddenDim: Int) {
        _w1.wrappedValue = Linear(dim, hiddenDim, bias: false)
        _w2.wrappedValue = Linear(hiddenDim, dim, bias: false)
        _w3.wrappedValue = Linear(dim, hiddenDim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(silu(w1(x)) * w3(x))
    }
}

public class LFM3DecoderLayer: Module {
    public let layerType: LFM3Configuration.LayerType

    @ModuleInfo(key: "self_attn") var attention: LFM3Attention?
    @ModuleInfo(key: "conv") var conv: LFM3ShortConv?
    @ModuleInfo(key: "feed_forward") var feedForward: LFM3MLP
    @ModuleInfo(key: "operator_norm") var operatorNorm: RMSNorm
    @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm
    @ModuleInfo(key: "post_operator_norm") var postOperatorNorm: RMSNorm?
    @ModuleInfo(key: "post_ffn_norm") var postFFNNorm: RMSNorm?

    init(_ args: LFM3Configuration, layerIdx: Int) {
        self.layerType = args.layerTypes[layerIdx]

        if layerType == .conv {
            _conv.wrappedValue = LFM3ShortConv(args)
        } else {
            _attention.wrappedValue = LFM3Attention(args, layerType: layerType)
        }

        _feedForward.wrappedValue = LFM3MLP(dim: args.hiddenSize, hiddenDim: args.intermediateSize)
        _operatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        _ffnNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        if args.useSandwichNorm {
            _postOperatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
            _postFFNNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        var r: MLXArray
        if let attention {
            r = attention(operatorNorm(x), mask: mask, cache: cache)
        } else {
            r = conv!(operatorNorm(x), cache: cache as? MambaCache)
        }
        if let postOperatorNorm {
            r = postOperatorNorm(r)
        }
        let h = x + r

        var f = feedForward(ffnNorm(h))
        if let postFFNNorm {
            f = postFFNNorm(f)
        }
        return h + f
    }
}

public struct LFM3AttentionMasks {
    public var fullAttention: MLXFast.ScaledDotProductAttentionMaskMode?
    public var slidingAttention: MLXFast.ScaledDotProductAttentionMaskMode?

    public init(
        fullAttention: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        slidingAttention: MLXFast.ScaledDotProductAttentionMaskMode? = nil
    ) {
        self.fullAttention = fullAttention
        self.slidingAttention = slidingAttention
    }
}

/// The LFM3 text backbone: token embedding, hybrid conv/sliding/full-attention layers, and final norm.
public class LFM3ModelInner: Module {
    let args: LFM3Configuration
    let firstFullAttentionIdx: Int?
    let firstSlidingAttentionIdx: Int?

    public let layers: [LFM3DecoderLayer]

    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm

    public var hiddenSize: Int { args.hiddenSize }

    public init(_ args: LFM3Configuration) {
        self.args = args
        self.firstFullAttentionIdx = args.layerTypes.firstIndex(of: .fullAttention)
        self.firstSlidingAttentionIdx = args.layerTypes.firstIndex(of: .slidingAttention)

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)

        self.layers = (0 ..< args.hiddenLayers).map { i in
            LFM3DecoderLayer(args, layerIdx: i)
        }

        _embeddingNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
    }

    public func embed(_ inputs: MLXArray) -> MLXArray {
        embedTokens(inputs)
    }

    public func callAsFunction(
        _ inputs: MLXArray, cache: [KVCache]? = nil, masks: LFM3AttentionMasks = .init()
    ) -> MLXArray {
        callAsFunction(embeddings: embed(inputs), cache: cache, masks: masks)
    }

    public func callAsFunction(
        embeddings: MLXArray, cache: [KVCache]? = nil, masks: LFM3AttentionMasks = .init()
    ) -> MLXArray {
        var h = embeddings
        let n = h.dim(1)

        let fullMask =
            masks.fullAttention
            ?? firstFullAttentionIdx.map { makeAttentionMask(n: n, cache: cache?[$0]) }
        let slidingMask =
            masks.slidingAttention
            ?? firstSlidingAttentionIdx.map {
                makeAttentionMask(n: n, cache: cache?[$0], windowSize: args.slidingWindow)
            }

        for (i, layer) in layers.enumerated() {
            let mask: MLXFast.ScaledDotProductAttentionMaskMode =
                switch layer.layerType {
                case .fullAttention: fullMask ?? .none
                case .slidingAttention: slidingMask ?? .none
                case .conv: .none
                }
            h = layer(h, mask: mask, cache: cache?[i])
            // BlindRadar iOS memory shield: flush activation graph periodically during multi-token prefill.
            if n > 1 && (i + 1) % 6 == 0 && (i + 1) < layers.count {
                if let c = cache?[i] {
                    eval(h, c)
                } else {
                    eval(h)
                }
            }
        }

        return embeddingNorm(h)
    }

    public func projectLogits(_ hiddenStates: MLXArray, lmHead: Linear? = nil) -> MLXArray {
        lmHead?(hiddenStates) ?? embedTokens.asLinear(hiddenStates)
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        args.layerTypes.map { layerType in
            switch layerType {
            case .conv:
                return MambaCache()
            case .slidingAttention:
                return RotatingKVCache(maxSize: args.slidingWindow, keep: 0)
            case .fullAttention:
                if let maxKVSize = parameters?.maxKVSize {
                    return RotatingKVCache(maxSize: maxKVSize, keep: 4)
                } else {
                    return KVCacheSimple()
                }
            }
        }
    }
}
