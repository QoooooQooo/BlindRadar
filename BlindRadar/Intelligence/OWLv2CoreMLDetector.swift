import Foundation
import CoreML
import CoreImage
import CoreVideo
import Accelerate

/// 纯 Vision Transformer 开放词表检测引擎（Google OWL-ViT v2 · Apple CoreML ANE）：
/// - 零 YOLO、零语言模型、零自回归解码：单次前向直接产出 3,600 个空间格子的浮点坐标框与 512 维语义向量！
/// - 零文本塔显存占用：200+ 居家物品与硬负样本（鞋盒/塑料袋/收纳箱/插座）离线预编为 200KB 静态矩阵，
///   手机端用 Apple Accelerate `cblas_sgemm` 在 ~0.2ms 内完成全部 3,600 格正负对比打分！
/// - 100% 完整全图无裁切（保持纵横比右下角灰边补齐至 960×960，绝不切掉边缘物品）。
final class OWLv2CoreMLDetector {

    struct DetectionHit {
        let normalizedRect: CGRect      // 竖屏 0..1 归一化左上角坐标系（与 MLXFastVLMProvider.GroundedTargetResult 完全一致）
        let label: String
        let score: Float                // 目标置信度 (0..1)
        let hardNegScore: Float         // 最强硬负样本干扰分 (0..1)
        let objectnessScore: Float
        let latencyMs: Int
        let inputSizeDesc: String
        let embedding: [Float]          // 该候选框对应的 512 维 L2 归一化视觉特征向量（用于离线/云端纠错与动态样本库）
    }

    /// 室外/酒店楼道自动巡航单帧多目标极速扫描命中结果（单次 ANE 前向同步扫全套交通危险、大遮挡与斑马线！）
    struct CruiseHazardHit {
        let label: String
        let normalizedRect: CGRect
        let score: Float
        let isMovingThreat: Bool        // 汽车 / 电动车 / 行人（用于单目膨胀率 TTC 迎面来车预测）
        let isLargeBlocker: Bool        // 横挡或大面积占据行进路径的障碍物（汽车/护栏/石墩/电动车/推车）
        let embedding: [Float]
    }

    private struct VocabFile: Decodable {
        struct Entry: Decodable {
            let canonical: String
            let aliases: [String]
            let pos_indices: [Int]
            let neg_indices: [Int]
        }
        let input_size: Int
        let num_patches: Int
        let embed_dim: Int
        let num_queries: Int
        let entries: [Entry]
    }

    private let inferQueue = DispatchQueue(label: "com.jack.blindradar.owlv2.ane", qos: .userInitiated)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let srgbColorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private let grayBackground = CIImage(color: CIColor(red: 0.5, green: 0.5, blue: 0.5, alpha: 1.0))

    private var mlModel: MLModel?
    private var queryEmbeddings: [Float] = []     // [numQueries * embedDim] row-major
    private var numQueries: Int = 0
    private var embedDim: Int = 512
    private var numPatches: Int = 3600
    private var inputSize: Int = 960
    private var entries: [VocabFile.Entry] = []
    private var reusablePixelBuffer: CVPixelBuffer?

    private(set) var isReady: Bool = false
    private(set) var statusDescription: String = "未安装 OWL-v2 模型"

    var onReadyStateChanged: ((Bool, String) -> Void)?

    init() {
        loadIfAvailableAsync()
    }

    func loadIfAvailableAsync() {
        inferQueue.async { [weak self] in
            self?.loadSynchronously()
        }
    }

    private func candidateModelDirectories() -> [URL] {
        var dirs: [URL] = []
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            dirs.append(docs.appendingPathComponent("LocalModels/owlv2", isDirectory: true))
        }
        if let bundleDir = Bundle.main.resourceURL?.appendingPathComponent("owlv2", isDirectory: true) {
            dirs.append(bundleDir)
        }
        return dirs
    }

    private func loadSynchronously() {
        let fm = FileManager.default
        var foundDir: URL?
        var foundModelURL: URL?

        for dir in candidateModelDirectories() {
            let compiled = dir.appendingPathComponent("OWLv2VisionBox.mlmodelc")
            let pkg = dir.appendingPathComponent("OWLv2VisionBox.mlpackage")
            let vocab = dir.appendingPathComponent("owlv2_vocab.json")
            let bin = dir.appendingPathComponent("owlv2_queries.bin")
            guard fm.fileExists(atPath: vocab.path), fm.fileExists(atPath: bin.path) else { continue }
            if fm.fileExists(atPath: compiled.path) {
                foundDir = dir
                foundModelURL = compiled
                break
            } else if fm.fileExists(atPath: pkg.path) {
                foundDir = dir
                foundModelURL = pkg
                break
            }
        }

        guard let dir = foundDir, let modelURL = foundModelURL else {
            notifyState(ready: false, desc: "未发现 OWL-v2 模型文件")
            return
        }

        do {
            let start = CFAbsoluteTimeGetCurrent()
            // 1. 解析中文-英文向量词表
            let vocabData = try Data(contentsOf: dir.appendingPathComponent("owlv2_vocab.json"))
            let vocab = try JSONDecoder().decode(VocabFile.self, from: vocabData)

            // 2. 读取 FP32 静态查询矩阵（header: uint32 numQueries, uint32 embedDim）
            let binData = try Data(contentsOf: dir.appendingPathComponent("owlv2_queries.bin"))
            guard binData.count >= 8 else {
                notifyState(ready: false, desc: "OWL-v2 向量表损坏")
                return
            }
            let header = binData.withUnsafeBytes { raw -> (Int, Int) in
                let k = Int(raw.load(fromByteOffset: 0, as: UInt32.self))
                let d = Int(raw.load(fromByteOffset: 4, as: UInt32.self))
                return (k, d)
            }
            let expectedBytes = 8 + header.0 * header.1 * MemoryLayout<Float>.size
            guard binData.count >= expectedBytes else {
                notifyState(ready: false, desc: "OWL-v2 向量表长度异常")
                return
            }
            var floats = [Float](repeating: 0, count: header.0 * header.1)
            binData.subdata(in: 8 ..< expectedBytes).withUnsafeBytes { raw in
                let src = raw.bindMemory(to: Float.self)
                for i in 0 ..< floats.count {
                    floats[i] = src[i]
                }
            }

            // 3. 加载预编译 CoreML 模型（优先走 Apple Neural Engine ANE + GPU！）
            let finalURL: URL
            if modelURL.pathExtension == "mlpackage" {
                finalURL = try MLModel.compileModel(at: modelURL)
            } else {
                finalURL = modelURL
            }
            let config = MLModelConfiguration()
            config.computeUnits = .all
            let model = try MLModel(contentsOf: finalURL, configuration: config)

            self.mlModel = model
            self.entries = vocab.entries
            self.inputSize = vocab.input_size
            self.numPatches = vocab.num_patches
            self.numQueries = header.0
            self.embedDim = header.1
            self.queryEmbeddings = floats

            let loadMs = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            print("[BlindRadar] READY OWLv2 CoreML ANE queries=\(header.0) classes=\(vocab.entries.count) loadMs=\(loadMs)")
            notifyState(ready: true, desc: "OWL-v2 ANE 就绪（\(vocab.entries.count)类·\(loadMs)ms）")
        } catch {
            print("[BlindRadar] FAILED OWLv2 load err=\(error)")
            notifyState(ready: false, desc: "OWL-v2 加载失败：\(error.localizedDescription)")
        }
    }

    private func notifyState(ready: Bool, desc: String) {
        self.isReady = ready
        self.statusDescription = desc
        DispatchQueue.main.async { [weak self] in
            self?.onReadyStateChanged?(ready, desc)
        }
    }

    /// 查找中文目标是否命中内置 200+ 开放词表（未命中的生僻词自动回退到 Qwen3.5）
    func supports(target: String) -> Bool {
        guard isReady else { return false }
        return matchEntry(for: target) != nil
    }

    private func matchEntry(for target: String) -> VocabFile.Entry? {
        let q = target.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return nil }
        // 1. 精确命中 canonical 或 alias（包括 1 字精准词如“锅/碗/门/床/鞋/车/书/笔”）
        if let exact = entries.first(where: { entry in
            entry.canonical.lowercased() == q || entry.aliases.contains(where: { $0.lowercased() == q })
        }) {
            return exact
        }
        // 2. 多字包含匹配（仅允许 >= 2 字别名互相包含，严防单字“门/车/包/灯”误劫持无关多字新词！）
        guard q.count >= 2 else { return nil }
        var best: (entry: VocabFile.Entry, matchLen: Int)?
        for entry in entries {
            for alias in entry.aliases where alias.count >= 2 {
                let a = alias.lowercased()
                if q.contains(a) || a.contains(q) {
                    let scoreLen = min(q.count, a.count)
                    if best == nil || scoreLen > best!.matchLen {
                        best = (entry, scoreLen)
                    }
                }
            }
        }
        return best?.entry
    }

    /// 极速单次前向定位（CoreML ANE + Accelerate BLAS，0 自回归，0 裁切全图！）
    func detectTarget(
        target: String,
        pixelBuffer: CVPixelBuffer,
        minScore: Float = 0.14
    ) async -> DetectionHit? {
        guard isReady, let entry = matchEntry(for: target) else { return nil }

        return await withCheckedContinuation { continuation in
            inferQueue.async { [weak self] in
                guard let self = self else {
                    continuation.resume(returning: nil)
                    return
                }
                let hit = self.runDetectionSync(target: target, entry: entry, pixelBuffer: pixelBuffer, minScore: minScore)
                continuation.resume(returning: hit)
            }
        }
    }

    private func runDetectionSync(
        target: String,
        entry: VocabFile.Entry,
        pixelBuffer: CVPixelBuffer,
        minScore: Float
    ) -> DetectionHit? {
        guard let model = mlModel else { return nil }
        let start = CFAbsoluteTimeGetCurrent()

        guard let (paddedBuf, activeW, activeH) = makePadded960PixelBuffer(from: pixelBuffer) else {
            return nil
        }

        do {
            let inputFeature = try MLDictionaryFeatureProvider(dictionary: [
                "image": MLFeatureValue(pixelBuffer: paddedBuf)
            ])
            let output = try model.prediction(from: inputFeature)

            guard let boxesArr = output.featureValue(for: "pred_boxes")?.multiArrayValue,
                  let embedsArr = output.featureValue(for: "image_class_embeds")?.multiArrayValue,
                  let scaleArr = output.featureValue(for: "logit_scale")?.multiArrayValue,
                  let shiftArr = output.featureValue(for: "logit_shift")?.multiArrayValue else {
                return nil
            }
            let objArr = output.featureValue(for: "objectness_logits")?.multiArrayValue

            let nPatches = numPatches
            let dim = embedDim

            let posIds = entry.pos_indices
            let negIds = entry.neg_indices
            let activeIds = posIds + negIds
            let m = activeIds.count
            guard m > 0 else { return nil }

            // 组装当前目标 + 硬负样本的查询矩阵 Q: [m, dim]
            var qMat = [Float](repeating: 0, count: m * dim)
            for (row, qIdx) in activeIds.enumerated() {
                guard qIdx >= 0 && qIdx < numQueries else { continue }
                let srcOffset = qIdx * dim
                let dstOffset = row * dim
                for d in 0 ..< dim {
                    qMat[dstOffset + d] = queryEmbeddings[srcOffset + d]
                }
            }

            // 读取连续 Float32 视图并调用 Apple Accelerate cblas_sgemm：[3600, 512] × [m, 512]^T -> [3600, m]（~0.2ms!）
            let embedsF = extractFloat32Array(embedsArr, expectedCount: nPatches * dim)
            let boxesF = extractFloat32Array(boxesArr, expectedCount: nPatches * 4)
            let scaleF = extractFloat32Array(scaleArr, expectedCount: nPatches)
            let shiftF = extractFloat32Array(shiftArr, expectedCount: nPatches)
            let objF = objArr.map { extractFloat32Array($0, expectedCount: nPatches) }

            var dots = [Float](repeating: 0, count: nPatches * m)
            embedsF.withUnsafeBufferPointer { aPtr in
                qMat.withUnsafeBufferPointer { bPtr in
                    dots.withUnsafeMutableBufferPointer { cPtr in
                        cblas_sgemm(
                            CblasRowMajor,
                            CblasNoTrans,
                            CblasTrans,
                            Int32(nPatches),
                            Int32(m),
                            Int32(dim),
                            1.0,
                            aPtr.baseAddress!,
                            Int32(dim),
                            bPtr.baseAddress!,
                            Int32(dim),
                            0.0,
                            cPtr.baseAddress!,
                            Int32(m)
                        )
                    }
                }
            }

            let posCount = posIds.count
            var bestIdx = -1
            var bestPosProb: Float = 0
            var bestNegProb: Float = 0
            var bestObjProb: Float = 0
            var bestRect: CGRect = .zero

            let invW = 1.0 / activeW
            let invH = 1.0 / activeH

            for i in 0 ..< nPatches {
                let rowBase = i * m
                let sc = scaleF[i]
                let sh = shiftF[i]

                // 正样本最高分
                var maxPosLogit: Float = -1e9
                for p in 0 ..< posCount {
                    let logit = (dots[rowBase + p] + sh) * sc
                    if logit > maxPosLogit { maxPosLogit = logit }
                }
                let posProb = sigmoidFast(maxPosLogit)
                if posProb < minScore || posProb <= bestPosProb { continue }

                // 硬负样本最高分（如找鞋时同步看“鞋盒/快递袋”分数，高过正样本则秒拒！）
                var maxNegLogit: Float = -1e9
                if posCount < m {
                    for n in posCount ..< m {
                        let logit = (dots[rowBase + n] + sh) * sc
                        if logit > maxNegLogit { maxNegLogit = logit }
                    }
                }
                let negProb = (posCount < m) ? sigmoidFast(maxNegLogit) : 0.0
                if negProb > posProb * 1.08 && negProb >= 0.18 {
                    continue
                }

                // 还原至完整竖屏 0..1 归一化坐标（绝不裁切，只去除右侧 960×960 灰边 padding）
                let bBase = i * 4
                let cx = boxesF[bBase] * invW
                let cy = boxesF[bBase + 1] * invH
                let bw = boxesF[bBase + 2] * invW
                let bh = boxesF[bBase + 3] * invH

                guard cx >= 0.01, cx <= 0.99, cy >= 0.01, cy <= 0.99 else { continue }
                guard bw >= 0.018, bh >= 0.018, (bw * bh) <= 0.90 else { continue }

                let x1 = max(0.0, min(1.0, CGFloat(cx - bw * 0.5)))
                let y1 = max(0.0, min(1.0, CGFloat(cy - bh * 0.5)))
                let x2 = max(0.0, min(1.0, CGFloat(cx + bw * 0.5)))
                let y2 = max(0.0, min(1.0, CGFloat(cy + bh * 0.5)))
                let rw = x2 - x1
                let rh = y2 - y1
                guard rw >= 0.018, rh >= 0.018 else { continue }

                bestIdx = i
                bestPosProb = posProb
                bestNegProb = negProb
                bestObjProb = objF.map { sigmoidFast($0[i]) } ?? posProb
                bestRect = CGRect(x: x1, y: y1, width: rw, height: rh)
            }

            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            let dims = "\(inputSize)²全图·ANE"
            guard bestIdx >= 0 else {
                // 返回一个未命中占位信息供上层记录真实帧率与耗时！
                return DetectionHit(
                    normalizedRect: .zero,
                    label: target,
                    score: 0,
                    hardNegScore: 0,
                    objectnessScore: 0,
                    latencyMs: ms,
                    inputSizeDesc: dims,
                    embedding: []
                )
            }

            // 提取最佳候选格子的 512 维视觉特征并做 L2 归一化（2 KB 向量，供本地与 Cloudflare 纠错去重）
            var rawEmbed = [Float](repeating: 0, count: dim)
            let eBase = bestIdx * dim
            var normSq: Float = 0
            for d in 0 ..< dim {
                let v = embedsF[eBase + d]
                rawEmbed[d] = v
                normSq += v * v
            }
            let norm = sqrt(normSq)
            if norm > 1e-6 {
                let inv = 1.0 / norm
                for d in 0 ..< dim { rawEmbed[d] *= inv }
            }

            return DetectionHit(
                normalizedRect: bestRect,
                label: entry.canonical,
                score: bestPosProb,
                hardNegScore: bestNegProb,
                objectnessScore: bestObjProb,
                latencyMs: ms,
                inputSizeDesc: dims,
                embedding: rawEmbed
            )
        } catch {
            print("[BlindRadar] OWLv2 predict error=\(error)")
            return nil
        }
    }

    /// 室外/酒店楼道自动巡航单次 ANE 多目标扫描（~200ms 一次扫齐汽车/电动车/自行车/红绿灯/斑马线/电梯/楼梯/玻璃门/出口/障碍车！）
    func detectCruiseHazards(pixelBuffer: CVPixelBuffer) async -> (hits: [CruiseHazardHit], latencyMs: Int) {
        guard isReady else { return ([], 0) }
        return await withCheckedContinuation { continuation in
            inferQueue.async { [weak self] in
                guard let self = self else {
                    continuation.resume(returning: ([], 0))
                    return
                }
                let res = self.runCruiseHazardsSync(pixelBuffer: pixelBuffer)
                continuation.resume(returning: res)
            }
        }
    }

    private func runCruiseHazardsSync(pixelBuffer: CVPixelBuffer) -> (hits: [CruiseHazardHit], latencyMs: Int) {
        guard let model = mlModel, !queryEmbeddings.isEmpty else { return ([], 0) }
        let start = CFAbsoluteTimeGetCurrent()
        // 向量词表优化（2026-12-29 路测升级）：
        // 1) 按 canonical 去重，避免“电动车/自行车”等别名重复推理；
        // 2) 拆分“石墩 / 护栏 / 排水沟”独立高纯度向量 + 强化斑马线/红绿灯/汽车硬负样本压制；
        // 3) 同步计算 isLargeBlocker（横挡人行道/占画面大篇幅障碍物）供巡航 0.25s 抢先预警！
        let movingTargets: Set<String> = ["汽车", "电动车", "行人"]
        let blockerTargets: Set<String> = ["汽车", "电动车", "护栏", "石墩", "行李推车", "推车"]
        let cruiseTargets: [String] = [
            "汽车", "电动车", "行人",
            "斑马线", "红绿灯", "石墩", "护栏", "排水沟",
            "台阶", "电梯", "安全出口", "自动门", "行李推车"
        ]
        var qRows: [Int] = []
        var seenCanonicals = Set<String>()
        var entryRowRanges: [(entry: VocabFile.Entry, posStart: Int, posCount: Int, negStart: Int, negCount: Int)] = []
        for t in cruiseTargets {
            if let e = matchEntry(for: t), !e.pos_indices.isEmpty, !seenCanonicals.contains(e.canonical) {
                seenCanonicals.insert(e.canonical)
                let ps = qRows.count
                qRows.append(contentsOf: e.pos_indices)
                let ns = qRows.count
                qRows.append(contentsOf: e.neg_indices)
                entryRowRanges.append((e, ps, e.pos_indices.count, ns, e.neg_indices.count))
            }
        }
        guard !qRows.isEmpty, let (paddedBuf, activeW, activeH) = makePadded960PixelBuffer(from: pixelBuffer) else {
            return ([], 0)
        }

        do {
            let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "image": MLFeatureValue(pixelBuffer: paddedBuf)
            ]))
            guard let boxesArr = output.featureValue(for: "pred_boxes")?.multiArrayValue,
                  let embedsArr = output.featureValue(for: "image_class_embeds")?.multiArrayValue,
                  let scaleArr = output.featureValue(for: "logit_scale")?.multiArrayValue,
                  let shiftArr = output.featureValue(for: "logit_shift")?.multiArrayValue else {
                return ([], 0)
            }

            let nPatches = numPatches
            let dim = embedDim
            let m = qRows.count
            var qMat = [Float](repeating: 0, count: m * dim)
            for (row, qIdx) in qRows.enumerated() {
                guard qIdx >= 0 && qIdx < numQueries else { continue }
                let src = qIdx * dim
                let dst = row * dim
                for d in 0 ..< dim { qMat[dst + d] = queryEmbeddings[src + d] }
            }

            let embedsF = extractFloat32Array(embedsArr, expectedCount: nPatches * dim)
            let boxesF = extractFloat32Array(boxesArr, expectedCount: nPatches * 4)
            let scaleF = extractFloat32Array(scaleArr, expectedCount: nPatches)
            let shiftF = extractFloat32Array(shiftArr, expectedCount: nPatches)

            var dots = [Float](repeating: 0, count: nPatches * m)
            embedsF.withUnsafeBufferPointer { aPtr in
                qMat.withUnsafeBufferPointer { bPtr in
                    dots.withUnsafeMutableBufferPointer { cPtr in
                        cblas_sgemm(
                            CblasRowMajor, CblasNoTrans, CblasTrans,
                            Int32(nPatches), Int32(m), Int32(dim),
                            1.0, aPtr.baseAddress!, Int32(dim),
                            bPtr.baseAddress!, Int32(dim),
                            0.0, cPtr.baseAddress!, Int32(m)
                        )
                    }
                }
            }

            let invW = 1.0 / activeW
            let invH = 1.0 / activeH
            var hits: [CruiseHazardHit] = []
            for item in entryRowRanges {
                let isThreat = movingTargets.contains(item.entry.canonical)
                let minScore: Float = isThreat ? 0.30 : 0.36
                var bestIdx = -1
                var bestProb: Float = 0
                var bestRect: CGRect = .zero
                for i in 0 ..< nPatches {
                    let rowBase = i * m
                    let sc = scaleF[i]
                    let sh = shiftF[i]
                    var maxPosLogit: Float = -1e9
                    for p in item.posStart ..< (item.posStart + item.posCount) {
                        let logit = (dots[rowBase + p] + sh) * sc
                        if logit > maxPosLogit { maxPosLogit = logit }
                    }
                    let prob = sigmoidFast(maxPosLogit)
                    if prob < minScore || prob <= bestProb { continue }

                    // 严格硬负样本对比压制（杜绝人字砖路当斑马线、墙面当障碍、门禁黑盒当红绿灯！）
                    if item.negCount > 0 {
                        var maxNegLogit: Float = -1e9
                        for n in item.negStart ..< (item.negStart + item.negCount) {
                            let logit = (dots[rowBase + n] + sh) * sc
                            if logit > maxNegLogit { maxNegLogit = logit }
                        }
                        let negProb = sigmoidFast(maxNegLogit)
                        if negProb >= prob * 0.92 && negProb >= 0.16 {
                            continue
                        }
                    }

                    let bBase = i * 4
                    let cx = boxesF[bBase] * invW
                    let cy = boxesF[bBase + 1] * invH
                    let bw = boxesF[bBase + 2] * invW
                    let bh = boxesF[bBase + 3] * invH
                    guard cx >= 0.02, cx <= 0.98, cy >= 0.02, cy <= 0.98, bw >= 0.03, bh >= 0.03, bw * bh <= 0.85 else { continue }
                    let x1 = max(0.0, min(1.0, CGFloat(cx - bw * 0.5)))
                    let y1 = max(0.0, min(1.0, CGFloat(cy - bh * 0.5)))
                    let x2 = max(0.0, min(1.0, CGFloat(cx + bw * 0.5)))
                    let y2 = max(0.0, min(1.0, CGFloat(cy + bh * 0.5)))
                    bestIdx = i
                    bestProb = prob
                    bestRect = CGRect(x: x1, y: y1, width: x2 - x1, height: y2 - y1)
                }
                if bestIdx >= 0 {
                    let inPath = bestRect.midX >= 0.16 && bestRect.midX <= 0.84 && bestRect.maxY >= 0.32
                    let area = bestRect.width * bestRect.height
                    let isBlocker = blockerTargets.contains(item.entry.canonical)
                        && inPath
                        && (bestRect.width >= 0.34 || area >= 0.13)
                    hits.append(CruiseHazardHit(
                        label: item.entry.canonical,
                        normalizedRect: bestRect,
                        score: bestProb,
                        isMovingThreat: isThreat,
                        isLargeBlocker: isBlocker,
                        embedding: []
                    ))
                }
            }
            hits.sort { $0.score > $1.score }
            let ms = Int((CFAbsoluteTimeGetCurrent() - start) * 1000.0)
            return (hits, ms)
        } catch {
            return ([], 0)
        }
    }

    @inline(__always)
    private func sigmoidFast(_ x: Float) -> Float {
        let clamped = max(-30.0, min(30.0, x))
        return 1.0 / (1.0 + expf(-clamped))
    }

    private func extractFloat32Array(_ arr: MLMultiArray, expectedCount: Int) -> [Float] {
        let count = min(expectedCount, arr.count)
        var result = [Float](repeating: 0, count: expectedCount)
        switch arr.dataType {
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: count)
            result.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.update(from: ptr, count: count)
            }
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: count)
            for i in 0 ..< count {
                result[i] = Float(ptr[i])
            }
        default:
            for i in 0 ..< count {
                result[i] = arr[i].floatValue
            }
        }
        return result
    }

    /// 零裁切 960×960 右下灰边补齐预处理（直接复用单张 CVPixelBuffer，零内存增长！）
    private func makePadded960PixelBuffer(from pixelBuffer: CVPixelBuffer) -> (CVPixelBuffer, Float, Float)? {
        let target = inputSize
        if reusablePixelBuffer == nil {
            var pb: CVPixelBuffer?
            let attrs: [String: Any] = [
                kCVPixelBufferCGImageCompatibilityKey as String: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:]
            ]
            CVPixelBufferCreate(
                kCFAllocatorDefault,
                target,
                target,
                kCVPixelFormatType_32BGRA,
                attrs as CFDictionary,
                &pb
            )
            reusablePixelBuffer = pb
        }
        guard let outBuf = reusablePixelBuffer else { return nil }

        return autoreleasepool {
            let portrait = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
            let w = portrait.extent.width
            let h = portrait.extent.height
            guard w > 16, h > 16 else { return nil }

            let side = max(w, h)
            let scale = CGFloat(target) / side
            let scaledW = w * scale
            let scaledH = h * scale
            // CoreImage 左下为原点：把缩放图放在画布左上角 (x=0, y=target - scaledH)，完全匹配 PIL/OWLv2 右下灰边补齐！
            let ty = CGFloat(target) - scaledH
            let placed = portrait
                .transformed(by: CGAffineTransform(translationX: -portrait.extent.minX, y: -portrait.extent.minY))
                .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                .transformed(by: CGAffineTransform(translationX: 0, y: ty))

            let canvasRect = CGRect(x: 0, y: 0, width: target, height: target)
            let bg = grayBackground.cropped(to: canvasRect)
            let composited = placed.composited(over: bg).cropped(to: canvasRect)

            ciContext.render(composited, to: outBuf, bounds: canvasRect, colorSpace: srgbColorSpace)
            return (outBuf, Float(w / side), Float(h / side))
        }
    }
}
