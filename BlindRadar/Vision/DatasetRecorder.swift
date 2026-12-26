import Foundation
import CoreImage
import CoreVideo
import UIKit
import simd

/// Phase 0 (P0.8) 原始无标注居家数据集采集器：
/// 以 2 FPS 静默录制 1280px 竖屏高清原图 JPEG + 完整 6DoF 位姿/内参/真实 floorY JSON + 原始 256×192 Float32 深度图，
/// 保存在 Documents/Dataset/session_YYYYMMDD_HHmmss/（可通过 Finder / 文件 App / devicectl 一键导出），
/// 为 Phase 1 YOLO-World / CoreML 离线评测与 Phase 2 居家精调提供零标注污染的真机数据！
final class DatasetRecorder {

    struct FrameMetadata: Codable {
        let frameIndex: Int
        let timestamp: TimeInterval
        let imageFile: String
        let depthFile: String?
        let depthWidth: Int
        let depthHeight: Int
        let portraitWidth: Int
        let portraitHeight: Int
        let sensorWidth: Int
        let sensorHeight: Int
        let pitchDegrees: Float
        let floorY: Float?
        let meanLuma: Float
        /// 列主序 16 元素 ARKit cameraTransform
        let cameraTransform: [Float]
        /// 列主序 9 元素 ARKit cameraIntrinsics
        let cameraIntrinsics: [Float]
    }

    struct SessionManifest: Codable {
        let sessionID: String
        let startedAtISO: String
        var stoppedAtISO: String?
        var frameCount: Int
        let targetFPS: Double
        let longSidePx: Int
    }

    var onFrameCountChanged: ((Int) -> Void)?

    private let stateLock = NSLock()
    private let ioQueue = DispatchQueue(label: "com.jack.blindradar.datasetIO", qos: .utility)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var _isRecording: Bool = false
    private var isWritingFrame: Bool = false
    private var lastCaptureTime: CFAbsoluteTime = 0
    private var frameCounter: Int = 0
    private var sessionDir: URL?
    private var currentManifest: SessionManifest?

    private let minIntervalSec: CFAbsoluteTime = 0.50 // 2 FPS
    private let maxFramesPerSession: Int = 1200       // 最长 10 分钟（~200MB 安全上限）
    private let targetLongSide: CGFloat = 1280

    var isRecording: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _isRecording
    }

    var recordedCount: Int {
        stateLock.lock()
        defer { stateLock.unlock() }
        return frameCounter
    }

    var currentSessionFolderName: String? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return sessionDir?.lastPathComponent
    }

    /// 开始一个新的原始数据采集会话，返回会话文件夹名
    @discardableResult
    func startSession() -> String? {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        // 磁盘空间护盾：至少保留 800MB 可用空间
        if let vals = try? docs.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let avail = vals.volumeAvailableCapacityForImportantUsage,
           avail < 800_000_000 {
            return nil
        }

        let fmt = DateFormatter()
        fmt.dateFormat = "yyyyMMdd_HHmmss"
        let sid = "session_\(fmt.string(from: Date()))"
        let root = docs.appendingPathComponent("Dataset", isDirectory: true)
        let dir = root.appendingPathComponent(sid, isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        } catch {
            print("[DatasetRecorder] 创建目录失败: \(error.localizedDescription)")
            return nil
        }

        let manifest = SessionManifest(
            sessionID: sid,
            startedAtISO: ISO8601DateFormatter().string(from: Date()),
            stoppedAtISO: nil,
            frameCount: 0,
            targetFPS: 2.0,
            longSidePx: Int(targetLongSide)
        )

        stateLock.lock()
        sessionDir = dir
        currentManifest = manifest
        frameCounter = 0
        lastCaptureTime = 0
        isWritingFrame = false
        _isRecording = true
        stateLock.unlock()

        writeManifestAsync(manifest, to: dir)
        DispatchQueue.main.async { [weak self] in
            self?.onFrameCountChanged?(0)
        }
        return sid
    }

    /// 停止录制并落盘 session_meta.json，返回总帧数与文件夹名
    @discardableResult
    func stopSession() -> (frameCount: Int, folderName: String?) {
        stateLock.lock()
        let wasRecording = _isRecording
        _isRecording = false
        let count = frameCounter
        let dir = sessionDir
        var manifest = currentManifest
        stateLock.unlock()

        if wasRecording, let dir = dir, var m = manifest {
            m.frameCount = count
            m.stoppedAtISO = ISO8601DateFormatter().string(from: Date())
            manifest = m
            writeManifestAsync(m, to: dir)
        }
        return (count, dir?.lastPathComponent)
    }

    /// 在 ARKit 后台回调线程直接调用（同步脱离 ARFrame，异步编码写盘，零阻塞主线程、零积压缓冲池！）
    func recordFrameIfNeeded(packet: CameraFramePacket) {
        let now = CFAbsoluteTimeGetCurrent()
        stateLock.lock()
        guard _isRecording,
              !isWritingFrame,
              frameCounter < maxFramesPerSession,
              (now - lastCaptureTime) >= minIntervalSec,
              let dir = sessionDir else {
            stateLock.unlock()
            return
        }
        isWritingFrame = true
        lastCaptureTime = now
        let nextIndex = frameCounter + 1
        stateLock.unlock()

        // 1. 同步剥离 1280px 竖屏 CGImage 与原始 Float32 深度字节数组，确保 ARFrame 立刻归还系统缓冲池！
        var detachedCG: CGImage?
        var portraitW = 0
        var portraitH = 0
        autoreleasepool {
            let ci = CIImage(cvPixelBuffer: packet.pixelBuffer).oriented(.right)
            let extent = ci.extent
            guard extent.width > 1, extent.height > 1 else { return }
            let scale = min(1.0, targetLongSide / max(extent.width, extent.height))
            let scaled = scale < 0.999 ? ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) : ci
            let renderRect = scaled.extent.integral
            detachedCG = ciContext.createCGImage(scaled, from: renderRect)
            portraitW = Int(renderRect.width)
            portraitH = Int(renderRect.height)
        }

        let depthBlob = Self.copyDepthFloat32Data(from: packet.depthMap)
        let tMat = Self.flatten(packet.cameraTransform)
        let kMat = Self.flatten(packet.cameraIntrinsics)
        let timestamp = packet.timestamp
        let sensorW = Int(packet.imageResolution.width)
        let sensorH = Int(packet.imageResolution.height)
        let pitchDeg = packet.pitchDegrees
        let floorY = packet.floorY
        let meanLuma = packet.meanLuma

        guard let cgImage = detachedCG else {
            stateLock.lock()
            isWritingFrame = false
            stateLock.unlock()
            return
        }

        // 2. 异步 JPEG 压缩与落盘（低优先级 IO 队列）
        ioQueue.async { [weak self] in
            guard let self = self else { return }
            defer {
                self.stateLock.lock()
                self.isWritingFrame = false
                self.stateLock.unlock()
            }

            let stem = String(format: "frame_%05d", nextIndex)
            let imgName = "\(stem).jpg"
            let jsonName = "\(stem).json"
            let depthName: String? = depthBlob != nil ? "\(stem).depth.bin" : nil

            autoreleasepool {
                let uiImg = UIImage(cgImage: cgImage)
                if let jpeg = uiImg.jpegData(compressionQuality: 0.88) {
                    try? jpeg.write(to: dir.appendingPathComponent(imgName), options: .atomic)
                }
            }

            if let dBlob = depthBlob, let dName = depthName {
                try? dBlob.data.write(to: dir.appendingPathComponent(dName), options: .atomic)
            }

            let meta = FrameMetadata(
                frameIndex: nextIndex,
                timestamp: timestamp,
                imageFile: imgName,
                depthFile: depthName,
                depthWidth: depthBlob?.width ?? 0,
                depthHeight: depthBlob?.height ?? 0,
                portraitWidth: portraitW,
                portraitHeight: portraitH,
                sensorWidth: sensorW,
                sensorHeight: sensorH,
                pitchDegrees: pitchDeg,
                floorY: floorY,
                meanLuma: meanLuma,
                cameraTransform: tMat,
                cameraIntrinsics: kMat
            )

            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let metaData = try? enc.encode(meta) {
                try? metaData.write(to: dir.appendingPathComponent(jsonName), options: .atomic)
            }

            self.stateLock.lock()
            self.frameCounter = nextIndex
            if var m = self.currentManifest {
                m.frameCount = nextIndex
                self.currentManifest = m
            }
            let reachedLimit = (nextIndex >= self.maxFramesPerSession)
            self.stateLock.unlock()

            if reachedLimit {
                _ = self.stopSession()
            }

            DispatchQueue.main.async { [weak self] in
                self?.onFrameCountChanged?(nextIndex)
            }
        }
    }

    private func writeManifestAsync(_ manifest: SessionManifest, to dir: URL) {
        ioQueue.async {
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let data = try? enc.encode(manifest) {
                try? data.write(to: dir.appendingPathComponent("session_meta.json"), options: .atomic)
            }
        }
    }

    private static func copyDepthFloat32Data(from depthMap: CVPixelBuffer?) -> (data: Data, width: Int, height: Int)? {
        guard let dm = depthMap else { return nil }
        CVPixelBufferLockBaseAddress(dm, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(dm, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(dm) else { return nil }

        let w = CVPixelBufferGetWidth(dm)
        let h = CVPixelBufferGetHeight(dm)
        let rowBytes = CVPixelBufferGetBytesPerRow(dm)
        let packedRowBytes = w * MemoryLayout<Float32>.size
        var out = Data(count: packedRowBytes * h)
        out.withUnsafeMutableBytes { dstRaw in
            guard let dstBase = dstRaw.baseAddress else { return }
            for y in 0..<h {
                memcpy(dstBase.advanced(by: y * packedRowBytes), base.advanced(by: y * rowBytes), packedRowBytes)
            }
        }
        return (out, w, h)
    }

    private static func flatten(_ m: simd_float4x4) -> [Float] {
        [
            m.columns.0.x, m.columns.0.y, m.columns.0.z, m.columns.0.w,
            m.columns.1.x, m.columns.1.y, m.columns.1.z, m.columns.1.w,
            m.columns.2.x, m.columns.2.y, m.columns.2.z, m.columns.2.w,
            m.columns.3.x, m.columns.3.y, m.columns.3.z, m.columns.3.w
        ]
    }

    private static func flatten(_ m: simd_float3x3) -> [Float] {
        [
            m.columns.0.x, m.columns.0.y, m.columns.0.z,
            m.columns.1.x, m.columns.1.y, m.columns.1.z,
            m.columns.2.x, m.columns.2.y, m.columns.2.z
        ]
    }
}
