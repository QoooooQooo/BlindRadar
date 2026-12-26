import Foundation
import CoreVideo
import simd

/// 相机帧完整数据包（含 ARKit 6DoF 位姿、内参、环境亮度与 LiDAR 深度）
struct CameraFramePacket {
    /// 原始像素缓冲
    let pixelBuffer: CVPixelBuffer
    /// LiDAR 深度图（米，Float32）
    let depthMap: CVPixelBuffer?
    /// LiDAR 逐像素置信度图（UInt8：0=低, 1=中, 2=高；用于过滤玻璃反光、天空与远景噪点）
    let confidenceMap: CVPixelBuffer?
    /// 采集时间戳
    let timestamp: TimeInterval
    /// ARKit 相机在世界坐标系中的 6DoF 位姿（用于 30 秒 3D 回头指路 & 陀螺仪俯仰纠偏）
    let cameraTransform: simd_float4x4
    /// 相机内参矩阵（用于 2D 框 + 深度反投影到 3D 世界坐标）
    let cameraIntrinsics: simd_float3x3
    /// 原始画面分辨率（传感器方向）
    let imageResolution: CGSize
    /// 相机上下俯仰角（度）：0° 水平，+90° 朝天，-90° 朝地
    let pitchDegrees: Float
    /// 快速采样平均亮度（0~255，用于自动暗光补光与遮挡判断）
    let meanLuma: Float
    /// 快速采样亮度方差（用于检测手指遮挡镜头）
    let lumaVariance: Float
    /// ARKit ARPlaneAnchor 实测真实地面高度 Y（世界坐标系米；nil 表示尚未检出地面平面）
    let floorY: Float?

    var hasLiDAR: Bool { depthMap != nil }
}

/// 统一的图像来源协议（现在接 iPhone ARKit+LiDAR，未来可无缝插拔 ESP32 蓝牙摄像头）
protocol FrameSource: AnyObject {
    var onFrame: ((CameraFramePacket) -> Void)? { get set }
    func start()
    func stop()
}
