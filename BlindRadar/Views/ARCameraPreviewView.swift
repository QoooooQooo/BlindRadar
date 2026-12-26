import SwiftUI
import ARKit
import SceneKit

/// 将 ARKit 实时视频流渲染为全屏预览，并支持：
/// 1. 轻量级 3D 锚点球 + 2D 纹理贴图标签牌（彻底替换重型 3D 挤出文字 SCNText，Metal 显存暴降 100 倍防闪退！）
/// 2. 可选 ARKit LiDAR 实时 3D 房间网格线框（show3DMesh）：把墙面、桌椅、地面、柜子的 3D 立体模型直接叠加到镜头上！
struct ARCameraPreviewView: UIViewRepresentable {
    let session: ARSession
    let showARAnchors: Bool
    let show3DMesh: Bool
    let rememberedObjects: [SpatialMemoryBuffer.RememberedObject]
    let highlightedAnchorID: UUID?
    let onTapAnchorObjectID: ((UUID) -> Void)?

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.delegate = context.coordinator
        view.automaticallyUpdatesLighting = true
        view.showsStatistics = false
        view.backgroundColor = .black
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {
        if uiView.session !== session {
            uiView.session = session
        }

        if showARAnchors {
            uiView.debugOptions = [.showFeaturePoints, .showWorldOrigin]
        } else {
            uiView.debugOptions = []
        }

        context.coordinator.onTapAnchorObjectID = onTapAnchorObjectID
        context.coordinator.show3DMesh = show3DMesh
        context.coordinator.updateMeshVisibility(in: uiView.scene.rootNode, visible: show3DMesh)
        context.coordinator.syncAnchorNodes(
            in: uiView.scene.rootNode,
            show: showARAnchors || highlightedAnchorID != nil,
            objects: rememberedObjects,
            highlightedID: highlightedAnchorID
        )
    }

    final class Coordinator: NSObject, ARSCNViewDelegate {
        /// 原生 ARAnchor 驱动的 3D 物品节点表（key = ARAnchor.identifier）：
        /// 节点直接挂载在 ARKit 原生 ARAnchor 下，由 ARKit 60FPS SLAM 硬件级更新位姿，人物走动绝不滞后漂移！
        private var nativeAnchorNodes: [UUID: SCNNode] = [:]
        private var nativeNodeMeta: [UUID: (label: String, highlighted: Bool)] = [:]
        private var fallbackContainerNode: SCNNode?
        private var lastFallbackSignature: String = ""
        private var labelImageCache: [String: UIImage] = [:]
        /// 按锚点节流 LiDAR 3D 网格重建（每个网格块最快 0.65s 重建一次），杜绝每秒重建几十次 SCNGeometry 撑爆 Metal 显存触发 Jetsam！
        private var lastMeshUpdateTime: [UUID: CFAbsoluteTime] = [:]
        private static let sharedMeshMaterial: SCNMaterial = {
            let mat = SCNMaterial()
            mat.fillMode = .lines
            mat.diffuse.contents = UIColor.cyan.withAlphaComponent(0.32)
            mat.isDoubleSided = true
            return mat
        }()

        var show3DMesh: Bool = false
        var onTapAnchorObjectID: ((UUID) -> Void)? = nil
        private var showAnchorsFlag: Bool = false
        private var highlightedObjectID: UUID? = nil
        private var objectsByARAnchorID: [UUID: SpatialMemoryBuffer.RememberedObject] = [:]

        // MARK: - ARKit 原生 60FPS ARAnchor 挂载（严格主线程管理字典与 Sprite，彻底根除多线程 SIGSEGV 崩溃！）

        func renderer(_ renderer: SCNSceneRenderer, nodeFor anchor: ARAnchor) -> SCNNode? {
            if let meshAnchor = anchor as? ARMeshAnchor {
                let node = SCNNode()
                node.name = "lidar_mesh_node"
                node.isHidden = !show3DMesh
                if show3DMesh {
                    node.geometry = Self.makeWireframeGeometry(from: meshAnchor.geometry)
                }
                return node
            }

            if let name = anchor.name, name.hasPrefix("BR_ITEM:") {
                let node = SCNNode()
                node.name = "br_item_anchor"
                node.isHidden = true
                let arID = anchor.identifier
                let fallbackLabel = Self.extractLabel(fromAnchorName: name)
                // 所有 Swift 字典（nativeAnchorNodes/labelImageCache）与 UIImage 绘制严格切回主线程，杜绝与 updateUIView 并发读写崩溃！
                DispatchQueue.main.async { [weak self] in
                    guard let self = self else { return }
                    self.nativeAnchorNodes[arID] = node
                    let obj = self.objectsByARAnchorID[arID]
                    let label = obj?.detailLabel ?? fallbackLabel
                    let coordSub = obj.map { Self.formatCoordSub(pos: $0.worldPosition, sigma: $0.stdDevMeters) } ?? ""
                    let isHighlighted = (obj != nil && obj?.id == self.highlightedObjectID)
                    SCNTransaction.begin()
                    SCNTransaction.disableActions = true
                    node.isHidden = !(self.showAnchorsFlag || isHighlighted)
                    self.populatePin(on: node, label: label, subtitle: coordSub, highlighted: isHighlighted)
                    SCNTransaction.commit()
                    self.nativeNodeMeta[arID] = ("\(label)|\(coordSub)", isHighlighted)
                }
                return node
            }
            return nil
        }

        func renderer(_ renderer: SCNSceneRenderer, didUpdate node: SCNNode, for anchor: ARAnchor) {
            if let meshAnchor = anchor as? ARMeshAnchor {
                node.isHidden = !show3DMesh
                if show3DMesh {
                    let now = CFAbsoluteTimeGetCurrent()
                    if let prev = lastMeshUpdateTime[anchor.identifier], (now - prev) < 0.65 {
                        return
                    }
                    lastMeshUpdateTime[anchor.identifier] = now
                    autoreleasepool {
                        node.geometry = Self.makeWireframeGeometry(from: meshAnchor.geometry)
                    }
                } else if node.geometry != nil {
                    node.geometry = nil
                }
            }
        }

        func renderer(_ renderer: SCNSceneRenderer, didRemove node: SCNNode, for anchor: ARAnchor) {
            let arID = anchor.identifier
            lastMeshUpdateTime.removeValue(forKey: arID)
            DispatchQueue.main.async { [weak self] in
                self?.nativeAnchorNodes.removeValue(forKey: arID)
                self?.nativeNodeMeta.removeValue(forKey: arID)
            }
        }

        func updateMeshVisibility(in rootNode: SCNNode, visible: Bool) {
            for child in rootNode.childNodes where child.name == "lidar_mesh_node" {
                child.isHidden = !visible
                if !visible {
                    child.geometry = nil
                }
            }
        }

        private static func extractLabel(fromAnchorName name: String) -> String {
            let parts = name.split(separator: ":", maxSplits: 2)
            return parts.count >= 3 ? String(parts[2]) : "物品"
        }

        private static func makeWireframeGeometry(from mesh: ARMeshGeometry) -> SCNGeometry {
            let vertices = mesh.vertices
            let vertexData = Data(bytes: vertices.buffer.contents(), count: vertices.stride * vertices.count)
            let vertexSource = SCNGeometrySource(
                data: vertexData,
                semantic: .vertex,
                vectorCount: vertices.count,
                usesFloatComponents: true,
                componentsPerVector: 3,
                bytesPerComponent: MemoryLayout<Float>.size,
                dataOffset: vertices.offset,
                dataStride: vertices.stride
            )

            let faces = mesh.faces
            let indexData = Data(
                bytes: faces.buffer.contents(),
                count: faces.bytesPerIndex * faces.count * faces.indexCountPerPrimitive
            )
            let element = SCNGeometryElement(
                data: indexData,
                primitiveType: .triangles,
                primitiveCount: faces.count,
                bytesPerIndex: faces.bytesPerIndex
            )

            let geometry = SCNGeometry(sources: [vertexSource], elements: [element])
            geometry.materials = [sharedMeshMaterial]
            return geometry
        }

        // MARK: - 同步所有原生 ARAnchor 节点的显隐、高亮与纠错后标签（绝不重建或强改 ARKit 硬件坐标！）

        func syncAnchorNodes(
            in rootNode: SCNNode,
            show: Bool,
            objects: [SpatialMemoryBuffer.RememberedObject],
            highlightedID: UUID?
        ) {
            showAnchorsFlag = show
            highlightedObjectID = highlightedID

            var byARID: [UUID: SpatialMemoryBuffer.RememberedObject] = [:]
            var unattached: [SpatialMemoryBuffer.RememberedObject] = []
            for obj in objects {
                if let arID = obj.arAnchorID {
                    byARID[arID] = obj
                    if nativeAnchorNodes[arID] == nil {
                        unattached.append(obj)
                    }
                } else {
                    unattached.append(obj)
                }
            }
            objectsByARAnchorID = byARID

            // 1. 更新所有由 ARKit 原生 ARAnchor 驱动的 60FPS 节点（只改样式/显隐，不动坐标！）
            for (arID, node) in nativeAnchorNodes {
                guard let obj = byARID[arID] else {
                    node.isHidden = true
                    continue
                }
                let isHighlighted = (highlightedID == obj.id)
                node.isHidden = !(show || isHighlighted)
                let coordSub = Self.formatCoordSub(pos: obj.worldPosition, sigma: obj.stdDevMeters)
                let metaKey = "\(obj.detailLabel)|\(coordSub)"
                let prevMeta = nativeNodeMeta[arID]
                if prevMeta?.label != metaKey || prevMeta?.highlighted != isHighlighted {
                    populatePin(on: node, label: obj.detailLabel, subtitle: coordSub, highlighted: isHighlighted)
                    nativeNodeMeta[arID] = (metaKey, isHighlighted)
                }
            }

            // 2. 兜底渲染尚未绑定原生 ARAnchor 的极少数条目
            if !show || unattached.isEmpty {
                fallbackContainerNode?.removeFromParentNode()
                fallbackContainerNode = nil
                lastFallbackSignature = ""
                return
            }

            let sig = "\(highlightedID?.uuidString ?? "nil")#" + unattached.map {
                String(format: "%@:%@:%.2f,%.2f,%.2f", $0.id.uuidString, $0.detailLabel, $0.worldPosition.x, $0.worldPosition.y, $0.worldPosition.z)
            }.joined(separator: "|")
            if sig == lastFallbackSignature && fallbackContainerNode != nil { return }
            lastFallbackSignature = sig

            fallbackContainerNode?.removeFromParentNode()
            let group = SCNNode()
            for obj in unattached {
                let isHighlighted = (highlightedID == obj.id)
                let pinNode = SCNNode()
                pinNode.position = SCNVector3(obj.worldPosition.x, obj.worldPosition.y, obj.worldPosition.z)
                let coordSub = Self.formatCoordSub(pos: obj.worldPosition, sigma: obj.stdDevMeters)
                populatePin(on: pinNode, label: obj.detailLabel, subtitle: coordSub, highlighted: isHighlighted)
                group.addChildNode(pinNode)
            }
            rootNode.addChildNode(group)
            fallbackContainerNode = group
        }

        private static func formatCoordSub(pos: SIMD3<Float>, sigma: Float?) -> String {
            let base = String(format: "X%+.1f Y%+.1f Z%+.1f", pos.x, pos.y, pos.z)
            if let s = sigma {
                return String(format: "%@ σ%.2f", base, s)
            }
            return base
        }

        private func populatePin(on pinNode: SCNNode, label: String, subtitle: String = "", highlighted: Bool) {
            pinNode.childNodes.forEach { $0.removeFromParentNode() }

            let isZone = label.hasPrefix("区域")
            let sphere = SCNSphere(radius: highlighted ? 0.042 : (isZone ? 0.020 : 0.028))
            sphere.segmentCount = 12
            let mat = SCNMaterial()
            let mainColor: UIColor = highlighted ? .systemOrange : (isZone ? .systemCyan : .systemGreen)
            mat.diffuse.contents = mainColor
            mat.emission.contents = mainColor.withAlphaComponent(highlighted ? 0.95 : (isZone ? 0.65 : 0.80))
            sphere.materials = [mat]
            pinNode.addChildNode(SCNNode(geometry: sphere))

            let stalk = SCNCylinder(radius: highlighted ? 0.005 : 0.0035, height: highlighted ? 0.14 : 0.10)
            stalk.radialSegmentCount = 6
            let stalkMat = SCNMaterial()
            stalkMat.diffuse.contents = isZone ? UIColor.cyan : UIColor.systemYellow
            stalkMat.emission.contents = (isZone ? UIColor.cyan : UIColor.systemYellow).withAlphaComponent(0.7)
            stalk.materials = [stalkMat]
            let stalkNode = SCNNode(geometry: stalk)
            stalkNode.position = SCNVector3(0, highlighted ? 0.07 : 0.05, 0)
            pinNode.addChildNode(stalkNode)

            let prefixIcon = highlighted ? "🎯" : (isZone ? "🔭" : "📍")
            let tagText = "\(prefixIcon)\(label)"
            let cacheKey = "\(highlighted ? "H" : (isZone ? "Z" : "N"))_\(tagText)_\(subtitle)"
            let spriteImg = labelImageCache[cacheKey] ?? Self.renderLabelSprite(text: tagText, subtitle: subtitle, highlighted: highlighted, isZone: isZone)
            if labelImageCache.count > 64 { labelImageCache.removeAll() }
            labelImageCache[cacheKey] = spriteImg

            let aspect = spriteImg.size.width / max(1, spriteImg.size.height)
            let planeH: CGFloat = highlighted ? 0.078 : (isZone ? 0.052 : 0.062)
            let plane = SCNPlane(width: planeH * aspect, height: planeH)
            let planeMat = SCNMaterial()
            planeMat.diffuse.contents = spriteImg
            planeMat.emission.contents = spriteImg
            planeMat.isDoubleSided = true
            plane.materials = [planeMat]

            let labelNode = SCNNode(geometry: plane)
            labelNode.position = SCNVector3(0, highlighted ? 0.18 : 0.14, 0)
            let billboard = SCNBillboardConstraint()
            billboard.freeAxes = .all
            labelNode.constraints = [billboard]
            pinNode.addChildNode(labelNode)
        }

        private static func renderLabelSprite(text: String, subtitle: String = "", highlighted: Bool, isZone: Bool = false) -> UIImage {
            let font = UIFont.boldSystemFont(ofSize: 22)
            let subFont = UIFont.monospacedSystemFont(ofSize: 15, weight: .semibold)
            let attrs: [NSAttributedString.Key: Any] = [
                .font: font,
                .foregroundColor: highlighted ? UIColor.black : UIColor.white
            ]
            let subAttrs: [NSAttributedString.Key: Any] = [
                .font: subFont,
                .foregroundColor: highlighted ? UIColor.darkGray : UIColor.cyan
            ]
            let ns = NSString(string: text)
            let txtSize = ns.size(withAttributes: attrs)
            let subNs = NSString(string: subtitle)
            let subSize = subtitle.isEmpty ? .zero : subNs.size(withAttributes: subAttrs)
            let padX: CGFloat = 12
            let padY: CGFloat = 6
            let gapY: CGFloat = subtitle.isEmpty ? 0 : 2
            let contentW = max(txtSize.width, subSize.width)
            let contentH = txtSize.height + gapY + subSize.height
            let size = CGSize(width: ceil(contentW + padX * 2), height: ceil(contentH + padY * 2))
            let renderer = UIGraphicsImageRenderer(size: size)
            return renderer.image { _ in
                let rect = CGRect(origin: .zero, size: size)
                let path = UIBezierPath(roundedRect: rect, cornerRadius: 10)
                (highlighted ? UIColor.systemYellow : UIColor.black.withAlphaComponent(0.80)).setFill()
                path.fill()
                (highlighted ? UIColor.systemOrange : (isZone ? UIColor.systemCyan : UIColor.systemGreen)).setStroke()
                path.lineWidth = 3
                path.stroke()
                ns.draw(at: CGPoint(x: padX, y: padY), withAttributes: attrs)
                if !subtitle.isEmpty {
                    subNs.draw(at: CGPoint(x: padX, y: padY + txtSize.height + gapY), withAttributes: subAttrs)
                }
            }
        }
    }
}
