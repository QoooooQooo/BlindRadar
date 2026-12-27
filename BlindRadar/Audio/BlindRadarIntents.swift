import Foundation
import AppIntents

/// Phase 2 系统级快捷指令总线：支持 iPhone 17 Pro 侧边操作按钮（Action Button）与 Siri 免看屏一键盲操
enum BlindRadarIntentAction: Equatable {
    case startVoiceListening
    case findObject(String)
    case readText
    case lookAhead
    case stopAll
}

@MainActor
final class BlindRadarIntentBus {
    static let shared = BlindRadarIntentBus()
    static let didReceiveActionNotification = Notification.Name("BlindRadarIntentBusDidReceiveAction")

    private var pendingAction: BlindRadarIntentAction?

    func dispatch(_ action: BlindRadarIntentAction) {
        pendingAction = action
        NotificationCenter.default.post(name: Self.didReceiveActionNotification, object: nil)
    }

    func consumePendingAction() -> BlindRadarIntentAction? {
        let act = pendingAction
        pendingAction = nil
        return act
    }
}

/// 绑定到 iPhone 侧边操作按钮（Action Button）最顺手的一键语音指令
struct BlindRadarVoiceListenIntent: AppIntent {
    static var title: LocalizedStringResource = "盲人雷达：开始说话"
    static var description = IntentDescription("打开盲人雷达并立刻聆听语音找物或识图指令，推荐绑定到 iPhone 侧边操作按钮。")
    static var openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        BlindRadarIntentBus.shared.dispatch(.startVoiceListening)
        return .result()
    }
}

/// Siri 直接定向找物（如：“嘿 Siri，用盲人雷达找鞋子”）
struct BlindRadarFindObjectIntent: AppIntent {
    static var title: LocalizedStringResource = "盲人雷达：找物品"
    static var description = IntentDescription("打开盲人雷达并立即寻找指定的居家物品。")
    static var openAppWhenRun: Bool = true

    @Parameter(title: "要找的物品", default: "水杯")
    var targetName: String

    @MainActor
    func perform() async throws -> some IntentResult {
        let clean = targetName.trimmingCharacters(in: .whitespacesAndNewlines)
        BlindRadarIntentBus.shared.dispatch(clean.isEmpty ? .startVoiceListening : .findObject(clean))
        return .result()
    }
}

/// Siri / 快捷指令一键高清读字（药盒、快递、包装）
struct BlindRadarReadTextIntent: AppIntent {
    static var title: LocalizedStringResource = "盲人雷达：读文字"
    static var description = IntentDescription("打开盲人雷达并立即识别朗读镜头前的包装、药盒或文字。")
    static var openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        BlindRadarIntentBus.shared.dispatch(.readText)
        return .result()
    }
}

/// Siri / 快捷指令一键看前面
struct BlindRadarLookAheadIntent: AppIntent {
    static var title: LocalizedStringResource = "盲人雷达：看前面"
    static var description = IntentDescription("打开盲人雷达并简短播报镜头前方的关键物体与距离。")
    static var openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        BlindRadarIntentBus.shared.dispatch(.lookAhead)
        return .result()
    }
}

/// 自动注册进 iOS「快捷指令」与「设置 → 操作按钮」的盲人雷达快捷操作
struct BlindRadarAppShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: BlindRadarVoiceListenIntent(),
            phrases: [
                "用\(.applicationName)说话",
                "打开\(.applicationName)找东西",
                "\(.applicationName)听我说"
            ],
            shortTitle: "语音找物",
            systemImageName: "mic.fill"
        )
        AppShortcut(
            intent: BlindRadarReadTextIntent(),
            phrases: [
                "用\(.applicationName)读文字",
                "用\(.applicationName)读包装",
                "用\(.applicationName)读药盒"
            ],
            shortTitle: "高清读字",
            systemImageName: "doc.text.viewfinder"
        )
        AppShortcut(
            intent: BlindRadarLookAheadIntent(),
            phrases: [
                "用\(.applicationName)看前面",
                "\(.applicationName)前面有什么"
            ],
            shortTitle: "看前面",
            systemImageName: "eye.fill"
        )
    }
}
