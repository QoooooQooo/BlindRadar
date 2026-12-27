import Foundation

/// 固定语音系统指令解析器（< 1ms 离线解析）：
/// 1. 停 / 停止 / 取消 / 找到了 / 闭嘴  → 最高优先级立刻停止
/// 2. 找XX（如“找杯子”、“找手机”）     → 持续寻物 + 三区避障危险护航
/// 3. 读XX（如“读文字”、“读包装”、“读药盒”） → OCR + 大模型朗读内容
/// 4. 看XX（如“看前面”、“看这个”、“看颜色”） → 单次视觉大模型看画面
/// 5. 实时解说                           → 连续播报前方环境
/// 6. 开灯 / 关灯                         → 控制手机补光灯
/// 7. 极速 / 均衡 / 高清                  → 切换分辨率档位
enum ChineseObjectMap {

    /// 给 Apple SFSpeechRecognizer.contextualStrings 的居家高频词偏置表，直接从声学层避免同音姓氏/生僻字误识
    static let asrContextualHints: [String] = [
        // 厨具与餐具
        "找锅", "锅", "炒锅", "汤锅", "平底锅", "电饭锅", "电饭煲", "高压锅", "砂锅", "炖锅", "蒸锅", "奶锅", "锅盖", "锅铲",
        "碗", "饭碗", "盘子", "碟子", "筷子", "勺子", "汤勺", "叉子", "菜刀", "水果刀", "剪刀", "案板", "砧板", "盆", "洗菜盆",
        "燃气灶", "电磁炉", "微波炉", "烤箱", "空气炸锅", "油烟机", "洗洁精", "酱油", "醋", "食用油", "盐", "调料瓶", "保鲜盒",
        // 饮水与桌面
        "水杯", "杯子", "马克杯", "保温杯", "玻璃杯", "塑料杯", "茶杯", "水壶", "烧水壶", "热水壶", "茶壶", "饮水机", "矿泉水", "大桶水", "桶装水", "大桶矿泉水", "水桶", "水瓶", "瓶子",
        // 开关插座与家电
        "插座", "插排", "排插", "接线板", "插口", "插头", "开关", "灯开关", "台灯", "落地灯",
        "垃圾桶", "废纸篓", "水龙头", "洗手池", "冰箱", "冰柜", "洗衣机", "空调", "风扇", "电风扇", "暖气", "加湿器", "扫地机", "吸尘器", "路由器",
        "电视", "遥控器", "电视遥控器", "空调遥控器", "体重秤", "体脂秤", "电子秤",
        // 穿戴、个护与日用品
        "拖鞋", "鞋子", "运动鞋", "旅游鞋", "皮鞋", "凉鞋", "袜子", "衣服", "外套", "裤子", "帽子", "围巾", "衣架",
        "钥匙", "门钥匙", "车钥匙", "门禁卡", "钱包", "书包", "背包", "雨伞", "折叠伞",
        "药盒", "药瓶", "药片", "体温计", "口罩", "保质期", "配料表", "说明书", "咸菜", "包装",
        "手机", "平板", "电脑", "笔记本电脑", "鼠标", "键盘", "充电器", "充电线", "数据线", "充电宝", "耳机", "手表", "眼镜", "老花镜", "剃须刀",
        "纸巾", "抽纸", "卷纸", "卫生纸", "湿巾", "毛巾", "浴巾", "牙刷", "牙膏", "漱口杯", "梳子", "吹风机", "洗手液", "洗发水", "沐浴露", "洗面奶", "肥皂", "镜子", "马桶",
        "笔", "剪纸", "胶带", "指甲刀", "棉签", "打火机", "花瓶", "收纳箱", "塑料箱", "快递盒",
        // 家具与空间地标
        "门", "门把手", "防盗门", "窗户", "窗帘", "阳台", "桌子", "餐桌", "书桌", "茶几", "椅子", "凳子", "沙发", "床", "枕头", "被子", "柜子", "衣柜", "鞋柜", "床头柜", "楼梯", "电梯", "盲道",
        // 室外与建筑导视高频目标
        "红绿灯", "斑马线", "汽车", "电动车", "行人", "路障", "台阶", "招牌", "路牌", "门牌", "公交站", "扶手",
        // 系统核心指令
        "开始扫描", "重新扫描", "扫描房间", "扫描场景", "空间建图", "建立锚点", "绑定锚点", "记住房间", "保存空间", "保存锚点",
        "空间里有什么", "扫描了什么", "有哪些物品", "有哪些锚点",
        "全景导览", "精细识物", "精细识别", "看前面", "看前方", "读包装", "读文字", "刚才有没有看到", "两分钟内有没有看到",
        "开灯", "关灯", "停止", "取消", "找到了", "实时解说"
    ]

    /// 居家空间真实合法物品标准词库（用于拼音纠错时的合法性白名单与目标映射，绝不把合法物品误改！）
    private static let canonicalHouseholdItems: [String] = [
        // 1字核心居家物（仅保留明确、不易冲突的常见词）
        "锅", "碗", "刀", "盆", "伞", "门", "灯", "秤", "鞋", "床", "杯", "瓶", "壶", "笔", "书", "药", "椅", "桌", "箱", "包", "镜", "锁", "钟", "表",
        // 2~4字标准日常用品
        "炒锅", "汤锅", "平底锅", "电饭锅", "电饭煲", "高压锅", "砂锅", "蒸锅", "奶锅", "锅盖", "锅铲",
        "饭碗", "盘子", "碟子", "筷子", "勺子", "汤勺", "叉子", "菜刀", "水果刀", "剪刀", "案板", "砧板", "洗菜盆",
        "燃气灶", "电磁炉", "微波炉", "烤箱", "空气炸锅", "油烟机", "洗洁精", "酱油", "食用油", "调料瓶", "保鲜盒",
        "水杯", "杯子", "马克杯", "保温杯", "玻璃杯", "塑料杯", "茶杯", "水壶", "烧水壶", "热水壶", "茶壶", "饮水机", "矿泉水", "大桶水", "桶装水", "大桶矿泉水", "水桶", "水瓶", "瓶子",
        "插座", "插排", "排插", "接线板", "插口", "插头", "开关", "灯开关", "台灯", "落地灯",
        "垃圾桶", "废纸篓", "水龙头", "洗手池", "冰箱", "冰柜", "洗衣机", "空调", "风扇", "电风扇", "加湿器", "吸尘器", "扫地机", "路由器",
        "电视", "遥控器", "电视遥控器", "空调遥控器", "体重秤", "体脂秤", "电子秤",
        "拖鞋", "鞋子", "运动鞋", "旅游鞋", "皮鞋", "凉鞋", "靴子", "袜子", "衣服", "外套", "裤子", "帽子", "围巾", "衣架",
        "钥匙", "门钥匙", "车钥匙", "门禁卡", "钱包", "书包", "背包", "雨伞", "折叠伞",
        "药盒", "药瓶", "体温计", "口罩", "咸菜", "包装",
        "手机", "平板", "电脑", "鼠标", "键盘", "充电器", "充电线", "数据线", "充电宝", "耳机", "手表", "眼镜", "老花镜", "剃须刀",
        "纸巾", "抽纸", "卷纸", "卫生纸", "湿巾", "毛巾", "浴巾", "牙刷", "牙膏", "漱口杯", "梳子", "吹风机", "洗手液", "洗发水", "沐浴露", "洗面奶", "肥皂", "镜子", "马桶",
        "胶带", "指甲刀", "棉签", "打火机", "花瓶", "收纳箱", "塑料箱", "整理箱", "纸箱", "快递盒",
        "门把手", "防盗门", "窗户", "窗帘", "阳台", "桌子", "餐桌", "书桌", "茶几", "椅子", "凳子", "沙发", "枕头", "被子", "柜子", "衣柜", "鞋柜", "床头柜", "楼梯", "电梯", "盲道",
        "红绿灯", "斑马线", "汽车", "电动车", "行人", "路障", "台阶", "招牌", "路牌", "门牌", "公交站", "扶手"
    ]

    private static let canonicalItemSet: Set<String> = Set(canonicalHouseholdItems)

    /// 懒加载构建“无声调拼音 → 标准居家物品”索引表（< 1ms 离线查表）
    private static let pinyinToCanonicalItem: [String: String] = {
        // 对容易产生 1 字拼音歧义的项指定最常见居家优先项，避免误跳
        var map: [String: String] = [
            "guo": "锅",
            "wan": "碗",
            "dao": "刀",
            "pen": "盆",
            "san": "伞",
            "men": "门",
            "deng": "灯",
            "cheng": "秤",
            "xie": "鞋子",
            "yao": "药盒",
            "bei": "杯子",
            "ping": "瓶子",
            "hu": "水壶"
        ]
        for item in canonicalHouseholdItems where item.count >= 2 {
            let py = toTonelessPinyin(item)
            if !py.isEmpty && map[py] == nil {
                map[py] = item
            }
        }
        return map
    }()

    /// Phase 0 (P0.7)：先暂停手动全屋建图语音入口，保留底层代码备用
    static let isManualMappingVoiceEnabled: Bool = false

    /// 常见疑问词/泛指词黑名单：绝不把“找什么 / 找东西 / 找哪个”当成寻物目标！
    private static let invalidVagueTargets: Set<String> = [
        "什么", "啥", "东西", "哪个", "哪儿", "哪里", "谁", "怎么", "怎样", "什么东西",
        "物体", "物品", "目标", "它", "这", "那", "这个", "那个", "一下", "一点", "地方"
    ]

    /// 常见语音识别同音/近音错字强纠错表（覆盖易误识姓氏、平翘舌、前后鼻音）
    private static let targetHomophoneCorrections: [String: String] = [
        // 厨具餐具
        "郭": "锅", "过": "锅", "果": "锅", "国": "锅", "炒郭": "炒锅", "汤郭": "汤锅", "电饭郭": "电饭锅", "高压郭": "高压锅", "砂郭": "砂锅", "电饭宝": "电饭煲",
        "晚": "碗", "玩": "碗", "弯": "碗", "万": "碗", "饭晚": "饭碗",
        "盘字": "盘子", "畔子": "盘子",
        "块子": "筷子", "快子": "筷子",
        "少子": "勺子", "烧子": "勺子",
        "检刀": "剪刀", "捡到": "剪刀", "剪道": "剪刀", "简刀": "剪刀", "见刀": "剪刀",
        "道": "刀", "导": "刀", "菜道": "菜刀", "安板": "案板", "按板": "案板",
        "为波炉": "微波炉", "维波炉": "微波炉", "喜洁精": "洗洁精", "洗结精": "洗洁精",
        // 饮水与桌面
        "北子": "杯子", "背子": "杯子", "卑子": "杯子", "水北": "水杯", "水背": "水杯", "报温杯": "保温杯",
        "水湖": "水壶", "水胡": "水壶", "水户": "水壶", "烧水湖": "烧水壶", "热水湖": "热水壶", "查壶": "茶壶",
        "大筒水": "大桶水", "大同水": "大桶水", "大通水": "大桶水", "统装水": "桶装水", "水平": "水瓶",
        "平子": "瓶子", "水评": "水瓶", "花平": "花瓶",
        // 开关插座家电
        "茶座": "插座", "擦座": "插座", "差座": "插座", "查座": "插座", "插坐": "插座", "插做": "插座", "插牌": "插排", "差排": "插排",
        "开官": "开关", "开馆": "开关", "开光": "开关", "灯开官": "灯开关", "台登": "台灯",
        "拉鸡桶": "垃圾桶", "垃圾统": "垃圾桶", "拉机桶": "垃圾桶", "垃级桶": "垃圾桶", "垃圾筒": "垃圾桶", "了一桶": "垃圾桶", "拉一桶": "垃圾桶", "那只桶": "垃圾桶",
        "遥空器": "遥控器", "摇控器": "遥控器", "遥控起": "遥控器", "咬控器": "遥控器",
        "体重称": "体重秤", "体重城": "体重秤", "体脂称": "体脂秤", "电子称": "电子秤", "称": "秤",
        "冰香": "冰箱", "兵箱": "冰箱", "病箱": "冰箱",
        "水龙投": "水龙头", "水龙偷": "水龙头",
        "空条": "空调", "洗一机": "洗衣机", "吹风鸡": "吹风机", "吹风及": "吹风机", "路油器": "路由器",
        // 穿戴与私人物品
        "脱鞋": "拖鞋", "托鞋": "拖鞋", "写子": "鞋子", "谢子": "鞋子", "邪子": "鞋子",
        "要匙": "钥匙", "腰石": "钥匙", "药匙": "钥匙", "要死": "钥匙", "药事": "钥匙", "咬死": "钥匙",
        "要盒": "药盒", "要瓶": "药瓶", "要": "药盒",
        "严禁": "眼镜", "盐镜": "眼镜", "眼睛": "眼镜", "眼境": "眼镜", "老花境": "老花镜",
        "提取刀": "剃须刀", "替须刀": "剃须刀", "剃须道": "剃须刀",
        "充点器": "充电器", "重电器": "充电器", "充点线": "充电线", "充点宝": "充电宝",
        "只进": "纸巾", "纸斤": "纸巾", "纸金": "纸巾", "抽只": "抽纸", "抽制": "抽纸",
        "毛斤": "毛巾", "毛金": "毛巾", "浴斤": "浴巾",
        "压刷": "牙刷", "呀刷": "牙刷", "压膏": "牙膏", "书子": "梳子", "数字": "梳子",
        "洗发睡": "洗发水", "木浴露": "沐浴露", "洗手叶": "洗手液",
        "耳鸡": "耳机", "而机": "耳机", "首机": "手机", "守机": "手机", "手标": "手表",
        "语伞": "雨伞", "余伞": "雨伞", "与伞": "雨伞", "千包": "钱包", "前包": "钱包",
        "熟包": "书包", "数包": "书包", "衣价": "衣架", "移架": "衣架",
        // 家具与地标
        "桌字": "桌子", "捉子": "桌子", "茶机": "茶几",
        "以子": "椅子", "已子": "椅子", "意子": "椅子",
        "登子": "凳子", "等子": "凳子",
        "傻发": "沙发", "杀发": "沙发", "镇头": "枕头", "针头": "枕头", "被字": "被子",
        "贵子": "柜子", "桂子": "柜子", "一柜": "衣柜", "写柜": "鞋柜",
        "们": "门", "闷": "门", "门把首": "门把手", "窗胡": "窗户", "盲道": "盲道"
    ]

    /// 将中文转为无声调连续拼音（< 0.05ms，Apple 原生 CFStringTransform 离线运行）
    private static func toTonelessPinyin(_ text: String) -> String {
        let mutable = NSMutableString(string: text) as CFMutableString
        CFStringTransform(mutable, nil, kCFStringTransformToLatin, false)
        CFStringTransform(mutable, nil, kCFStringTransformStripDiacritics, false)
        let s = (mutable as String).lowercased()
        return String(s.unicodeScalars.filter { CharacterSet.lowercaseLetters.contains($0) })
    }

    /// 英文视觉标签 → 标准简体中文居家物名映射表（彻底杜绝任何英文词混入中文空间锚点库！）
    private static let englishToChineseLabels: [String: String] = [
        "bottle": "水瓶", "bottles": "水瓶", "water bottle": "水瓶", "water bottles": "水瓶", "plastic bottle": "塑料瓶",
        "drink": "饮料瓶", "drinks": "饮料瓶", "can": "易拉罐", "jar": "罐子",
        "cup": "水杯", "cups": "水杯", "mug": "马克杯", "mugs": "马克杯", "glass": "玻璃杯", "tumbler": "保温杯", "thermos": "保温杯",
        "kettle": "水壶", "electric kettle": "烧水壶", "teapot": "茶壶",
        "trash can": "垃圾桶", "trashcan": "垃圾桶", "trash bin": "垃圾桶", "garbage can": "垃圾桶", "garbage bin": "垃圾桶",
        "waste bin": "垃圾桶", "wastebasket": "垃圾桶", "dustbin": "垃圾桶", "bin": "垃圾桶",
        "storage box": "收纳箱", "plastic box": "塑料箱", "container": "收纳盒", "box": "箱子", "boxes": "箱子",
        "cardboard box": "纸箱", "carton": "纸箱", "basket": "篮子", "bucket": "水桶",
        "switch": "灯开关", "switches": "灯开关", "light switch": "灯开关", "wall switch": "灯开关",
        "socket": "插座", "sockets": "插座", "outlet": "插座", "outlets": "插座", "power outlet": "插座",
        "power strip": "插排", "extension cord": "插排", "plug": "插头",
        "phone": "手机", "cell phone": "手机", "mobile phone": "手机", "smartphone": "手机", "iphone": "手机",
        "tablet": "平板", "ipad": "平板", "laptop": "电脑", "computer": "电脑", "monitor": "显示器", "screen": "屏幕",
        "keyboard": "键盘", "mouse": "鼠标", "charger": "充电器", "cable": "充电线", "cord": "电线", "wire": "电线",
        "power bank": "充电宝", "headphones": "耳机", "earphones": "耳机", "earbuds": "耳机", "router": "路由器",
        "remote": "遥控器", "remote control": "遥控器", "tv": "电视", "television": "电视",
        "fan": "风扇", "electric fan": "电风扇", "air conditioner": "空调", "heater": "暖气", "humidifier": "加湿器",
        "fridge": "冰箱", "refrigerator": "冰箱", "freezer": "冰柜", "microwave": "微波炉", "oven": "烤箱",
        "rice cooker": "电饭煲", "washing machine": "洗衣机", "vacuum": "吸尘器", "air fryer": "空气炸锅",
        "shoe": "鞋子", "shoes": "鞋子", "sneaker": "运动鞋", "sneakers": "运动鞋", "boot": "靴子", "boots": "靴子",
        "slipper": "拖鞋", "slippers": "拖鞋", "sandal": "凉鞋", "sandals": "凉鞋", "socks": "袜子",
        "pot": "锅", "pan": "平底锅", "wok": "炒锅", "frying pan": "平底锅", "lid": "锅盖",
        "bowl": "碗", "bowls": "碗", "plate": "盘子", "plates": "盘子", "dish": "盘子", "dishes": "餐具",
        "chopsticks": "筷子", "spoon": "勺子", "fork": "叉子", "knife": "菜刀", "scissors": "剪刀", "cutting board": "案板",
        "scale": "体重秤", "weighing scale": "体重秤", "body scale": "体重秤",
        "faucet": "水龙头", "tap": "水龙头", "sink": "洗手池", "toilet": "马桶", "mirror": "镜子",
        "towel": "毛巾", "bath towel": "浴巾", "tissue": "纸巾", "tissue box": "抽纸", "paper": "纸巾", "toilet paper": "卫生纸",
        "toothbrush": "牙刷", "toothpaste": "牙膏", "comb": "梳子", "hair dryer": "吹风机", "razor": "剃须刀", "shaver": "剃须刀",
        "shampoo": "洗发水", "soap": "肥皂", "detergent": "洗洁精", "lotion": "护肤品",
        "glasses": "眼镜", "eyeglasses": "眼镜", "sunglasses": "太阳镜", "watch": "手表",
        "key": "钥匙", "keys": "钥匙", "wallet": "钱包", "bag": "包", "handbag": "手提包", "backpack": "书包", "umbrella": "雨伞",
        "medicine": "药盒", "pill bottle": "药瓶", "mask": "口罩", "thermometer": "体温计",
        "chair": "椅子", "chairs": "椅子", "stool": "凳子", "table": "桌子", "desk": "书桌", "coffee table": "茶几",
        "sofa": "沙发", "couch": "沙发", "bed": "床", "pillow": "枕头", "blanket": "被子", "quilt": "被子",
        "cabinet": "柜子", "cupboard": "柜子", "wardrobe": "衣柜", "closet": "衣柜", "shelf": "架子", "bookshelf": "书架", "drawer": "抽屉",
        "door": "门", "door handle": "门把手", "handle": "把手", "lamp": "台灯", "light": "灯", "clock": "时钟",
        "book": "书", "books": "书", "notebook": "笔记本", "pen": "笔", "tape": "胶带", "lighter": "打火机",
        "plant": "盆栽", "potted plant": "盆栽", "vase": "花瓶", "broom": "扫把", "mop": "拖把", "hanger": "衣架",
        "clothes": "衣服", "cloth": "布", "jacket": "外套", "shirt": "衣服", "pants": "裤子", "hat": "帽子", "cap": "帽子",
        "food": "食物", "snack": "零食", "snacks": "零食", "fruit": "水果", "apple": "苹果", "banana": "香蕉",
        "kitchenware": "厨具", "appliance": "家电", "furniture": "家具", "stool chair": "凳子", "trash": "垃圾"
    ]

    /// 将视觉模型输出或磁盘加载的任意标签强制标准化为纯简体中文居家物名：
    /// - 自动把 bottle/bottles/trash can/switch/fan 等英文翻成纯中文
    /// - 剥离口语废话前缀（如“我说垃圾桶”→“垃圾桶”）与同音错字（“了一桶”→“垃圾桶”）
    /// - 若仍为无法识别的纯英文或空噪点则返回 nil，绝不污染中文空间锚点库！
    static func normalizeVisualLabelToChinese(_ rawLabel: String) -> String? {
        var cleaned = rawLabel
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: #"^[\p{P}\p{S}\s]+|[\p{P}\p{S}\s]+$"#, with: "", options: .regularExpression)
        guard !cleaned.isEmpty else { return nil }

        // 1. 英文直接查表转中文（含单复数与前缀匹配）
        let lower = cleaned.lowercased()
        if let zh = englishToChineseLabels[lower] {
            return zh
        }
        // 去掉冠词 a/an/the 和颜色形容词再试一次（如 "white bottle" / "black phone" / "a trash can"）
        let strippedEn = lower
            .replacingOccurrences(of: #"^(a|an|the|small|large|big|white|black|blue|red|green|yellow|plastic|metal|glass|wooden|electric|kitchen|bathroom|bedroom)\s+"#, with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if let zh = englishToChineseLabels[strippedEn] {
            return zh
        }
        // 若包含英文短语中的核心词（如 "plastic water bottle" 包含 "water bottle"）
        let containsCJK = cleaned.unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) }
        if !containsCJK {
            for (en, zh) in englishToChineseLabels.sorted(by: { $0.key.count > $1.key.count }) {
                if strippedEn.contains(en) {
                    return zh
                }
            }
            // 纯英文且不在居家词典中 → 直接丢弃，绝不允许英文混入中文空间！
            return nil
        }

        // 2. 清理夹杂的英文字符与口语前缀（如“我说垃圾桶”→“垃圾桶”）
        cleaned = cleaned.replacingOccurrences(of: #"[A-Za-z0-9_\-]+"#, with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        for prefix in ["我说的是", "我说", "我要找", "我要", "找一下", "找个", "一个", "这个", "那个"] {
            if cleaned.hasPrefix(prefix) && cleaned.count > prefix.count {
                cleaned = String(cleaned.dropFirst(prefix.count))
            }
        }
        cleaned = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty, cleaned.count <= 8 else { return nil }

        return normalizeTargetHomophone(cleaned)
    }

    /// 从无诱导特写验真描述（如“塑料饮料瓶装的可乐”、“塑料袋和饮料瓶”、“白色充电线和充电宝”）
    /// 中提取最准确的短中文居家物名，用于自动修正/覆写被标错的 3D 锚点！
    static func extractBestHouseholdLabel(fromDescription desc: String) -> String? {
        let trimmed = desc.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        // 按长度倒序优先匹配更具体的词（如先匹配“塑料袋/饮料瓶/充电宝/收纳箱/纸箱”，再匹配单字）
        let extendedCatalog = canonicalHouseholdItems + [
            "塑料袋", "包装袋", "购物袋", "饮料瓶", "塑料瓶", "矿泉水瓶", "食用油", "油瓶",
            "燃气罐", "气罐", "木箱", "木质箱", "杂物箱", "餐巾纸", "纸盒", "画框", "扫帚"
        ]
        for item in extendedCatalog.sorted(by: { $0.count > $1.count }) where item.count >= 2 {
            if trimmed.contains(item) {
                return item
            }
        }
        // 兜底：若描述本身就很短（<= 5 字），清洗后直接返回
        if trimmed.count <= 5 {
            return normalizeVisualLabelToChinese(trimmed)
        }
        return nil
    }

    /// 三级居家语义纠偏（保证在寻物与空间探索语境下，绝不把日常用品误识成姓名/生僻词）：
    /// 1. 若本身已是标准居家词库物品 → 原样保留，绝不误伤；
    /// 2. 查高频同音/近音强纠错表（含子串替换）；
    /// 3. 离线无声调拼音精准映射回居家标准物品词库（自动修掉任意未知同音字！）
    static func normalizeTargetHomophone(_ rawTarget: String) -> String {
        let trimmed = rawTarget.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return trimmed }

        if canonicalItemSet.contains(trimmed) {
            return trimmed
        }

        if let exact = targetHomophoneCorrections[trimmed] {
            return exact
        }

        var fixed = trimmed
        for (wrong, right) in targetHomophoneCorrections where wrong.count >= 2 && fixed.contains(wrong) {
            fixed = fixed.replacingOccurrences(of: wrong, with: right)
        }
        if canonicalItemSet.contains(fixed) {
            return fixed
        }

        // 第三级：无声调拼音兜底纠偏（针对 1~4 字中文居家物体，彻底拦截所有生僻同音字）
        if fixed.count <= 4 {
            let py = toTonelessPinyin(fixed)
            if let canonical = pinyinToCanonicalItem[py] {
                return canonical
            }
        }
        return fixed
    }

    /// 用于录音过程中的实时早停检测（说到“停止/取消/找到了”立刻打断，无需等静音超时）
    static func isImmediateStopPhrase(_ rawText: String) -> Bool {
        let text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        let exactOrContain = ["停止", "取消", "找到了", "别找了", "不找了", "停下", "闭嘴", "结束"]
        if text == "停" { return true }
        return exactOrContain.contains(where: { text.contains($0) })
    }

    /// 离线解析固定系统语音指令
    static func parseIntent(from rawText: String) -> VoiceIntent {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        let text = trimmed.lowercased()

        // 1. 最高优先级：停止 / 取消 / 找到了
        let stopWords = ["停止", "取消", "找到了", "别找了", "不找了", "停下", "闭嘴", "静音", "算了", "结束", "暂停"]
        if trimmed == "停" || stopWords.contains(where: { text.contains($0) }) {
            return .stopAll
        }

        // 1.4 / 1.5 手动全屋建图入口在 Phase 0 暂停（代码保留不删，置 true 即可随时恢复）
        if isManualMappingVoiceEnabled {
            let rescanTriggers = ["重新扫描", "重新建图", "重扫", "重置锚点", "清空锚点", "更新空间", "更新锚点"]
            if rescanTriggers.contains(where: { text.contains($0) }) {
                return .rescanSceneMapping
            }

            let saveMapTriggers = ["保存空间", "保存锚点", "保存地图", "保存房间", "持久化"]
            if saveMapTriggers.contains(where: { text.contains($0) }) {
                return .saveSpatialMap
            }

            let mappingTriggers = [
                "开始扫描", "扫描房间", "扫描场景", "扫描环境", "扫描一下", "全屋扫描",
                "空间建图", "开始建图", "建立锚点", "绑定锚点", "扫描锚点", "记住房间", "记住这里", "扫一遍"
            ]
            if mappingTriggers.contains(where: { text.contains($0) }) {
                return .startSceneMapping
            }
        }

        // 1.6 查询当前空间已绑定的 3D 锚点物品清单
        let catalogTriggers = [
            "有哪些物品", "有哪些东西", "有哪些锚点", "扫描了什么", "记住了什么",
            "锚点里有什么", "空间里有什么", "锚点清单", "记住哪些"
        ]
        if catalogTriggers.contains(where: { text.contains($0) }) {
            return .listSpatialCatalog
        }

        // 2. 开灯 / 关灯
        if text.contains("开灯") || text.contains("打开灯") || text.contains("开手电") || text.contains("开补光") {
            return .setTorch(enabled: true)
        }
        if text.contains("关灯") || text.contains("关闭灯") || text.contains("关手电") || text.contains("关补光") {
            return .setTorch(enabled: false)
        }

        // 3. 切换清晰度档位（极速 / 均衡 / 高清）
        if ["极速", "快速模式", "快一点", "高速"].contains(where: { text.contains($0) }) {
            return .setScanTier(.fast)
        }
        if !text.contains("识物") && !text.contains("识别"),
           ["高清", "精细", "清晰一点", "看清一点", "慢速"].contains(where: { text.contains($0) }) {
            return .setScanTier(.fine)
        }
        if ["均衡", "标准模式", "正常模式", "默认模式"].contains(where: { text.contains($0) }) {
            return .setScanTier(.balanced)
        }

        // 4. 开启实时解说
        if text.contains("实时解说") || text.contains("开启解说") || text.contains("连续播报") || text.contains("开始解说") {
            return .startLiveNarration
        }

        // 4.5 查时空记忆（如“刚才有没有看到剪刀”、“两分钟内有没有水杯”、“之前看到拖鞋了吗”）
        if let recallTarget = extractRecallTarget(from: trimmed) {
            return .recallMemory(targetName: recallTarget)
        }

        // 5. 固定指令：读XX（读文字 / 读包装 / 读药盒 / 读保质期 / 念一下）
        if let readSubject = extractReadSubject(from: trimmed) {
            return .readContent(subject: readSubject.isEmpty ? nil : readSubject)
        }

        // 6. 固定指令：找XX（P0.1 闭集校验：命中居家标准词库才进入寻物；疑问词/未知词直接反问“你想找什么？”）
        switch extractClosedSetSearchTarget(from: trimmed) {
        case .matched(let target):
            return .findObject(targetName: target)
        case .needsClarification:
            return .clarifySearchTarget
        case .notFindQuery:
            break
        }

        // 7. 固定指令：看XX（看前面 / 看桌上 / 看这个是什么）或其他自由提问 → 单次大模型回答
        return .lookAt(question: trimmed.isEmpty ? "请说出正前方最主要的物体、方位和距离。" : trimmed)
    }

    private static func extractRecallTarget(from raw: String) -> String? {
        let memoryTriggers = ["刚才", "刚刚", "两分钟", "一分钟", "2分钟", "1分钟", "十分钟", "之前有没有", "有没有看到", "有没有见过", "路过", "记忆里", "缓存里", "刚看到", "刚见过"]
        guard memoryTriggers.contains(where: { raw.contains($0) }) else { return nil }

        var target = raw
        let noise = [
            "请问", "帮我查一下", "帮我看看", "查一下", "刚才", "刚刚", "在当前空间之内", "当前空间", "空间里", "房间里",
            "两分钟内", "一分钟内", "十分钟内", "两分钟空间之内", "一分钟空间之内", "两分钟", "一分钟", "2分钟", "1分钟",
            "之前", "路过的时候", "路过", "记忆里", "缓存里", "锚点里", "有没有看到过", "有没有看到", "有没有见过", "有没有",
            "看到过", "看到", "见过", "出现过", "出现", "我的", "这个", "那个", "一下", "吗", "呢", "呀", "啊", "？", "?", "。", "！"
        ]
        for n in noise {
            target = target.replacingOccurrences(of: n, with: "")
        }
        target = target.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty, target.count <= 12 else { return nil }
        return normalizeTargetHomophone(target)
    }

    private static func extractReadSubject(from raw: String) -> String? {
        let triggers = ["读一下", "读出来", "读文字", "念一下", "读", "念", "上面写着", "上面写的", "写着什么", "写的什么", "配料表", "保质期", "生产日期", "说明书"]
        guard triggers.contains(where: { raw.contains($0) }) else { return nil }

        var subject = raw
        for w in ["帮我", "请", "给我", "读一下", "读出来", "念一下", "读文字", "读", "念", "这个", "那个", "上面", "的字", "文字", "？", "?", "。", "！"] {
            subject = subject.replacingOccurrences(of: w, with: "")
        }
        subject = subject.trimmingCharacters(in: .whitespacesAndNewlines)
        return subject
    }

    private enum ClosedSetSearchParse {
        case notFindQuery
        case needsClarification
        case matched(String)
    }

    private static func extractClosedSetSearchTarget(from raw: String) -> ClosedSetSearchParse {
        let isFindQuery = raw.contains("找") || raw.contains("搜") || raw.contains("不见") || raw.contains("丢了")
            || (raw.contains("在哪") && !raw.contains("我在哪") && !raw.contains("这是哪"))
            || raw.contains("位置")
        guard isFindQuery else { return .notFindQuery }

        // 先清除所有口语语气词、犹豫词与空间定位废话（彻底杜绝“嗯灯的开关”、“纸纸巾”类脏词！）
        var cleaned = raw
        let stripPhrases = [
            "我说的是", "我说的", "我说", "我要找的是", "帮我找一下", "帮我找找", "帮我找", "帮我搜一下", "帮我搜", "请帮我找",
            "我要找", "我想找", "去锚点找", "在锚点里找", "在空间里找", "在房间里找",
            "找一下", "找找", "找个", "寻找", "搜寻", "搜索", "找", "搜",
            "房间里的", "空间里的", "锚点里的", "桌上的", "地上的", "墙上的",
            "的位置", "位置", "找不到了", "找不到", "不见了", "不见", "丢了",
            "在哪里", "在哪儿", "在哪", "请问", "这个", "那个", "一个", "一下", "我的",
            "嗯", "呃", "额", "哦", "诶", "唉", "呢", "呀", "啊", "吗", "吧", "嘛",
            "，", ",", "。", "？", "?", "！", "!", "、"
        ]
        for p in stripPhrases {
            cleaned = cleaned.replacingOccurrences(of: p, with: "")
        }
        cleaned = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty, !invalidVagueTargets.contains(cleaned) else {
            return .needsClarification
        }

        // 1. 特例短语
        if cleaned.contains("灯的开关") || cleaned.contains("开灯的开关") {
            return .matched("灯开关")
        }

        // 2. 优先匹配标准居家高频物名（最长词优先）
        let sortedCanonical = canonicalHouseholdItems
            .filter { $0.count >= 2 }
            .sorted { $0.count > $1.count }
        for item in sortedCanonical {
            if cleaned.contains(item) {
                return .matched(item)
            }
        }

        // 3. 压缩叠字口误并严格经由同音表/拼音白名单校验（P0.1 闭集：不在合法词库里的乱词一律拒绝并反问！）
        let deduped = collapseConsecutiveDuplicateChars(cleaned)
        guard !deduped.isEmpty, deduped.count <= 10, !invalidVagueTargets.contains(deduped) else {
            return .needsClarification
        }
        let normalized = normalizeTargetHomophone(deduped)
        if canonicalItemSet.contains(normalized) {
            return .matched(normalized)
        }
        // 单字合法词精确命中（如“锅/碗/鞋/秤”）
        if canonicalItemSet.contains(deduped) {
            return .matched(deduped)
        }
        return .needsClarification
    }

    private static func collapseConsecutiveDuplicateChars(_ s: String) -> String {
        var result = ""
        var prev: Character? = nil
        for ch in s {
            if ch != prev {
                result.append(ch)
                prev = ch
            }
        }
        return result
    }
}
