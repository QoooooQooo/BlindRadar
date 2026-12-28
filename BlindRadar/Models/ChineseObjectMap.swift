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

    /// 给 Apple SFSpeechRecognizer.contextualStrings 的居家+酒店+户外高频词偏置表（与 OWL-v2 969 个中文别名 1:1 同步！）
    static let asrContextualHints: [String] = canonicalHouseholdItems + [
        "找锅", "找电扇", "找扫把", "找拖把", "找房卡", "找保险箱", "找吹风机", "找花洒",
        "开始扫描", "重新扫描", "扫描房间", "扫描场景", "空间建图", "建立锚点", "绑定锚点", "记住房间", "保存空间", "保存锚点",
        "空间里有什么", "扫描了什么", "有哪些物品", "有哪些锚点",
        "全景导览", "精细识物", "精细识别", "看前面", "看前方", "读包装", "读文字", "刚才有没有看到", "两分钟内有没有看到",
        "开灯", "关灯", "停止", "取消", "找到了", "实时解说"
    ]

    /// 居家生活 + 酒店客房 + 室外导视 126 大类 969 个口语别名标准词库（与 OWL-v2 词表 100% 同步！）
    private static let canonicalHouseholdItems: [String] = [
        "鞋子", "鞋", "拖鞋", "运动鞋", "球鞋", "皮鞋", "凉鞋", "靴子", "帆布鞋", "布鞋", "棉拖", "凉拖",
        "一次性拖鞋", "酒店拖鞋", "旅游鞋", "高跟鞋", "椅子", "凳子", "木椅", "餐椅", "办公椅", "座椅", "板凳", "转椅",
        "折叠椅", "电竞椅", "小板凳", "高脚凳", "桌子", "餐桌", "书桌", "茶几", "桌面", "台面", "办公桌", "电脑桌",
        "写字台", "边几", "化妆台", "梳妆台", "床头桌", "沙发", "布艺沙发", "皮沙发", "单人沙发", "懒人沙发", "沙发椅", "贵妃椅",
        "床", "双人床", "单人床", "床垫", "大床", "床铺", "沙发床", "枕头", "抱枕", "靠垫", "靠枕", "颈椎枕",
        "乳胶枕", "被子", "棉被", "空调被", "毯子", "毛毯", "被褥", "床单", "柜子", "衣柜", "鞋柜", "橱柜",
        "书柜", "储物柜", "抽屉", "床头柜", "电视柜", "餐边柜", "收纳柜", "壁柜", "衣橱", "电视", "电视机", "彩电",
        "大电视", "液晶电视", "投影幕布", "空调", "空调机", "挂机空调", "立式空调", "柜机空调", "中央空调出风口", "风扇", "电扇", "电风扇",
        "立式风扇", "落地扇", "台扇", "塔扇", "小风扇", "循环扇", "空气循环扇", "摇头扇", "桌面风扇", "无叶风扇", "台灯", "落地灯",
        "灯", "小夜灯", "床头灯", "阅读灯", "护眼灯", "壁灯", "吊灯", "吸顶灯", "氛围灯", "遥控器", "遥控", "万能遥控器",
        "遥控板", "空调遥控器", "空调遥控", "空调遥控板", "电视遥控器", "电视遥控", "机顶盒遥控器", "机顶盒遥控", "盒子遥控器", "纸巾", "抽纸", "纸巾盒",
        "卫生纸", "卷纸", "餐巾纸", "湿巾", "湿纸巾", "手纸", "厕纸", "面巾纸", "厨房纸", "卷筒纸", "垃圾桶", "废纸篓",
        "垃圾箱", "垃圾篓", "纸篓", "脏衣篓", "果皮箱", "花瓶", "盆栽", "植物", "绿植", "花盆", "鲜花", "假花",
        "钟表", "挂钟", "时钟", "闹钟", "电子钟", "座钟", "镜子", "化妆镜", "穿衣镜", "全身镜", "浴室镜", "梳妆镜",
        "台镜", "画", "挂画", "装饰画", "相框", "照片", "油画", "海报", "窗户", "窗", "玻璃窗", "飘窗",
        "阳台窗", "纱窗", "窗帘", "布帘", "遮光帘", "百叶窗", "卷帘", "纱帘", "门", "大门", "房门", "入户门",
        "木门", "防盗门", "推拉门", "卫生间门", "卧室门", "阳台门", "玻璃门", "门把手", "把手", "门锁", "智能锁", "密码锁",
        "指纹锁", "门链", "防盗链", "门扣", "反锁钮", "拉手", "地毯", "脚垫", "地垫", "防滑垫", "浴室防滑垫", "门垫",
        "进门垫", "暖气", "暖气片", "取暖器", "电暖器", "小太阳", "油汀", "踢脚线取暖器", "空气净化器", "净化器", "加湿器", "除湿机",
        "香薰机", "衣架", "晾衣架", "挂衣架", "落地衣架", "衣帽架", "裤架", "晒衣架", "房卡", "门卡", "门禁卡", "取电卡",
        "插卡槽", "插卡取电", "卡槽", "门禁刷卡器", "电梯卡", "身份证", "保险箱", "密码箱", "保险柜", "酒店保险箱", "小金库", "座机电话",
        "酒店电话", "固定电话", "座机", "前台电话", "客房电话", "电话机", "空调面板", "温控面板", "温控器", "总控面板", "床头开关", "床头控制面板",
        "窗帘开关", "请勿打扰开关", "门铃开关", "行李箱", "拉杆箱", "登机箱", "旅行箱", "皮箱", "箱包", "行李架", "折叠行李架", "放行李架",
        "箱包架", "熨斗", "电熨斗", "挂烫机", "蒸汽熨斗", "烫衣板", "浴袍", "睡衣", "睡袍", "浴衣", "咖啡机", "胶囊咖啡机",
        "意式咖啡机", "咖啡壶", "美式咖啡机", "茶包", "咖啡包", "速溶咖啡", "茶盒", "礼宾盘", "茶盘", "托盘", "鞋拔子", "鞋拔",
        "鞋刷", "擦鞋布", "擦鞋纸", "灭火器", "消防器材", "干粉灭火器", "消防栓", "消火栓", "安全出口", "应急出口", "逃生指示牌", "安全通道牌",
        "疏散指示灯", "请勿打扰牌", "门挂牌", "手电筒", "应急手电", "强光手电", "防烟面罩", "逃生面罩", "消防自救呼吸器", "猫眼", "门镜", "可视门铃",
        "门铃", "水杯", "杯子", "马克杯", "保温杯", "茶杯", "玻璃杯", "塑料杯", "咖啡杯", "纸杯", "一次性纸杯", "随行杯",
        "吸管杯", "酒杯", "高脚杯", "水壶", "烧水壶", "热水壶", "电水壶", "电热水壶", "暖水瓶", "暖壶", "保温壶", "茶壶",
        "冷水壶", "凉水壶", "大桶水", "桶装水", "水桶", "矿泉水桶", "塑料桶", "纯净水桶", "大水桶", "饮料瓶", "瓶子", "矿泉水",
        "矿泉水瓶", "水瓶", "塑料瓶", "可乐", "雪碧", "饮料", "啤酒瓶", "易拉罐", "牛奶盒", "酸奶", "饮水机", "净水器",
        "即热饮水机", "直饮机", "茶吧机", "冰箱", "电冰箱", "冰柜", "小冰箱", "迷你冰箱", "冷藏柜", "微波炉", "烤箱", "电烤箱",
        "空气炸锅", "蒸箱", "烤面包机", "面包机", "电饭煲", "电饭锅", "电压力锅", "高压锅", "炖锅", "养生壶", "豆浆机", "破壁机",
        "榨汁机", "燃气灶", "煤气灶", "电磁炉", "电陶炉", "炉灶", "灶台", "油烟机", "抽油烟机", "吸油烟机", "锅", "炒锅",
        "汤锅", "平底锅", "砂锅", "蒸锅", "奶锅", "不粘锅", "锅盖", "铁锅", "碗", "饭碗", "汤碗", "瓷碗",
        "大碗", "小碗", "泡面碗", "洗菜盆", "盆子", "盆", "盘子", "餐盘", "碟子", "果盘", "菜盘", "保鲜盒",
        "饭盒", "便当盒", "筷子", "勺子", "汤勺", "调羹", "餐具", "刀叉", "叉子", "锅铲", "饭勺", "漏勺",
        "菜刀", "刀", "水果刀", "厨师刀", "美工刀", "小刀", "削皮刀", "案板", "砧板", "切菜板", "菜板", "调料瓶",
        "酱油", "酱油瓶", "醋", "醋瓶", "食用油", "油壶", "油桶", "盐罐", "料酒", "蚝油", "老干妈", "罐头",
        "调味罐", "洗洁精", "洗碗液", "果蔬净", "洗碗海绵", "钢丝球", "水果", "苹果", "香蕉", "橘子", "橙子", "西瓜",
        "葡萄", "梨", "桃子", "食物", "零食", "面包", "饼干", "方便面", "泡面", "咸菜", "榨菜", "鸡蛋",
        "马桶", "坐便器", "智能马桶", "马桶盖", "马桶刷", "冲水按钮", "水龙头", "洗手池", "洗脸盆", "洗手盆", "水槽", "洗菜池",
        "面盆", "淋浴花洒", "花洒", "淋浴喷头", "喷头", "莲蓬头", "淋浴开关", "混水阀", "淋浴间", "浴缸", "泡澡盆", "澡盆",
        "澡桶", "毛巾", "浴巾", "擦手巾", "洗脸巾", "干发帽", "方巾", "牙刷", "电动牙刷", "牙膏", "漱口杯", "刷牙杯",
        "牙具", "牙具盒", "牙线", "吹风机", "电吹风", "风筒", "吹风筒", "戴森吹风机", "洗发水", "沐浴露", "护发素", "洗手液",
        "洗面奶", "润肤露", "身体乳", "护肤品", "爽肤水", "面霜", "防晒霜", "瓶装洗护", "肥皂", "香皂", "肥皂盒", "香皂盒",
        "洗手皂", "梳子", "木梳", "气垫梳", "发梳", "卷发梳", "发卡", "皮筋", "剃须刀", "电动剃须刀", "刮胡刀", "胡须刀",
        "手动剃须刀", "修眉刀", "洗衣机", "滚筒洗衣机", "波轮洗衣机", "烘干机", "干衣机", "洗衣液", "洗衣粉", "体重秤", "体脂秤", "电子秤",
        "秤", "厨房秤", "扫把", "笤帚", "条帚", "扫帚", "大扫把", "小扫把", "刷子", "拖把", "墩布", "地拖",
        "海绵拖把", "平板拖把", "旋转拖把", "拖布", "拖把桶", "簸箕", "撮箕", "垃圾铲", "垃圾斗", "畚箕", "吸尘器", "扫地机",
        "扫地机器人", "洗地机", "除螨仪", "抹布", "百洁布", "擦桌布", "擦车布", "洗碗布", "灯开关", "开关", "电灯开关", "墙上开关",
        "墙壁开关", "电源开关", "总开关", "双控开关", "照明开关", "插座", "电源插座", "插排", "排插", "插线板", "拖线板", "接线板",
        "插孔", "插口", "墙插", "五孔插座", "转换插头", "USB插座", "地插", "手机", "智能手机", "电话", "iPhone", "华为手机",
        "小米手机", "手机支架", "电脑", "笔记本", "笔记本电脑", "笔电", "平板", "平板电脑", "iPad", "MacBook", "台式机", "显示器",
        "电脑屏幕", "显示屏", "屏幕", "大屏", "鼠标", "电脑鼠标", "无线鼠标", "蓝牙鼠标", "鼠标垫", "键盘", "电脑键盘", "机械键盘",
        "蓝牙键盘", "充电器", "充电头", "插头", "电源适配器", "充电线", "数据线", "电源线", "快充头", "线缆", "充电宝", "移动电源",
        "随身电源", "耳机", "蓝牙耳机", "头戴耳机", "有线耳机", "耳机盒", "AirPods", "耳塞", "骨传导耳机", "路由器", "无线路由器", "WiFi路由器",
        "光猫", "机顶盒", "智能音箱", "音箱", "小爱同学", "天猫精灵", "钥匙", "门钥匙", "车钥匙", "钥匙串", "钥匙扣", "汽车钥匙",
        "眼镜", "老花镜", "近视镜", "墨镜", "太阳镜", "眼镜盒", "手表", "智能手表", "手环", "运动手环", "Apple Watch", "腕表",
        "药盒", "药瓶", "药", "药品", "药片", "胶囊", "保健品", "急救箱", "医药箱", "创可贴", "眼药水", "滴眼液",
        "体温计", "温度计", "耳温枪", "额温枪", "血压计", "血糖仪", "血氧仪", "口罩", "医用口罩", "N95口罩", "剪刀", "剪子",
        "指甲刀", "指甲剪", "掏耳勺", "打火机", "火机", "火柴", "书", "书本", "课本", "杂志", "本子", "笔记本子",
        "日记本", "文件夹", "说明书", "菜单", "报纸", "盲文书", "笔", "钢笔", "圆珠笔", "中性笔", "水笔", "铅笔",
        "签字笔", "记号笔", "马克笔", "胶带", "透明胶", "胶布", "双面胶", "卷尺", "尺子", "螺丝刀", "扳手", "钳子",
        "衣服", "衣物", "外套", "上衣", "T恤", "衬衫", "毛衣", "羽绒服", "裤子", "牛仔裤", "袜子", "围巾",
        "手套", "内衣", "帽子", "鸭舌帽", "棒球帽", "渔夫帽", "毛线帽", "安全帽", "头盔", "包", "背包", "双肩包",
        "书包", "手提包", "挎包", "斜挎包", "单肩包", "钱包", "皮夹", "卡包", "化妆包", "洗漱包", "塑料袋", "购物袋",
        "手提袋", "外卖袋", "快递袋", "箱子", "收纳箱", "整理箱", "塑料箱", "纸箱", "快递盒", "快递箱", "盒子", "鞋盒",
        "包装盒", "收纳盒", "礼盒", "雨伞", "伞", "折叠伞", "长柄伞", "太阳伞", "遮阳伞", "雨衣", "盲杖", "导盲杖",
        "拐杖", "手杖", "登山杖", "红绿灯", "交通灯", "信号灯", "人行道红绿灯", "红灯", "绿灯", "斑马线", "人行横道", "过马路斑马线",
        "人行道", "盲道", "盲人道", "盲道砖", "汽车", "车", "轿车", "小汽车", "小车", "出租车", "网约车", "公交车",
        "大巴车", "卡车", "货车", "面包车", "车辆", "电动车", "电瓶车", "电驴", "摩托车", "自行车", "单车", "共享单车",
        "三轮车", "快递车", "外卖车", "滑板车", "行人", "人", "路人", "工作人员", "服务员", "保安", "路障", "障碍物",
        "锥桶", "雪糕筒", "护栏", "栏杆", "隔离墩", "石墩", "防撞柱", "柱子", "立柱", "施工围挡", "减速带", "台阶",
        "楼梯", "阶梯", "步梯", "石阶", "楼梯口", "上台阶", "下台阶", "电梯", "电梯门", "电梯口", "电梯按钮", "直梯",
        "厢式电梯", "扶梯", "手扶电梯", "自动扶梯", "招牌", "门脸", "店招", "广告牌", "商铺牌子", "餐厅招牌", "饭店招牌", "门头",
        "灯箱", "路牌", "指示牌", "标识牌", "牌子", "出口牌", "导视牌", "卫生间牌", "洗手间标志", "指路牌", "站牌", "门牌",
        "门牌号", "房号", "房间号", "楼层牌", "楼层号", "车牌", "车牌号", "公交站", "车站", "公交站牌", "公交站台", "地铁口",
        "地铁站", "进站口", "出站口", "闸机", "安检机", "扶手", "楼梯扶手", "栏杆扶手", "无障碍扶手", "安全扶手", "自动门", "旋转门",
        "感应门", "玻璃大门", "前台", "服务台", "收银台", "闸门", "长椅", "公共座椅", "候车椅", "休息椅", "石凳", "木长椅",
        "售货机", "自动售货机", "饮料机", "取款机", "ATM", "自助机", "充电宝租借柜", "快递柜", "丰巢柜",
        // 交通枢纽（机场/火车站/汽车站/地铁站）+ 写字楼/图书馆 + 商场购物中心
        "值机柜台", "值机台", "人工值机", "托运柜台", "行李托运", "售票窗口", "人工售票", "改签窗口", "退票窗口", "人工窗口",
        "自助值机机", "自助值机", "自助取票机", "取票机", "售票机", "自动售票机", "自动购票机", "充值机", "自助缴费机", "缴费机",
        "停车缴费机", "安检口", "安检门", "安检通道", "安检传送带", "过安检", "行李安检机", "X光机", "金属探测门", "检票口",
        "登机口", "登机闸口", "检票闸机", "进站闸机", "出站闸机", "验票口", "乘车口", "刷脸闸机", "站台口", "航班大屏",
        "车次大屏", "信息大屏", "电子大屏", "出发大屏", "到达大屏", "航班显示屏", "车次屏", "检票屏", "时刻表屏", "导视屏",
        "楼层导览图", "电子地图", "行李转盘", "行李提取处", "取行李处", "行李传送带", "提取转盘", "行李推车", "手推车", "机场推车",
        "行李车", "购物车", "超市推车", "轮椅", "婴儿车", "问询台", "总服务台", "引导台", "咨询台", "客服中心",
        "旅客服务中心", "接待台", "访客登记台", "登记台", "失物招领处", "隔离带", "排队护栏", "一米线", "伸缩栏杆", "伸缩隔离带",
        "排队通道", "警戒线", "围栏", "候机椅", "等候区座椅", "排椅", "连排座椅", "休息区座椅", "开水处", "饮水处",
        "直饮水台", "直饮水机", "开水房", "热水处", "接水处", "茶水间", "充电台", "充电区", "充电吧台", "手机充电桩",
        "充电座", "共享充电宝", "共享充电宝机柜", "卫生间", "厕所", "洗手间", "男厕", "女厕", "无障碍卫生间", "残疾人卫生间",
        "第三卫生间", "母婴室", "哺乳室", "婴儿室", "洗手间入口", "存包柜", "行李寄存柜", "寄存柜", "储物柜子", "智能存包柜",
        "外卖柜", "外卖架", "快递架", "取餐柜", "上车点", "出租车候车区", "出租车上车点", "网约车上车点", "机场大巴站", "大巴候车区",
        "接驳车站", "落客区", "候车亭", "门禁闸机", "办公闸机", "写字楼闸机", "刷卡闸机", "人脸识别闸机", "翼闸", "摆闸",
        "道闸", "通行闸机", "楼层索引牌", "公司铭牌", "楼层分布牌", "楼层指示牌", "电梯分组牌", "低区电梯牌", "高区电梯牌", "区域指示牌",
        "水牌", "图书馆分区牌", "书架编号牌", "会议室", "办公室", "办公隔断", "玻璃隔断", "工位", "办公区", "前台背景墙",
        "洽谈室", "打印机", "复印机", "打印复印一体机", "一体机", "扫描仪", "碎纸机", "传真机", "文印机", "书架",
        "图书架", "报刊架", "资料架", "展示架", "货架", "商品货架", "超市货架", "书柜架", "阅览桌", "自习桌",
        "学习桌", "读书桌", "图书馆桌子", "阅览区", "自习位", "自助借还机", "借书机", "还书机", "自助借书机", "自助还书机",
        "图书检索机", "检索台", "查询机", "图书杀菌机", "白板", "电子白板", "黑板", "投影屏", "演示屏", "公告栏",
        "宣传栏", "通知栏", "结账台", "付款台", "自助结账机", "自助收银机", "买单台", "点餐台", "取餐口", "点单台",
        "试衣间", "更衣室", "换衣间", "试衣镜", "促销立牌", "立牌", "易拉宝", "广告立牌", "展架", "展示牌",
        "活动立牌", "小心地滑牌", "地滑提示牌", "警示牌", "A字牌", "中庭护栏", "玻璃护栏", "商场栏杆", "天井围栏", "围栏护栏",
        "安全护栏", "滚梯", "上行扶梯", "下行扶梯", "自动人行道", "传送步道", "无障碍电梯", "客梯", "货梯", "观光电梯",
        "升降电梯", "电梯厅", "电梯呼叫按钮", "停车场入口", "车库入口", "地库入口", "地下停车场", "车库通道", "停车指示牌", "自动玻璃门",
        "商场大门", "写字楼大门", "大厅玻璃门",
        // 医院/药店/银行/超市/餐厅 + 弱网/断网离线死角专题（电梯轿厢/地下车库/地铁站台地下通道/高铁与飞机客舱/楼道小区/公园）
        "挂号机", "自助挂号机", "医院自助机", "自助报告机", "报告打印机", "化验单打印机", "缴费自助机", "社保自助机", "叫号屏", "候诊屏",
        "排队叫号屏", "取餐叫号屏", "叫号显示屏", "银行叫号屏", "分诊台", "导医台", "护士站", "护理站", "药房窗口", "取药窗口",
        "采血窗口", "抽血窗口", "收费窗口", "挂号窗口", "银行柜台", "取号机", "排队机", "排队取号机", "银行取号机", "抽号机",
        "诊室门牌", "科室牌", "放射科", "CT室", "核磁共振室", "检验科", "急诊室", "急救室", "门诊牌", "铅门",
        "防辐射门", "冷柜", "冰柜货架", "冷藏柜货架", "超市冰柜", "饮料柜", "生鲜柜", "熟食柜", "称重台", "电子称重台",
        "生鲜称重台", "超市打秤台", "价签", "价格牌", "促销价签", "扫码点餐牌", "桌号牌", "餐桌号码牌", "二维码牌", "收款码",
        "缴费码", "停车缴费码", "自助调料台", "餐具柜", "消毒柜", "取餐台", "出餐口", "咖啡吧台", "吧台", "餐盘回收处",
        "垃圾回收台", "电梯按钮面板", "电梯按键", "楼层按钮", "电梯楼层键", "开门键", "关门键", "电梯紧急按钮", "警铃按钮", "盲文按钮",
        "轿厢按钮", "电梯楼层屏", "楼层显示屏", "轿厢显示屏", "电梯数字屏", "运行方向灯", "车库柱号牌", "车位号", "地下车库柱子", "分区柱号",
        "B1标识", "B2标识", "B3标识", "车库区域牌", "车库导向牌", "车库充电桩", "汽车充电桩", "新能源充电桩", "慢充桩", "快充桩",
        "充电枪", "地下通道口", "人行通道", "过街地道", "地下通道", "地铁通道", "安全通道门", "防火门", "防烟门", "常闭防火门",
        "地下室门", "反光镜", "凸面镜", "广角镜", "车库转角镜", "地锁", "车位锁", "限位器", "地铁屏蔽门", "安全门",
        "站台门", "站台安全门", "候车线", "黄线", "安全黄线", "车厢门", "站台方向牌", "换乘指引牌", "线路图", "地铁线路图",
        "出站口牌", "站名牌", "站台号牌", "车厢号牌", "座位号牌", "高铁座位号", "火车座位号", "飞机座位号", "机舱座位号", "车厢号",
        "铺位号", "卧铺号", "小桌板", "折叠桌板", "机舱小桌板", "高铁小桌板", "行李架上方", "机舱行李舱", "座椅背袋", "安全带",
        "座椅扶手", "车厢卫生间", "飞机卫生间", "高铁卫生间", "有人无人灯", "卫生间门锁", "车厢连接门", "电茶炉", "安全锤", "应急破窗锤",
        "单元门禁", "楼宇对讲", "对讲机", "门禁机", "单元门", "楼栋号", "单元号", "信报箱", "电表箱", "水表箱",
        "声控灯开关", "垃圾分类亭", "分类垃圾桶", "厨余垃圾桶", "可回收垃圾桶", "有害垃圾桶", "其他垃圾桶", "小区垃圾站", "无障碍坡道", "轮椅坡道",
        "斜坡道", "无障碍通道", "盲人坡道", "木栈道", "景区步道", "景区路标", "导览地图牌"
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
        // 家具、清洁、酒店与地标同音纠错
        "桌字": "桌子", "捉子": "桌子", "茶机": "茶几",
        "以子": "椅子", "已子": "椅子", "意子": "椅子",
        "登子": "凳子", "等子": "凳子",
        "傻发": "沙发", "杀发": "沙发", "镇头": "枕头", "针头": "枕头", "被字": "被子",
        "贵子": "柜子", "桂子": "柜子", "一柜": "衣柜", "写柜": "鞋柜",
        "们": "门", "闷": "门", "门把首": "门把手", "窗胡": "窗户", "盲道": "盲道",
        "条肘": "扫把", "调帚": "扫把", "少把": "扫把", "扫吧": "扫把",
        "托把": "拖把", "脱把": "拖把", "拖吧": "拖把", "吨布": "拖把", "敦布": "拖把",
        "电善": "电扇", "点扇": "电扇", "薄鸡": "簸箕", "播机": "簸箕", "错机": "簸箕",
        "防卡": "房卡", "方卡": "房卡", "保鲜箱": "保险箱", "报险箱": "保险箱",
        "花撒": "淋浴花洒", "化洒": "淋浴花洒", "风桶": "吹风机", "吹风桶": "吹风机",
        "玉缸": "浴缸", "预缸": "浴缸", "玉袍": "浴袍", "运斗": "熨斗", "挂汤机": "挂烫机",
        "行里箱": "行李箱", "型李箱": "行李箱", "猫严": "猫眼", "灭或器": "灭火器", "忙杖": "盲杖"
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

        // 1.1 室外/楼道实测语音意见与报错记录（绝不误入找物流程，永久留档）
        let feedbackPrefixes = ["记录问题", "反馈问题", "记一下问题", "记录错误", "记录一下", "记一下", "报错", "提个意见", "记录意见", "反馈一下", "意见记录"]
        if feedbackPrefixes.contains(where: { trimmed.contains($0) }) {
            return .recordFieldFeedback(note: trimmed)
        }

        // 1.15 确认详细朗读刚刚询问的长告示牌
        let confirmNoticeSet: Set<String> = ["好", "好的", "好啊", "要", "需要", "念", "念吧", "念一下", "读吧", "详细念", "详细读", "帮我念", "帮我读"]
        let strippedConfirm = trimmed.replacingOccurrences(of: "。", with: "").replacingOccurrences(of: "！", with: "").replacingOccurrences(of: "，", with: "")
        if confirmNoticeSet.contains(strippedConfirm) {
            return .confirmReadPendingNotice
        }

        // 1.2 实时纠错 / 排除错框 / 切换下一个同类目标
        let rejectPhrases = ["不是这个", "认错了", "找错了", "搞错了", "换一个", "下一个目标", "不是它", "识错了"]
        if rejectPhrases.contains(where: { text.contains($0) }) {
            return .rejectCurrentTarget
        }

        // 1.3 开启实时安全巡航（酒店楼道/室外连续事件驱动监测）
        let cruisePhrases = ["开始巡航", "开启巡航", "室外巡航", "户外巡航", "室外导航", "户外导航", "开始巡路", "楼道巡航", "自动巡航", "实时巡航", "实时检测"]
        if cruisePhrases.contains(where: { text.contains($0) }) {
            return .startOutdoorCruise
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

        // 1. 特例复合短语（防止短词“电视机/空调”抢先截胡“电视机遥控器/空调遥控器”！）
        if cleaned.contains("遥控器") || cleaned.contains("遥控") {
            return .matched("遥控器")
        }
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
        // 4. 开放词表兜底：只要是 2~6 字有效中文物品名（非泛指/疑问词），放行进入寻物（命中 OWL-v2 跑 4.5 FPS，生僻词自动回退 Qwen3-VL-2B 开放词表！）
        let isPureChinese = normalized.unicodeScalars.allSatisfy { (0x4E00...0x9FFF).contains($0.value) }
        if isPureChinese && normalized.count >= 2 && normalized.count <= 6 && !invalidVagueTargets.contains(normalized) {
            return .matched(normalized)
        }
        return .needsClarification
    }

    /// 室外测试语音反馈高频离线 ASR 谐音纠偏（保留原句的同时修正“入账→路障 / 10吨→石墩 / 空沟→坑沟 / 点题→电梯 / 办法先→斑马线 / 女鬼→立柜”）
    static func normalizeFieldFeedbackTranscript(_ raw: String) -> String {
        var s = raw
        let fixes: [(String, String)] = [
            ("入账", "路障"), ("路闸", "路障"),
            ("10吨", "石墩"), ("十吨", "石墩"), ("石吨", "石墩"),
            ("空沟", "坑沟"), ("QQ", "坑沟"),
            ("点题", "电梯"), ("女鬼", "立柜"),
            ("办法先", "斑马线"), ("播报权", "播报全"),
            ("对象来过", "对向来过")
        ]
        for (wrong, right) in fixes {
            s = s.replacingOccurrences(of: wrong, with: right)
        }
        return s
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
