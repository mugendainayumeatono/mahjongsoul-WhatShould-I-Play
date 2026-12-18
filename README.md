# 雀魂何切助手 (`mahjongsoul-WhatShould-I-Play`)

一款面向 **雀魂麻将 (Mahjong Soul)** 的零入侵实时画面捕获、全牌桌计算机视觉识别与日麻何切（切牌建议）终端助手。

无需注入游戏进程、无需读取内存、无需外部深度学习权重，仅基于纯本地 OpenCV / NumPy 视觉算法与精确牌理动态规划引擎，即可实时输出标准 **MPSZ** 记法与最优切牌建议。

---

## 核心特性

- **零入侵实时捕获（Windows）**：
  - 默认通过 `windows-capture` 调用 **Windows Graphics Capture (WGC)** 直接捕获桌面客户端（`Jantama_MahjongSoul`）或浏览器窗口的 WebGL 硬件加速画面，不发送窗口消息、不抢占焦点、不改变窗口状态。
  - 支持 `--screen` 通过 `mss` 直接读取系统屏幕缓冲区（支持多显示器选择与负坐标副屏）以及 `--image` 离线分析本地截图。
  - 内置**牌面高光/宝牌流光防抖机制**：截屏后自动检测手牌区强光遮挡，短暂停顿重截以获取无遮挡帧。
- **全牌桌 37 种日麻牌面识别（含赤宝牌 `0m`/`0p`/`0s`）**：
  - **自家手牌与动态摸牌**：自动去黑边还原游戏舞台，支持 13/14 张手牌、副露后 10/11/8/5/2 张手牌、第 14 张独立摸牌切分、悬停/选中抬起摸牌还原以及粉红/暖色宝牌光效。
  - **四家牌河**：基于中央记分盘（罗盘）透视校正，按实际出牌顺序识别自家、下家、对家、上家全部多行牌河及横置立直牌。
  - **四家副露**：自动识别吃、碰、明杠、加杠、暗杠与鸣牌方向，并汇总全桌可见牌（牌河 + 副露）。
- **毫秒级精确日麻何切引擎**：
  - 同时覆盖 **标准形（4 面子 1 雀头）**、**七对子** 与 **国士无双**，结合场上全部已现牌自动扣减剩余有效进张。
  - 基于 5 进制平移不变花色 DP、3 花色预合并与 LRU 缓存，热态新摸牌计算耗时 **< 1 ms**（缓存命中 **< 0.05 ms**）。
- **持续监视原地刷新（`--watch`）**：
  - 支持最小 `0.1s`（100ms）步进的终端 ANSI 原地覆写刷新，不刷屏。
  - 等待摸牌回合自动保留上一轮切牌建议，摸入新牌或自摸和牌时立即更新，退出对局界面时自动清空。

---

## 环境要求与安装

- **Python**：`>= 3.10`（项目默认使用 Python `3.12`）
- **操作系统**：
  - 实时窗口捕获（`windows-capture` WGC）：Windows 10 1903+ / Windows 11（配合 `pywin32` 进行只读窗口查询）
  - 屏幕缓冲区捕获（`mss`）、本地图片离线识别与牌理计算：跨平台支持

### 方式一：使用 `uv`（推荐）

```powershell
uv sync
```

### 方式二：使用 `venv` + `pip`

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

依赖清单：
- `mss>=10.2.0`（跨平台屏幕缓冲区捕获）
- `numpy>=1.24`
- `opencv-python>=4.8`
- `pillow>=10.0`
- `pywin32>=306`（仅 Windows，用于 `win32gui`/`win32process` 只读窗口查询）
- `windows-capture>=2.0.1`（仅 Windows，零入侵 WGC 窗口捕获）

---

## 快速开始

### 1. 持续监视当前雀魂窗口（推荐日常对局使用）

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --watch --interval 0.5
```

### 2. 直接读屏持续监视（不按窗口标题查找，适合全屏/任意浏览器）

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --screen --watch --interval 0.5
```

### 3. 单次分析本地截图并保存调试标注图

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --image "test_data/测试图_12.png" --save --debug-dir debug_output
```

### 4. 单次捕获窗口并附加中文牌面

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --window "雀魂麻将" --cn
```

### 5. 导出牌面训练切片至 `vision_training/data_set/tile/`

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --image "test_data/测试图_12.png" --save-tiles
```

可将手牌、四家牌河与四家副露的可见正立 BGR 切片按 37 种 MPSZ 标签分类保存至 `vision_training/data_set/tile/`（亦可配合 `--watch` 与 `--tile-dataset-dir` 使用，详见 [vision_training/README.md](vision_training/README.md)）。

---

## 命令行参数一览

每次识别均会统一完整识别并报告**下部手牌、四家牌河与四家副露**三个区域（始终执行全桌三区识别）。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--window <关键字>` | `"雀魂麻将"` | 通过 WGC 零入侵捕获的窗口标题关键字 |
| `--screen` | 关闭 | 直接从系统屏幕缓冲区截屏并检测画面中的雀魂对局 |
| `--monitor <编号>` | 主屏 | 配合 `--screen` 使用；`0` 表示全虚拟桌面，`1, 2, ...` 表示指定显示器 |
| `--image <路径>` | 无 | 离线分析本地截图（支持中文路径） |
| `--watch` | 关闭 | 持续监视窗口或屏幕，在终端原地覆写刷新（按 `Ctrl+C` 退出，不可与 `--image` 同用） |
| `--interval <秒>` | `1.0` | 配合 `--watch` 使用，最小 `0.1` 秒，须为 `0.1` 秒的整数倍 |
| `--top-k <数量>` | `5` | 切牌建议最多展示前 `K` 个候选（`>= 1`） |
| `--no-advice` | 关闭 | 关闭向听数与切牌建议计算及输出 |
| `--cn` / `--chinese` | 关闭 | 在手牌与牌河报告中附加中文牌面说明 |
| `--save` | 关闭 | 同时保存原始截图（`*_raw.png`）、检测框标注图（`*_debug.png`）与检测框坐标数据（`*_boxes.txt`），自动附加时间戳与序号防重名覆盖 |
| `--debug-dir <目录>` | `debug_output` | 调试图像保存目录 |
| `--save-tiles` | 关闭 | 将手牌、四家牌河与四家副露可见牌面按 MPSZ 分类导出为正立 BGR PNG 切片 |
| `--tile-dataset-dir <目录>` | `vision_training/data_set/tile` | 配合 `--save-tiles` 使用，牌面训练切片输出根目录 |
| `--no-glare-debounce` | 关闭 | 关闭截屏高光遮挡检测与自动重截防抖（默认开启） |
| `--glare-retries <次数>` | `5` | 检测到高光遮挡时的最大重截次数 |
| `--glare-delay <秒>` | `0.12` | 高光防抖相邻两次重截的等待间隔 |
| `--cnn-model <路径>` | 无 | 可选：使用训练好的单牌 CNN 模型（`.onnx` / `.pt`）替代传统分类器（Hybrid 模式与两阶段 Locator 模式均以默认 `batch_size=32` 合并整桌手牌、牌河与副露单池批量前向推理，详见 [vision_training/README.md](vision_training/README.md)） |
| `--locator-model <路径>` | 无 | 可选：使用训练好的牌位定位模型（`.onnx` / `.pt`），须配合 `--cnn-model` 启用两阶段结构化识别 |
| `--locator-score-thresh <阈值>` | `0.35` | 配合 `--locator-model` 使用，定位热力图峰值阈值 |
| `--locator-nms-iou <阈值>` | `0.45` | 配合 `--locator-model` 使用，定位候选框 NMS IoU 阈值 |
| `--locator-bad-thresh <阈值>` | `0.55` | 配合 `--locator-model` 使用，单牌分类器拒绝 `bad` 误检的概率阈值 |

---

## 输出格式说明

### MPSZ 记法约定

- **数牌**：`m` 万子、`p` 筒子、`s` 索子；数字 `1`–`9`，赤五记为 `0`（如 `0m` 赤五万、`0p` 赤五筒、`0s` 赤五索，排序时 `0` 位于普通 `5` 之前）。
- **字牌**：`1z` 东、`2z` 南、`3z` 西、`4z` 北、`5z` 白、`6z` 发、`7z` 中。
- **摸牌拆分**：存在右侧独立摸牌时输出为 `<已理牌手牌> + <摸牌>`。

### 典型输出示例

```text
画面来源: 本地图像文件 (test_data\测试图_12.png)
--- 手牌识别结果 ---
日麻牌理记法 (MPSZ): 123056899m78p55s + 4p
--- 牌河识别结果 ---
自家(下) (9 张): 327z2s3z7p5z8s4z
下家(右) (10 张): 1p25z9p6z3m9s76z2s
对家(上) (10 张): 5z99p6z1m1p4z92s3p
上家(左) (10 张): 1s37z9m9p6z4m1p32z
--- 副露识别结果 ---
自家(下) (0 组): (无)
下家(右) (2 组): 吃[406p](鸣4p) 暗杠[2222p]
对家(上) (0 组): (无)
上家(左) (0 组): (无)
--- 牌河+副露汇总 ---
牌河+副露 (MPSZ): 1349m1112222340679999p1222899s2223333445556666777z
--- 切牌建议 ---
  1. 打 8万(8m)   -> [2向听] 有效进张 15 张
  2. 打 4筒(4p)   -> [2向听] 有效进张 15 张
  3. 打 9万(9m)   -> [2向听] 有效进张 14 张
  4. 打 5万(5m)   -> [2向听] 有效进张 13 张
  5. 打 6万(6m)   -> [2向听] 有效进张 12 张
识别耗时: 539.0 ms
```

---

## 项目结构

```text
mahjongsoul-WhatShould-I-Play/
├── mahjongsoul_advisor.py        # 主程序：WGC/读屏捕获、高光防抖、牌桌识别、何切引擎与 CLI/监视循环
├── test/                         # 主程序单元、回归与集成测试目录
│   ├── test_mahjongsoul_advisor.py # 单元与回归测试套件（unittest，覆盖 CV、WGC、牌理等价性、性能与 CLI）
│   └── run_integration_tests.py    # 批量截图端到端 CLI 集成测试脚本（输出标注图与文本报告到 debug_output/）
├── test_data/                    # 基准实机截图（*.png）与对应 15 行基准真值文件（*_result.txt）
├── vision_training/              # 视觉识别 CNN 训练与 Colab 算力管理工作区（详述见 vision_training/README.md）
│   ├── README.md                 # 训练目录结构、推理性能剖析与优化路线、参数详解、算力管理及数据清洗说明
│   ├── start_training.py         # 本地 / Colab REST API 统一训练启动与打包调度脚本
│   ├── colab_runtime_manager.py  # Colab 算力单例守护进程管理工具（抢占、官方保活、长效训练保活、状态查询与退出清理）
│   ├── clean_dataset.py          # 数据集清洗工具（视觉相似度去重与逆时针 90° 横置增强）
│   ├── keepalive_data_set/       # Git 跟踪的独立轻量保活数据集（与 data_set/ 结构一致：tile/ 38 类 76 张 PNG + table/ 6 帧真实整桌截图与 *_boxes.txt，专供 long-keepalive 使用）
│   ├── test/                     # vision_training 单元与流水线测试目录
│   └── data_set/                 # 本地训练数据集根目录（tile/ 存放 37 种 MPSZ + bad 切片供 tile 训练，table/ 存放真实整桌原图与 *_boxes.txt 供 detector/locator 训练，图片默认 gitignored）
├── pyproject.toml                # 项目元数据与依赖定义
├── requirements.txt              # pip 依赖清单
├── uv.lock                       # uv 依赖锁文件
├── AGENTS.md                     # 项目开发、测试与提交规范
└── README.md                     # 项目说明文档
```

---

## 测试与验证

### 1. 运行单元与回归测试

```powershell
.venv\Scripts\python.exe -m unittest -v test/test_mahjongsoul_advisor.py
```

覆盖内容包括：
- `test_data/` 全量实机截图的手牌、摸牌、四家牌河、四家副露与汇总 MPSZ 精确断言；
- 37 种标准牌面合成分类、悬停抬起摸牌（含宝牌与密横纹牌）、立直暗化手牌、多分辨率与 16:9 黑边适配；
- WGC 零入侵 API 合规静态审计（禁止 `PrintWindow`/`SendMessage`/`SetForegroundWindow` 等侵入式 Win32 API）；
- 高光检测防抖、持续监视原地刷新与切牌建议跨等待回合保活；
- 牌理向听与何切引擎数学等价性及毫秒级性能回归断言。

### 2. 运行批量截图集成测试

```powershell
.venv\Scripts\python.exe test/run_integration_tests.py
```

脚本会逐张以 `--image` CLI 方式识别 `test_data/` 下的全部截图，并将识别报告（`*_result.txt`）、原始截图（`*_<ts>_raw.png`）、可视化检测框图（`*_<ts>_debug.png`）与检测框坐标数据（`*_<ts>_boxes.txt`）输出至 `debug_output/` 目录。

---

## 声明

本项目仅通过操作系统标准图形捕获接口读取本地屏幕图像，**不读取游戏内存、不拦截网络协议、不注入进程、不执行任何自动操作**，仅供日麻牌理学习与离线复盘研究使用。
