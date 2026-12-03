# `vision_training` 目录结构与模块功能报告

本文档整理了 `vision_training/` 目录下的全部源码、文档、测试、数据集及产物目录的职责、规模、Git 追踪状态与模块协作关系。

---

## 一、目录全景结构

```text
vision_training/
├── README.md                        # 工作区完整使用文档（采集 / 去重 / CNN 训练与推理）
├── DIRECTORY_REPORT.md              # 本目录结构与模块功能盘点报告
├── deduplicate_dataset.py           # 数据集视觉相似度去重与无损左转 90° 清洗 CLI
├── test_deduplicate_dataset.py      # deduplicate_dataset.py 单元与 CLI 测试（7 项）
├── train_cnn.py                     # 从零训练主脚本（单牌分类 + 全盘检测 + ONNX 导出与校验）
├── infer_screenshot.py              # ONNX / PyTorch 推理后端与独立截图推理 CLI
├── start_training.py                # 一键打包 bundle + Colab REST API 自动训练 / 本地训练启动器
├── test_start_training.py           # start_training.py Colab REST API 与 WebSocket 离线单元测试
├── colab_train_cnn.ipynb            # Google Colab GPU 训练模板 Notebook（6 个 Cell）
├── test_cnn_pipeline.py             # CNN 全链路测试（数据/合成/防预训练审计/PyTorch+ONNX，14 项）
├── cnn/                             # 从零 CNN 核心 Python 包
│   ├── __init__.py                  # 包公共 API 统一导出
│   ├── constants.py                 # 37 牌类 + bad 标签映射、输入尺寸与归一化常量
│   ├── dataset.py                   # 数据扫描、防泄露分组切分、letterbox、麻将专属数据增强
│   ├── models.py                    # MahjongTileCNN / MahjongDetectorCNN / CenterNet 损失（纯从零初始化）
│   └── synthetic_board.py           # 多尺度合成牌桌生成器与 CenterNet 高斯热力图靶标编码器
├── data_set/                        # [Git 忽略，仅 .gitkeep 入库] 训练图片库（2,783 张，34.99 MB）
├── build/                           # [Git 忽略] 打包产物（mahjong_cnn_bundle.zip + 配置后的 ipynb）
├── outputs/                         # [Git 忽略，本地默认为空] 预留用于存放训练输出的 .onnx / .pt / 曲线图
└── __pycache__/                     # [Git 忽略] Python 字节码缓存
```

---

## 二、逐文件功能清单

### 1. 文档与一键启动入口

| 文件 | 大小 / 行数 | Git 状态 | 核心用途 |
|---|---:|---|---|
| [README.md](README.md) | 17.6 KB / 249 行 | 已追踪 | 完整说明文档：37 种 MPSZ 标签定义、`--save-tiles` 命名规范、相似度去重/左转用法、CNN 架构与 Colab/本地推理命令 |
| [DIRECTORY_REPORT.md](DIRECTORY_REPORT.md) | — | 已追踪 | 本目录结构、文件清单、数据集统计与模块数据流报告 |
| [start_training.py](start_training.py) | — | 已追踪 | 一键打包与 Colab REST API 启动器：打包代码 + `data_set/` + 示例图生成 `build/mahjong_cnn_bundle.zip`，默认通过 `colaboratory.googleapis.com/v1beta` 与 Jupyter 代理自动申请 GPU 运行时、上传、执行训练、回传 `outputs/` 并释放运行时；亦支持 `--package-only` 与 `--target local` |
| [test_start_training.py](test_start_training.py) | — | 已追踪 | `start_training.py` 离线单元测试套件：基于本地 `ThreadingHTTPServer` 与回环 WebSocket 服务端验证 Token 解析、REST 运行时生命周期、分片上传下载、安全解压与失败清理逻辑 |
| [colab_train_cnn.ipynb](colab_train_cnn.ipynb) | 12.7 KB / 311 行 | 已追踪 | Google Colab GPU 训练模板：依次执行环境检查与装 `onnx`（Cell 2）→ 三路自动加载压缩包（Cell 3）→ 跑单测与合成棋盘预览（Cell 4）→ 流式训练与 ONNX 导出（Cell 5）→ 曲线预览与产物打包下载/回传 Drive（Cell 6） |

### 2. 数据集清洗与测试

| 文件 | 大小 / 行数 | Git 状态 | 核心用途 |
|---|---:|---|---|
| [deduplicate_dataset.py](deduplicate_dataset.py) | 34.1 KB / 928 行 | 已追踪 | 数据清洗工具：① 基于 `0.6×12-patch SSIM + 0.4×RGB RMSE`（0–1000 分，默认阈值 `960`）按目录独立去重，支持 `--dry-run` / `-r` / `[y/N]` 交互确认；② 支持 `--rotate-left` 无损逆时针转 90° 并另存 `*_rot90l` 新文件（不覆盖原图、不触发去重）；完整兼容中文路径 |
| [test_deduplicate_dataset.py](test_deduplicate_dataset.py) | 37.3 KB / 747 行 | 已追踪 | `deduplicate_dataset.py` 自动化测试套件（7 项）：覆盖相似度属性、快速剪枝与暴力一致、非递归/递归隔离、左转 90° 几何与通道、中文路径及 CLI 确认交互，全程仅在临时目录写入 |

### 3. CNN 核心模块（`vision_training/cnn/`）

| 文件 | 大小 / 行数 | Git 状态 | 核心用途 |
|---|---:|---|---|
| [cnn/\_\_init\_\_.py](cnn/__init__.py) | 2.0 KB / 87 行 | 已追踪 | 统一导出 `cnn` 子包下的常量、数据集工具、模型构造器与合成棋盘接口 |
| [cnn/constants.py](cnn/constants.py) | 1.0 KB / 37 行 | 已追踪 | 全局常量：`TILE_CLASSES`（37 种牌）、`BAD_CLASS`（`bad`）、`CLASSIFIER_CLASSES`（38 类）正反向索引表、输入尺寸（单牌 `64` / 检测器 `640` / stride `4`）、归一化参数与填充色 |
| [cnn/dataset.py](cnn/dataset.py) | 13.9 KB / 406 行 | 已追踪 | 数据流水线：中文路径安全读写、`scan_tile_dataset()` 扫描 38 类、`extract_base_stem()` + `stratified_group_split()` 确保原图与 `_rot90l` 同组不泄露、保持宽高比 `letterbox_square_rgb()`、逆平方根类别加权、含 90° 随机旋转/仿射透视/宝牌流光/立直暗化/模糊/Cutout 的数据增强 |
| [cnn/models.py](cnn/models.py) | 16.6 KB / 415 行 | 已追踪 | 纯从零（Kaiming Normal 初始化，无任何预训练模型）网络与损失：① `MahjongTileCNN`（`64×64 -> 38` 类残差塔 + 固定 `AvgPool2d(4)`）；② `MahjongDetectorCNN`（`640×640` 4 阶段残差骨干 + FPN + CenterNet 3 检测头）；③ `MahjongDetectorLoss`（FP32 `F.logsigmoid` 稳定 CenterNet focal + 掩码 Smooth-L1 + 掩码 CrossEntropy）。PyTorch 延迟导入，无 torch 环境亦可安全 import |
| [cnn/synthetic_board.py](cnn/synthetic_board.py) | 29.4 KB / 794 行 | 已追踪 | 为全盘检测器动态生成 `640×640` 合成牌桌：绘制多主题桌面/窗口边框/计分罗盘/牌山干扰，拼装手牌、四家牌河（含立直横牌与摸切暗化）、副露、宝牌带、多尺度散牌及无正框监督的 `bad` 难负样本块，并编码 CenterNet 高斯热力图、偏移/宽高对数回归与分类靶标 |

### 4. 训练、推理与 CNN 测试脚本

| 文件 | 大小 / 行数 | Git 状态 | 核心用途 |
|---|---:|---|---|
| [train_cnn.py](train_cnn.py) | 30.7 KB / 887 行 | 已追踪 | 两阶段训练与导出管线：支持 `--stage all/tile/detector` 与 `--mode smoke/full`（`smoke`: 单牌 5ep + 检测 3ep×64 图；`full`: 单牌 60ep + 检测 40ep×400 图），CUDA AMP 混合精度训练、导出 `opset=13` 的 `tile_cnn.onnx` & `board_detector.onnx` 并校验 `cv2.dnn` 误差 `< 1e-3`、绘制训练曲线、跑示例图检测并输出 `training_summary.json` |
| [infer_screenshot.py](infer_screenshot.py) | 26.3 KB / 684 行 | 已追踪 | 推理引擎与独立 CLI：提供 `TileCnnBackend`（支持 `.onnx` 无 PyTorch 推理与 `.pt` 推理，已作为 `classify_tile` 替代器接入 [mahjongsoul_advisor.py](../mahjongsoul_advisor.py#L6810-L6812) 的 `--cnn-model`）和 `BoardDetectorBackend`（CenterNet 解码 + NMS + 可选单牌精修），CLI 支持 `--mode detector` 与 `--mode hybrid` |
| [test_cnn_pipeline.py](test_cnn_pipeline.py) | 32.4 KB / 701 行 | 已追踪 | CNN 管线测试套件（14 项）：覆盖真实数据扫描与分组防泄露、letterbox、合成棋盘编码、AST 零预训练审计、CenterNet 解码/NMS、中文路径读写、打包与 Notebook 语法校验，以及在有 PyTorch/ONNX 环境下自动执行的 4 项模型前反向、FP16 AMP 数值稳定性与 ONNX/`cv2.dnn` 一致性测试 |

---

## 三、数据与产物目录盘点（均在 `.gitignore` 中）

1. **`vision_training/data_set/`（共 `2,783` 张图，占 `34.99 MB`）**
   - **37 种标准日麻单牌目录**（`0m–9m`、`0p–9p`、`0s–9s`、`1z–7z`）：共 **`2,382` 张**切片
     - 最少：`8m`（16 张）、`6m`（22 张）、`0m` / `0p` / `5m`（各 30 张）
     - 最多：`2z`（168 张）、`5z`（138 张）、`3z`（134 张）、`1p`（116 张）
     - 稀缺类（去重旋转后 `< 20` 个独立基础组）：`0m, 5m, 6m, 8m, 0p, 4p, 0s, 4s, 7s`（共 9 类）
   - **难负样本目录 `bad/`**：**`390` 张**非牌面干扰切片（用于抑制分类假阳性与检测器误检）
   - **旋转样本占比**：上述 38 类共 `2,772` 张中，含 **`1,386` 张** `*_rot90l` 副本（恰好 50%），切分训练集/验证集时会按 `base_group` 绑定同组，不会跨集泄露
   - **额外目录 `table/`**：含 **`11` 张**整局游戏截图（`16.27 MB`，文件名与 `test_data/` 中测试图一致）
2. **`vision_training/build/`（本地打包产物）**
   - `mahjong_cnn_bundle.zip`（`19.72 MB`，共 `2,781` 个文件：`8` 个 `.py` + `2,772` 张 38 类切片 + `sample_screenshots/sample_game.png`）
   - `colab_train_cnn.ipynb`（`12.8 KB`，按参数写入配置的打包副本）
3. **`vision_training/outputs/`**
   - 默认不随仓库提交，用于存放从 Colab 下载或本地训练导出的 `tile_cnn.onnx`、`board_detector.onnx`、`labels.json`、`training_curves.png` 与 `training_summary.json`。

---

## 四、模块间端到端数据流

```text
mahjongsoul_advisor.py --save-tiles
        │ 导出正立单牌切片
        ▼
  data_set/<38类>/ ──▶ deduplicate_dataset.py（相似度去重 / --rotate-left）
        │
        ▼
  start_training.py（打包至 build/ 并通过 Colab REST API 自动调度训练）
        │
        ▼
  colab_train_cnn.ipynb / train_cnn.py（依赖 cnn/constants, dataset, models, synthetic_board）
        │ 训练 + ONNX 导出 + cv2.dnn 一致性校验
        ▼
  outputs/ (tile_cnn.onnx, board_detector.onnx, labels.json)
        ├──▶ infer_screenshot.py（--mode detector / hybrid 独立推理）
        └──▶ mahjongsoul_advisor.py --cnn-model tile_cnn.onnx（实时/本地混合推理）
```

---

## 五、当前注意事项

1. **`data_set/table/` 未被训练代码使用，但会被重新打包带入压缩包**：`cnn/dataset.py` 的 `scan_tile_dataset()` 只扫描 38 个类别目录，完全忽略 `table/`；但 [start_training.py](start_training.py#L56-L60) 的 `collect_dataset_images()` 会遍历 `data_set/` 下所有子目录，导致重新打包时压缩包会多出 `16.27 MB`。
2. **`build/` 下的旧包若早于最新修复需重新打包**：在修改 `cnn/`、`train_cnn.py` 或 `colab_train_cnn.ipynb` 后，执行完整 Colab 训练前应重新运行 `start_training.py` 刷新 `build/` 并同步到 Google Drive。
3. **主程序当前仅接入单牌 CNN 分类**：`mahjongsoul_advisor.py --cnn-model` 已支持通过 `TileCnnBackend` 替换单牌分类器；全盘检测器 `BoardDetectorBackend` 目前仅通过 `infer_screenshot.py --mode detector` 独立调用，尚未与主程序区域归类及向听/何切流程整合。
