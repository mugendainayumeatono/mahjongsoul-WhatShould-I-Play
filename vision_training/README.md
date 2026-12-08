# 雀魂视觉训练模块 (`vision_training`)

本模块负责雀魂牌面图像的数据整理、从零初始化训练（`tile` 牌面分类、`detector` 整桌端到端检测、`locator` 几何定位）以及导出的 ONNX 模型本地推理与测试。按当前工程设计：**Colab 云端仅负责模型训练**（`mahjong_cnn_bundle.zip` 仅打包训练代码与配置，不含根目录推理脚本），训练产物下载回本地 `outputs/` 后，由本地 `infer_screenshot.py` 与 `mahjongsoul_advisor.py` 加载推理。

---

## 1. 目录结构

```text
vision_training/
├── README.md                        # 本说明文档
├── MODEL_EVALUATION_REPORT.md       # 70 轮基线评估与 CPU 推理性能剖析报告
├── start_training.py                # 统一训练启动器（本地 / Colab REST API 自动打包与调度）
├── train_cnn.py                     # PyTorch 训练与 ONNX (opset 13) 导出主脚本
├── infer_screenshot.py              # 本地 ONNX 截图推理验证工具（detector / hybrid / locator）
├── deduplicate_dataset.py           # 数据集相似度去重、子图提取与左旋增强工具
├── colab_train_cnn.ipynb            # Colab 网页端手动挂载 Drive 训练 Notebook
├── cnn/                             # 模型、数据集与合成牌桌核心包
│   ├── __init__.py
│   ├── constants.py                 # 类别映射（37+bad）、输入尺寸与合法配置项校验
│   ├── dataset.py                   # 真实切片扫描/划分/增强、合成牌桌与定位器采样
│   ├── models.py                    # MahjongTileCNN / MahjongDetectorCNN / MahjongLocatorCNN
│   └── synthetic_board.py           # 合成整桌真值生成器（支持自定义 --sample-screenshot 背景）
├── configs/                         # 显式训练超参配置（13 项必填键，无内置默认超参）
│   ├── smoke.json                   # 快速冒烟配置（5 / 3 / 3 轮，num_workers=0）
│   ├── full.json                    # 标准完整配置（60 / 40 / 40 轮，400 boards/epoch）
│   ├── custom_tile_70epochs.json    # 70 轮分类增强配置（70 / 40 / 40 轮）
│   └── custom_both_100epochs.json   # 当前最新配置：三阶段均 100 轮训练
├── test/                            # 模块单元测试（unittest）
│   ├── __init__.py
│   ├── test_cnn_pipeline.py         # 数据集扫描、模型前向/导出、包结构集成测试
│   ├── test_deduplicate_dataset.py  # 去重相似度计算与旋转增强测试
│   └── test_start_training.py       # 打包逻辑、参数透传、rclone 与 Colab REST API 模拟测试
├── data_set/                        # 本地真实切片与整桌背景目录（图片默认 gitignored，保留 .gitkeep）
│   └── table/                       # 整桌无标注窗口原图（scan_tile_dataset 会忽略此目录）
├── build/                           # start_training.py 生成的 mahjong_cnn_bundle.zip（gitignored）
└── outputs/                         # 导出的 .pt / .onnx / labels.json / summary / 曲线图（gitignored）
```

---

## 2. 当前训练状态与评估结论

### 2.1 数据集现状

执行 `scan_tile_dataset(Path('vision_training/data_set'))` 的当前统计：

- **有效切片总数**：`2,772` 张，覆盖全部 **`38` 个类别**（37 种标准 MPSZ 牌面 + `bad` 负样本），其中含 `_rot90l` 逆时针 90° 旋转增强样本 `1,386` 张。
- **稀疏类别**（`scarce_classes`）：`0m`、`5m`、`6m`、`8m`、`0p`、`4p`、`0s`、`4s`、`7s`。
- **整桌背景素材**：`data_set/table/` 下现有 `33` 张 `window_*_raw.png` 窗口原图，供合成牌桌与检测测试使用。

### 2.2 最新训练产出与实测指标

当前 `outputs/` 下已保留 **2026-12-07** 在 Colab `Tesla T4` 上使用 `configs/custom_both_100epochs.json` 完成的双模型 100 轮训练产物（`train=2,360` / `val=412`，`seed=42`，`lr=0.001`，总耗时 `2204.1s`）：

| 模型 | 当前产物文件 | 大小 | 训练配置与最佳指标 | 本地实测表现与当前局限 |
| :--- | :--- | :--- | :--- | :--- |
| **MahjongTileCNN**<br>(`tile` 分类器) | `tile_cnn.onnx`<br>`tile_cnn_best.pt` | `29.61 MB`<br>`29.7 MB` | `100` 轮，Best Epoch `79`<br>`best_val_acc = 97.09%` (`0.97087`)<br>`best_val_loss = 0.5695`<br>ONNX 最大误差 `2.15e-06 < 1e-3` | **`--mode hybrid` 实测**：9 张真值图 `475/476`（`99.79%`，`8/9` 整张全对，手牌 `113/113`、副露 `61/61`、牌河 `301/302`，仅 `下家立直.png` `self[9]` `1z→3s`，已修复 70 轮基线中的 3 处 `5p` 宝牌反光误判）；全部 11 张 `test_data/` 截图达 **`545/546`（`99.82%`）**、`10/11` 全对。Windows CPU OpenCV DNN 单图耗时 `876.7–1344.3 ms`。 |
| **MahjongDetectorCNN**<br>(`detector` 检测器) | `board_detector.onnx`<br>`board_detector_best.pt` | `18.07 MB`<br>`18.16 MB` | `100` 轮（`400` 合成局/轮，`60` 验证局），Best Epoch `99`<br>`best_val_loss = 0.4853`（`hm=0.0214`, `box=0.0015`, `cls=0.4608`）<br>ONNX 最大误差 `≤ 5.02e-05 < 1e-3` | **`--mode detector` 实测**：在单游戏窗口裁切图 `window_20261207_191716_609_raw.png` 上，`score_thresh=0.35`（联合 `tile_cnn.onnx`）检出 `38` 张牌（手牌 `12/13` 漏 `0s`，宝牌指示 `6z 0.88`，成功过滤 4 张牌背）；降阈至 `0.20` 可召回 `13/13` 手牌（共 `50` 框）但伴随牌山背面误检与旋转/倒置牌河错判。在 `1920×1080` 全桌面截图（`test_data/`）上因桌面窗口缩放域差异，默认阈值仅检出 `1–3` 张牌。 |
| **MahjongLocatorCNN**<br>(`locator` 定位器) | 尚未训练（待生成 `tile_locator.onnx`） | — | 已完成模型代码、训练流、打包与推理适配；`custom_both_100epochs.json` 已预置 `epochs_locator=100` | 待在 Colab 上执行 `--stage locator`（或 `--stage all`）训练生成 `tile_locator.onnx` 后接入 `--mode locator` 验证。 |

> 其余 `outputs/` 文件：`labels.json`、`training_summary.json`、`training_curves.png`、`sample_annotated_detector.png`（详见 70 轮基线及推理耗时分析报告：[MODEL_EVALUATION_REPORT.md](MODEL_EVALUATION_REPORT.md)）。

### 2.3 后续优化方向（摘要）

1. **分类器推理加速（P0）**：当前 `MahjongTileCNN` 参数量 7.76M（单牌约 1.02 GFLOPs），可评估轻量化深度可分离卷积或批推理降低 `~1s/图` 的 CPU 延迟。
2. **检测器跨域与小目标增强（P1）**：合成数据时增加整屏桌面/不同窗口缩放比例与真实桌面负样本背景，减少小图（如 `0s` / 全桌面小窗口）漏检及牌山背面的误检。
3. **完成 `locator` 训练与稀疏类别扩充**：运行 `--stage locator` 产出 `tile_locator.onnx`，并继续补充 `scarce_classes`（`0m/5m/6m/8m/0p/4p/0s/4s/7s`）真实切片。

---

## 3. 模型架构概览

所有模型均位于 [cnn/models.py](cnn/models.py)，全部从零随机初始化训练，并导出为 **ONNX opset 13**（兼容 OpenCV `cv2.dnn` CPU 推理）：

1. **`MahjongTileCNN`（`tile` 阶段）**
   - **输入**：`1 × 3 × 64 × 64` 归一化 BGR/RGB 切片（`TILE_INPUT_SIZE=64`，自动兼容正方形手牌与旋转横牌）。
   - **输出**：`38` 类 logits（37 类 MPSZ + 1 类 `bad` 背景/误切负样本）。
2. **`MahjongDetectorCNN`（`detector` 阶段）**
   - **输入**：`1 × 3 × 640 × 640` 整桌图像（`DETECTOR_INPUT_SIZE=640`，`DETECTOR_STRIDE=4`，特征图 `160 × 160`）。
   - **输出（Anchor-free 多头）**：`hm_logits`（前景中心点热图 `1×160×160`）、`box_pred`（归一化的 `dx, dy, w, h` 边界框 `4×160×160`）、`cls_logits`（牌面类别分布 `37×160×160`）。
3. **`MahjongLocatorCNN`（`locator` 阶段）**
   - **输入**：`1 × 3 × 640 × 640` 整桌图像（`LOCATOR_INPUT_SIZE=640`，`LOCATOR_STRIDE=4`，`LOCATOR_BASE_CHANNELS=32`，`LOCATOR_FPN_CHANNELS=96`）。
   - **定位**：轻量 4-slot 几何回归 + FPN 检测头，专为低资源场景快速回归牌框几何位置（常配合 `MahjongTileCNN` 分类使用）。

---

## 4. 配置文件与全部参数详解

### 4.1 JSON 训练配置（`vision_training/configs/`）

`train_cnn.py` **没有内置默认超参数**，运行训练时必须通过 `--config` 指定 JSON 配置文件（可通过 CLI 参数单项覆盖）。配置文件必须包含且仅允许以下 **13 个键**（定义于 [cnn/constants.py](cnn/constants.py) `ALLOWED_CONFIG_KEYS`）：

| 键名 | 类型/范围 | 说明 |
| :--- | :--- | :--- |
| `epochs_tile` | `int >= 1` | `tile` 分类器训练轮数 |
| `epochs_detector` | `int >= 1` | `detector` 检测器训练轮数 |
| `epochs_locator` | `int >= 1` | `locator` 定位器训练轮数 |
| `boards_per_epoch` | `int >= 1` | 每个 epoch 动态生成的合成训练牌桌数（用于 `detector` / `locator`） |
| `val_boards` | `int >= 1` | 合成验证集牌桌数（`detector` / `locator`） |
| `batch_size` | `int >= 1` | `tile` 分类训练 batch size |
| `detector_batch_size` | `int >= 1` | `detector` 训练 batch size |
| `locator_batch_size` | `int >= 1` | `locator` 训练 batch size |
| `lr` | `float > 0` | AdamW 初始学习率 |
| `seed` | `int >= 0` | 随机种子（保证数据集划分、增强与合成局可复现） |
| `device` | `"auto"` / `"cuda"` / `"tpu"` / `"xla"` / `"cpu"` | 训练设备（支持 NVIDIA GPU 与 Google Cloud TPU XLA） |
| `num_workers` | `int >= 0` | PyTorch `DataLoader` 工作进程数（Windows 本地调试建议设 `0`） |
| `export_onnx` | `bool` | 训练结束后是否导出 `.onnx` 并做数值一致性校验 |

现有 4 个预设配置文件对比：

| 配置文件 | `epochs_tile` | `epochs_detector` | `epochs_locator` | `boards_per_epoch` | `val_boards` | `batch_size` | `det/loc_bs` | `lr` | `num_workers` | 适用场景 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `configs/smoke.json` | 5 | 3 | 3 | 64 | 16 | 64 | 8 / 8 | 0.001 | 0 | 端到端冒烟与链路回归验证 |
| `configs/full.json` | 60 | 40 | 40 | 400 | 60 | 64 | 8 / 8 | 0.001 | 2 | 标准全量训练基线 |
| `configs/custom_tile_70epochs.json` | 70 | 40 | 40 | 400 | 60 | 64 | 8 / 8 | 0.001 | 2 | 70 轮分类增强版本 |
| `configs/custom_both_100epochs.json` | 100 | 100 | 100 | 400 | 60 | 64 | 8 / 8 | 0.001 | 2 | **当前最新配置**（三阶段 100 轮） |

---

### 4.2 `train_cnn.py` — 核心训练脚本

直接运行本地或云端已解压工作目录的训练流水线：

```powershell
# 查看帮助
.venv\Scripts\python.exe vision_training\train_cnn.py --help

# 示例：仅训练 tile 与 detector（100 轮配置）
python vision_training/train_cnn.py --config vision_training/configs/custom_both_100epochs.json --stage tile,detector

# 示例：仅训练 locator，并临时覆盖轮数与学习率
python vision_training/train_cnn.py --config vision_training/configs/custom_both_100epochs.json --stage locator --epochs-locator 60 --lr 0.0008
```

完整 CLI 参数列表（共 19 个选项）：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--config <path>` | **必填** | JSON 超参配置文件路径（如 `vision_training/configs/custom_both_100epochs.json`） |
| `--stage <stages>` | `all` | 要运行的训练阶段：`all`（依次执行 `tile,detector,locator`）、单阶段（`tile` / `detector` / `locator`）或逗号分隔子集（如 `tile,detector`） |
| `--data-dir <dir>` | `vision_training/data_set` | 真实切片数据集目录（要求包含分类标签文件夹，忽略 `table/`） |
| `--output-dir <dir>` | `vision_training/outputs` | 模型权重、ONNX、`labels.json`、`training_summary.json` 与可视化输出目录 |
| `--sample-screenshot <path>` | `None` | 可选：指定整桌截图用于合成数据背景/生成 `sample_annotated_detector.png`（不传时若存在本地测试图会自动回退选取） |
| `--epochs-tile <int>` | 取自 JSON | 覆盖 `epochs_tile` |
| `--epochs-detector <int>` | 取自 JSON | 覆盖 `epochs_detector` |
| `--epochs-locator <int>` | 取自 JSON | 覆盖 `epochs_locator` |
| `--boards-per-epoch <int>` | 取自 JSON | 覆盖 `boards_per_epoch` |
| `--val-boards <int>` | 取自 JSON | 覆盖 `val_boards` |
| `--batch-size <int>` | 取自 JSON | 覆盖 `batch_size` |
| `--detector-batch-size <int>` | 取自 JSON | 覆盖 `detector_batch_size` |
| `--locator-batch-size <int>` | 取自 JSON | 覆盖 `locator_batch_size` |
| `--lr <float>` | 取自 JSON | 覆盖 `lr` |
| `--seed <int>` | 取自 JSON | 覆盖 `seed` |
| `--device <dev>` | 取自 JSON | 覆盖 `device`（`auto` / `cuda` / `tpu` / `xla` / `cpu`） |
| `--num-workers <int>` | 取自 JSON | 覆盖 `num_workers` |
| `--export-onnx` / `--no-onnx` | 取自 JSON | 覆盖 `export_onnx`（强制开启或关闭 ONNX 导出与数值校验） |

---

### 4.3 `start_training.py` — 本地 / Colab 统一调度器

`start_training.py` 支持本地直接训练（`--target local`）或通过 **Google Colab REST API** 自动申请 GPU/TPU 运行时、上传轻量训练代码包 `mahjong_cnn_bundle.zip`、在云端通过 `rclone` 或 Google Drive 拉取/同步数据集与训练产物并回收运行时。

> **代码与数据分离设计**：
> `build_training_bundle()` 生成的 `vision_training/build/mahjong_cnn_bundle.zip` 仅包含训练代码、`configs/`、`test/` 与 `requirements.txt`（**不包含**根目录 `mahjongsoul_advisor.py` 与 `data_set/` 图片，也不含本地敏感凭据）。训练图片建议提前打包上传至 Google Drive 的 `data_set.zip`，通过 `--drive-mount-method rclone` 拉取至云端本地 SSD 训练，结束后将 `outputs/` 回传 Drive 并下载回本地。

#### 完整 CLI 参数列表（共 25 个选项）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--target {colab,local}` | `colab` | 执行目标：`colab` 走远程 REST API 调度，`local` 在本机直接启动 `train_cnn.py` |
| `--config <path>` | **必填**（非 `--list-specs` 时） | JSON 训练配置文件路径 |
| `--stage <stages>` | `all` | 同 `train_cnn.py`：`all` / `tile` / `detector` / `locator` 或逗号组合 |
| `--data-dir <dir>` | `vision_training/data_set` | 本地数据集目录（主要供 `--target local` 使用） |
| `--build-dir <dir>` | `vision_training/build` | 打包输出目录（存放 `mahjong_cnn_bundle.zip`） |
| `--output-dir <dir>` | `vision_training/outputs` | 训练结果本地保存目录 |
| `--package-only` | `False` | 仅打包生成 `mahjong_cnn_bundle.zip`，不执行实际训练 |
| `--accelerator <spec>` | `T4` | Colab 加速器规格：GPU（`T4`、`L4`、`G4`、`A100`、`H100`）、TPU（`V5E1`、`V6E1`）、CPU（`NONE`）或自动选型（`AUTO`：按 `T4 > L4 > G4 > A100 > H100 > V6E1 > V5E1` 顺序探测可用配额） |
| `--high-mem` | `False` | 申请高内存（High-RAM）Colab 运行时 |
| `--access-token <str>` | `None` | 手动传入 Google OAuth2 Access Token |
| `--token-file <path>` | `None` | 包含 Access Token 的文本文件（或配合 `GOOGLE_OAUTH_ACCESS_TOKEN` / ADC / `gcloud auth print-access-token`） |
| `--quota-project <id>` | `None` | GCP Quota Project ID（与 `--token-file` / ADC 配合使用） |
| `--api-base-url <url>` | Colab 官方 API | 自定义 Colab API Endpoint（调试或代理用） |
| `--runtime-name <name>` | `None` | 复用或指定已有的 Colab 运行时名称 |
| `--runtime-id <id>` | `None` | 复用已有运行时 ID（如 `projects/.../locations/.../runtimes/...`） |
| `--keep-runtime` | `False` | 训练完成后保留 Colab 运行时不主动释放 |
| `--list-specs` | `False` | 查询当前账号在 Colab 上实际可用的 GPU/TPU 规格并退出（无需 `--config`） |
| `--run-remote-tests` | `False` | 在云端训练开始前先运行 `vision_training/test` 单元测试 |
| `--timeout <sec>` | `7200.0` | 单次远程等待超时时间（秒） |
| `--wait-interval <sec>` | `30.0` | 算力配额不足或待命时的重试间隔（秒） |
| `--wait-retries <int>` | `50` | 最大等待重试次数（设 `0` 则失败不重试） |
| `--drive-mount-method <m>` | `none` | 云端数据集获取与结果回传方式：`none`（不挂载，仅靠本地包）、`drive_mount`（尝试官方 Drive 挂载）、`rclone`（推荐：通过本地导出的 `rclone.conf` 直接与 Google Drive 高速同步 `data_set.zip` 与 `outputs/`） |
| `--rclone-remote <name>` | `gdrive` | `rclone.conf` 中的 Remote 名称 |
| `--rclone-config <path>` | `None` | 指定 `rclone.conf` 路径（不传时按标准环境变量/默认路径自动查找） |
| `--drive-data-dir <path>` | `/content/drive/MyDrive/AI/data_set` | Google Drive 端的数据集根目录（同时作为 `rclone` 提取云端子路径的映射基准，对应远端 `AI/data_set`） |
| `--drive-project-dir <path>` | `/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play` | Google Drive 端的项目产物备份目录 |

#### 常用启动命令示例

```powershell
# 1. 查询当前账号可用的 Colab 加速器规格
.venv\Scripts\python.exe vision_training\start_training.py --list-specs

# 2. 仅生成训练上传包（不联网触发训练）
.venv\Scripts\python.exe vision_training\start_training.py --package-only --config vision_training\configs\custom_both_100epochs.json

# 3. 通过 Colab T4 + rclone 自动拉取 Drive 数据集训练（如仅补训 locator）
.venv\Scripts\python.exe vision_training\start_training.py `
  --target colab `
  --config vision_training\configs\custom_both_100epochs.json `
  --stage locator `
  --accelerator T4 `
  --drive-mount-method rclone

# 4. 本机直接训练（需要本地 Python 环境已安装 PyTorch / ONNX）
python vision_training/start_training.py --target local --config vision_training/configs/smoke.json --stage tile
```

> **TPU 注意事项**：当 `--accelerator` 为 `V5E1` / `V6E1`（或 `--accelerator AUTO` 回退到 TPU）时，`start_training.py` 会自动注入 `torch_xla` 检查逻辑，并在云端将参数设备自动解析为 `tpu`；若云端未装 `torch_xla` 会即时报错退出。

#### Colab 网页端手动训练 (`colab_train_cnn.ipynb`)

如果不使用 REST API 命令行调度，也可在 Google Colab 网页打开 [colab_train_cnn.ipynb](colab_train_cnn.ipynb)，挂载 Google Drive 后直接依次执行 Cell（挂载 Drive -> 配置依赖与解压数据集 -> 运行 `train_cnn.py` -> 回传 ONNX 与日志）。

---

## 5. 本地推理与集成调用

### 5.1 `infer_screenshot.py` — 截图识别与可视化验证

使用已导出到 `vision_training/outputs/` 的 `.onnx` 模型直接验证任意截图：

```powershell
# 模式 A: 混合模式（经典棋盘几何切牌 + tile_cnn.onnx 分类 + 可选 MahjongAdvisor 启发式对比）
.venv\Scripts\python.exe vision_training\infer_screenshot.py `
  --image test_data\测试图21.png `
  --mode hybrid

# 模式 B: 纯端到端检测器模式（board_detector.onnx 框选与初筛 + tile_cnn.onnx 二次分类精修）
.venv\Scripts\python.exe vision_training\infer_screenshot.py `
  --image vision_training\data_set\table\window_20261207_191716_609_raw.png `
  --mode detector `
  --score-thresh 0.35

# 模式 C: 几何定位器模式（需先完成 tile_locator.onnx 训练）
.venv\Scripts\python.exe vision_training\infer_screenshot.py `
  --image test_data\测试图14.png `
  --mode locator
```

`infer_screenshot.py` 完整 CLI 参数（共 10 个选项）：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--image <path>` | **必填** | 待识别 PNG/JPG 截图路径 |
| `--mode {detector,hybrid,locator}` | `detector` | 推理模式：`detector`（纯检测+分类精修）、`hybrid`（`MahjongAdvisor` 几何切框+CNN 分类）、`locator`（定位器切框+CNN 分类） |
| `--detector-model <path>` | `vision_training/outputs/board_detector.onnx` | 检测器 ONNX 模型路径 |
| `--locator-model <path>` | `vision_training/outputs/tile_locator.onnx` | 定位器 ONNX 模型路径 |
| `--tile-model <path>` | `vision_training/outputs/tile_cnn.onnx` | 单牌分类器 ONNX 模型路径 |
| `--out <path>` | `vision_training/outputs/infer_<stem>_<mode>.png` | 标注可视化图输出路径 |
| `--json-out <path>` | `vision_training/outputs/infer_<stem>_<mode>.json` | 结构化识别结果 JSON 输出路径（含耗时、检测框坐标、置信度与分类标签） |
| `--score-thresh <float>` | `0.35` | `detector` / `locator` 中心点热图置信度阈值 |
| `--nms-iou <float>` | `0.45` | 非极大值抑制（NMS）IoU 阈值 |
| `--bad-reject-thresh <float>` | `0.55` | 当 `tile_cnn.onnx` 判定为 `bad` 类且概率 ≥ 该阈值时剔除对应误检框 |

### 5.2 主程序集成 (`mahjongsoul_advisor.py`)

本地验证与实战可直接通过根目录 [mahjongsoul_advisor.py](../mahjongsoul_advisor.py) 加载 `vision_training/outputs/` 下的模型：

```powershell
# 使用 CNN 识别单张截图（推荐默认 hybrid 管线）
.venv\Scripts\python.exe mahjongsoul_advisor.py --image test_data\测试图21.png --use-cnn

# 实时窗口捕获并启用 CNN + 何切分析
.venv\Scripts\python.exe mahjongsoul_advisor.py --live --use-cnn

# 使用独立集成测试跑批对比 9 张真值图
.venv\Scripts\python.exe test\run_integration_tests.py --use-cnn
```

---

## 6. 数据集收集与去重工具 (`deduplicate_dataset.py`)

### 6.1 切片采集与 MPSZ 标签命名

运行主程序 `--save-tiles` 时会自动把每局切片写入 `vision_training/data_set/<标签>/`，也可人工放入按标签分目录的图像：

- **标准牌面（37 类）**：`1m`–`9m`（万）、`1p`–`9p`（筒）、`1s`–`9s`（索）、`0m`/`0p`/`0s`（红宝牌 5）、`1z`–`7z`（东南西北白发中）。
- **负样本类别（1 类）**：`bad`（空牌槽、牌背、遮挡或边界框截断，用于抑制检测器误检）。

> 根目录 `AGENTS.md` / `mahjongsoul_advisor.py` 读写含中文路径图像均统一使用 `np.fromfile` + `cv2.imdecode` 与 `cv2.imencode` + `Path.write_bytes`。

### 6.2 `deduplicate_dataset.py` 完整参数说明

用于计算单牌或大图的视觉相似度（`0–1000` 标度，像素均方根 + 结构比较）、删除重复冗余截图，并可批量生成副露/杠牌所需的横躺旋转增强样本（`*_rot90l.*`）：

```powershell
# 预览递归去重结果（不实际删除文件）
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py --recursive --dry-run

# 指定目录执行去重（自定义阈值 970）
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py vision_training\data_set -r -t 970

# 在去重后自动补全缺失的逆时针 90 度横置牌增强样本 (*_rot90l.png)
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py --recursive --rotate-left
```

完整 CLI 参数列表（共 8 个参数）：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `path`（位置参数） | `vision_training/data_set` | 目标图像目录（与 `--dir` 互斥） |
| `--dir <path>` | `None` | 目标图像目录（显式参数形式，与位置参数 `path` 互斥） |
| `-t, --threshold <float>` | `960` | 相似度判重阈值（范围 `0–1000`，默认 `960` 对应 96.0% 相似即判为重复） |
| `-r, --recursive` | `False` | 递归处理所有子目录（每个子目录独立去重；启用 `--rotate-left` 时跳过 `table/` 目录） |
| `--dry-run` | `False` | 干跑模式：只统计与打印计划删除/生成的路径，不修改磁盘文件 |
| `-v, --verbose` | `False` | 打印每组重复图片及相似度明细 |
| `--workers <int>` | `8` | 并发图像读取与特征预处理线程数 |
| `--rotate-left` | `False` | 在（非预览）去重后，为每个正立牌样本生成 `_rot90l` 逆时针 90° 横置副本（自动跳过已有 `_rot90l` 样本及 `table/` 目录） |

---

## 7. 单元测试

`vision_training/test/` 下包含全部模块回归测试：

```powershell
# 运行 start_training（打包逻辑 / 参数传递 / rclone / Colab API Mock）测试
.venv\Scripts\python.exe -m unittest -v vision_training/test/test_start_training.py

# 运行整个 vision_training/test 测试套件
.venv\Scripts\python.exe -m unittest discover -s vision_training/test -v
```

> 说明：若当前本地 `.venv` 未安装 `torch` / `onnx`，`test_cnn_pipeline.py` 中的部分 PyTorch/ONNX 端到端用例会自动 `skip`；全部与打包/调度/去重相关的纯 Python 与 OpenCV 用例均可在本地完整通过。云端训练可通过 `start_training.py --run-remote-tests` 在拥有 PyTorch 的 Colab 环境中执行完整测试。
