# 雀魂视觉训练模块 (`vision_training`)

本模块负责雀魂牌面图像的数据清洗整理、从零初始化训练（`tile` 牌面分类、`detector` 整桌端到端检测、`locator` 几何定位）、导出的 ONNX 模型本地推理、性能剖析以及单元测试。按当前工程设计：**Colab 云端仅负责模型训练**（`mahjong_cnn_bundle.zip` 仅打包训练代码与配置，不含根目录推理脚本），训练产物下载回本地 `outputs/` 后，由本地 `infer_screenshot.py` 与 `mahjongsoul_advisor.py` 加载推理。

---

## 1. 目录结构

```text
vision_training/
├── README.md                        # 本说明文档（目录结构、性能剖析与优化路线、参数详解及清洗工具）
├── start_training.py                # 统一训练启动器（本地 / Colab REST API 自动打包、调度与 --existing-runtime 复用）
├── colab_runtime_manager.py         # Colab 算力单例守护进程管理工具（specs/acquire/stop/status/list/get/release/long-keepalive/cancel-long-keepalive/exit）
├── train_cnn.py                     # PyTorch 训练与 ONNX (opset 13) 导出主脚本
├── infer_screenshot.py              # 本地 ONNX 截图推理验证工具（detector / hybrid / locator）
├── clean_dataset.py                 # 数据集清洗工具（视觉相似度去重与逆时针 90° 横置增强）
├── colab_train_cnn.ipynb            # Colab 网页端手动挂载 Drive 训练 Notebook
├── cnn/                             # 模型、数据集与合成牌桌核心包
│   ├── __init__.py
│   ├── constants.py                 # 类别映射（37+bad）、输入尺寸与合法配置项校验
│   ├── dataset.py                   # 真实切片扫描/划分/增强、合成牌桌与定位器采样
│   ├── models.py                    # MahjongTileCNN / MahjongDetectorCNN / MahjongLocatorCNN
│   └── synthetic_board.py           # 合成整桌真值生成器
├── configs/                         # 显式训练超参配置（14 项必填键，无内置默认超参；仅保留 2 份 100 轮训练模板 + 1 份保活内部配置，其余临时 JSON 由 .gitignore 自动忽略）
│   ├── gpu_100epochs.json           # GPU 正式 100 轮三阶段训练模板（device="cuda", precision="auto", bs=64, det/loc_bs=8, lr=0.001）
│   ├── tpu_100epochs.json           # TPU 正式 100 轮三阶段高吞吐 BF16 训练模板（device="tpu", precision="bf16", bs=128, det/loc_bs=32, lr=0.0014, num_workers=8）
│   └── keepalive_detector_5epochs.json # long-keepalive 专用的 5 轮 detector 保活内部配置（400 boards/epoch，export_onnx=false）
├── test/                            # 模块单元测试（unittest）
│   ├── __init__.py
│   ├── test_cnn_pipeline.py         # 数据集扫描、模型前向/导出、包结构集成测试
│   ├── test_clean_dataset.py        # 数据清洗、相似度计算与左旋增强测试
│   ├── test_colab_runtime_manager.py # Colab 算力单例守护进程、普通/长效保活、状态探针与 exit 全流程模拟测试
│   └── test_start_training.py       # 打包逻辑、参数透传、rclone 与 Colab REST API 模拟测试
├── keepalive_data_set/              # Git 跟踪的独立轻量保活数据集（38 类 × 2 张 = 76 张 PNG，专供 long-keepalive 使用，无需 Google Drive）
├── data_set/                        # 本地真实切片与整桌背景目录（图片默认 gitignored，保留 .gitkeep）
│   ├── tile/                        # 按 37 类 MPSZ + bad 分类存放的单牌切片目录
│   └── table/                       # 整桌窗口原图与检测框（data_set.zip 整体打包上传，clean_dataset.py 跳过此目录）
├── build/                           # start_training.py 生成的 mahjong_cnn_bundle.zip（gitignored）
└── outputs/                         # 导出的 .pt / .onnx / labels.json / summary / 曲线图（gitignored）
```

---

## 2. 模型架构概览

所有模型均位于 [cnn/models.py](cnn/models.py)，全部从零随机初始化训练，并导出为 **ONNX opset 13**（兼容 OpenCV `cv2.dnn` CPU 推理）：

1. **`MahjongTileCNN`（`tile` 阶段）**
   - **输入**：`1 × 3 × 64 × 64` 归一化 BGR/RGB 切片（`TILE_INPUT_SIZE=64`，自动兼容正方形手牌与旋转横牌）。
   - **网络结构**：通道配置为 `3 → 32 → 48 → 64 → 128 → 256 → 384`，4 个 stage 各含 2 个标准 `3×3` 残差块（共 **18 层标准稠密 `3×3` 卷积** + 4 层 `1×1` shortcut），stem 在 `64×64` 与 `32×32` 保持高分辨率。
   - **输出**：`38` 类 logits（37 类 MPSZ + 1 类 `bad` 背景/误切负样本）。
2. **`MahjongDetectorCNN`（`detector` 阶段）**
   - **输入**：`1 × 3 × 640 × 640` 整桌图像（`DETECTOR_INPUT_SIZE=640`，`DETECTOR_STRIDE=4`，特征图 `160 × 160`）。
   - **输出（Anchor-free 多头）**：`hm_logits`（前景中心点热图 `1×160×160`）、`box_pred`（归一化的 `dx, dy, w, h` 边界框 `4×160×160`）、`cls_logits`（牌面类别分布 `37×160×160`）。
3. **`MahjongLocatorCNN`（`locator` 阶段）**
   - **输入**：`1 × 3 × 640 × 640` 整桌图像（`LOCATOR_INPUT_SIZE=640`，`LOCATOR_STRIDE=4`，`LOCATOR_BASE_CHANNELS=32`，`LOCATOR_FPN_CHANNELS=96`）。
   - **定位**：轻量 4-slot 几何回归 + FPN 检测头，专为低资源场景快速回归牌框几何位置（常配合 `MahjongTileCNN` 分类使用）。

---

## 3. 推理耗时剖析与后续优化路线

### 3.1 推理耗时异常排查与性能剖析

> **问题背景**：不使用模型推理（纯传统 CV）在 Windows 上单图仅 ~326–554 ms，但接入 `tile_cnn.onnx` 后早期在 Linux VM 上实测单图耗时达到 `1.7–7.5 s`（平均 `4.31 s`），显著慢于预期。

#### 同机逐阶段实测拆分（`mahjongsoul_advisor.analyze_mahjong_image`）

| 测试图 | 亮牌数 (`classify_tile` 调用次数) | 传统 CV 总耗时 | 传统 CV 分类耗时 | CNN Hybrid 总耗时 | CNN 推理耗时 (`_forward_probs`) | 几何分割/其他耗时 |
|---|---:|---:|---:|---:|---:|---:|
| `自家副露_明杆.png` | 20 | 704.0 ms | 105.4 ms（**5.27 ms/张**） | 2,342.0 ms | 1,385.5 ms（**69.27 ms/张**） | ~780–956 ms |
| `测试图_12.png` | 58 *(2张暗杠牌背跳过)* | 1,012.6 ms | 229.2 ms（**3.95 ms/张**） | 5,278.8 ms | 4,498.0 ms（**77.55 ms/张**） | ~781 ms |
| `下家立直.png` | 66 | 1,069.3 ms | 289.2 ms（**4.38 ms/张**） | 7,140.9 ms | 6,239.5 ms（**94.54 ms/张**） | ~780–902 ms |
| `测试图_13.png` | 87 | 2,034.7 ms | 503.3 ms（**5.79 ms/张**） | 6,784.7 ms | 5,602.9 ms（**64.40 ms/张**） | ~1,182 ms |

#### 补充微基准测试（OpenCV `5.1.0`，`cv2.getNumThreads() == 2`）

- **模型冷加载耗时**（`cv2.dnn.readNetFromONNX` 解析 ~31 MB 权重）：**`711.6 ms`**（每次单图 CLI 启动都会触发；`--watch` 常驻模式下仅加载一次）。
- **单张牌内部拆分**（20 次平均）：图像预处理（`letterbox_square_rgb + normalize_rgb_chw`）仅 **`0.27 ms`**，`cv2.dnn.forward()` 占 **`62.90 ms`**（> 99.5%）。
- **线程数影响**（`batch=1`）：1 线程 `98.07 ms/张`、2 线程 `57.01 ms/张`、4 线程 `82.89 ms/张`（超物理核数发生线程争用反而变慢）。
- **Batch 大小影响**：

| Batch 大小 | 单 Batch 耗时 | 均摊单张耗时 | 相对 `batch=1` 提速 |
|---:|---:|---:|---:|
| 1 | 68.12 ms | 68.12 ms/张 | 1.00× |
| 8 | 451.77 ms | 56.47 ms/张 | 1.21× |
| 16 | 808.89 ms | **50.56 ms/张** | **1.35×** |
| 32 | 1,968.89 ms | 61.53 ms/张 | 1.11× |
| 64 | 3,943.97 ms | 61.62 ms/张 | 1.11× |

- **排查结论**：`classify_tile` 对每张亮牌只调用恰好 **1 次**（无重复调用），性能瓶颈 100% 集中在单次 `cv2.dnn.forward()` 过慢。
- **`cv2.dnn.getPerfProfile()` 逐层耗时 Top 10**（单张 27 层总计 `66.58 ms`）：
  - `/stage2/stage2.0/conv1/Conv`：6.03 ms
  - `/stage1/stage1.1/conv2/Conv`：5.38 ms
  - `/stage1/stage1.1/conv1/Conv`：5.04 ms
  - `/stage2/stage2.1/conv2/Conv`：4.79 ms
  - `/stage1/stage1.0/conv2/Conv`：3.98 ms
  - `/stage3/stage3.1/conv2/Conv`：3.94 ms
  - `/stage1/stage1.0/conv1/Conv`：3.92 ms
  - `/stage3/stage3.0/conv2/Conv`：3.89 ms
  - `/stage2/stage2.0/conv2/Conv`：3.84 ms
  - `/stage3/stage3.1/conv1/Conv`：3.78 ms

---

### 3.2 推理耗时的根本原因（按影响主次排序）

#### 原因 1（最核心）：`MahjongTileCNN` 并非轻量网络，而是 ResNet-18 量级的重型 CNN
- [cnn/models.py](cnn/models.py) 中 `MahjongTileCNN` 通道配置为 `3 → 32 → 48 → 64 → 128 → 256 → 384`，4 个 stage 各含 **2 个标准 `3×3` 残差块**（共 **18 层标准稠密 `3×3` 卷积** + 4 层 `1×1` shortcut），且 stem 在 `64×64` 与 `32×32` 保持高分辨率；[train_cnn.py](train_cnn.py) 将 `width_mult` 硬编码为 `1.0`。
- 精确计算结果：
  - **参数量**：**`7.76M` 参数**（FP32 权重 ~30–31 MB，为 MobileNetV2 的 2.2 倍）。
  - **单牌计算量**：**`510.3M MACs = 1.02 GFLOPs / 张`**（对比：标准 ResNet-18 跑一张 `224×224` ImageNet 图像才 `1.8 GFLOPs`）。
  - **整帧计算量**：一局截图含 60–87 张牌，累计需执行 **`61–89 GFLOPs`**——相当于每帧在 CPU 上完整跑 **34–50 遍 ResNet-18**！
- 对 `64×64`、38 类固定牌面识别任务而言属于严重过参数化。

#### 原因 2：`--mode hybrid` 保留全部传统几何分割 + `batch=1` 逐张串行前向
- [mahjongsoul_advisor.py](../mahjongsoul_advisor.py) 在 `hybrid` 模式下仍然执行全套传统几何定位（窗口检测 + 透视校正 + 手牌/牌河/副露分割，Linux 虚拟机约 `~780–1,180 ms`，Windows 物理机约 `~300–450 ms`），仅把原本 `4–5 ms/张` 的传统单牌模板分类替换成了 CNN；只要 CNN 单张耗时高于 `4 ms`，`hybrid` 总耗时就必然慢于纯传统 CV。
- 所有牌在 `for` 循环中逐张以 `batch=1` 送入 `self._net.setInput(nchw)` → `forward()`，未收集整图全部牌切片做批量前向推理。

#### 原因 3：推理后端仅为纯 CPU FP32 的 OpenCV DNN
- 当前 `.venv` 未安装 `onnxruntime`，仅依赖 OpenCV DNN 跑 FP32 权重，缺乏 ONNX Runtime 的图融合优化、高效多线程 SGEMM 以及 INT8 动态/静态量化支持。

#### 原因 4：Linux 虚拟机测试环境 CPU 核数少且屏蔽 AVX2/FMA 指令集
- 剖析时所用 Linux VM 仅 **2 核 vCPU（无超线程）**，虚拟化层**屏蔽了 `avx2`、`fma`（FMA3）与 `avx512f`**（仅暴露到 `avx`），导致 OpenCV DNN 内置的 AVX2/FMA3/AVX-512 加速核全部无法启用。纯传统 CV 在该环境下也要 `704–2,035 ms`（平均 `1,098 ms`，Windows 物理机为 `326–554 ms`，差距约 2–4 倍）。
- **但即使在 Windows 多核 + AVX2 物理机上**：由于单帧算力仍高达 `61–89 GFLOPs`，使用 OpenCV DNN 逐张跑当前 ~30 MB 模型依然需要 `~0.8–2.0 s`，仍慢于纯传统 CV 的 `~500 ms`。因此核心解决方向仍是模型轻量化与批量推理。

---

### 3.3 后续优化方向（详细路线）

#### 性能优化路线（按投入产出比排序）

| 优先级 | 优化项 | 具体方案 | 预期效果 |
|---|---|---|---|
| **P0（最关键）** | **模型轻量化** | ① 在 [train_cnn.py](train_cnn.py) 开放 `width_mult`（如 `0.25`：参数量降到 ~0.50M / 2 MB、算力 ~68 MFLOPs，直接快 **15×**）；<br>② 进一步将残差块改为 **MobileNet 风格深度可分离卷积（DWConv + PWConv）**，压缩至 `< 0.3M 参数 / < 1 MB / ~15–25 MFLOPs` | 单牌 CPU 推理从 `65–95 ms` 降至 **`< 1–2 ms`**（整图 60 张牌 `< 60–100 ms`，提速 **15×–50×**），同时保持 99%+ 准确率 |
| **P1（零训练成本）** | **整图批量推理** | 在 `TileCnnBackend` 新增 `classify_tiles_batch(crops)`，在 [mahjongsoul_advisor.py](../mahjongsoul_advisor.py) 中合并手牌 + 牌河 + 副露切片按 `batch=16` 统一前向 | 立即减少 Python/C++ 调用与内存搬运开销，直接提速 **25%–35%** |
| **P2（推理加速）** | **可选 `onnxruntime` + INT8 / DirectML** | 保留 OpenCV DNN 零依赖回退，检测到 `onnxruntime` 时优先使用（Windows 可直接启用 CPU AVX2+INT8 量化或 DirectML GPU 加速） | CPU 端再提速 **2×–4×**，GPU 端整图分类可压至 **`< 10 ms`** |
| **P3（常驻提速）** | **`--watch` 跨帧切片缓存** | 在持续监视模式下复用已加载模型（免去 `711.6 ms` 冷加载耗时），并对位置/像素未变化的牌河与副露槽位跳过重复分类 | 实时监视单帧增量识别耗时可稳定控制在 **`< 100–200 ms`** |

#### 精度与泛化补充优化方向

1. **检测器跨域与小目标增强**：在 [cnn/synthetic_board.py](cnn/synthetic_board.py) 与合成训练集中增加全屏桌面缩放比例、不同窗口尺寸及真实桌面 UI 负样本背景，改善高分辨率全桌面截图中对小牌（如 `0s`）及小窗口的漏检，并抑制牌山背面的误检。
2. **完成 `locator` 训练与联调**：在 Colab 执行 `--stage locator` 训练产出 `tile_locator.onnx`，随后使用 `infer_screenshot.py --mode locator` 验证定位+分类联合效果。
3. **难例与稀缺类别数据扩充**：持续补充带有宝牌斜向白色高光/流光的切片（如 `5p`）以及稀缺类别样本（尤其赤宝牌 `0m`、`0p`、`0s` 与部分万/筒/索子牌的各家角度切片）。

---

## 4. 训练配置与完整参数详解

### 4.1 JSON 训练配置（`vision_training/configs/`）

`train_cnn.py` **没有内置默认超参数**，运行训练时必须通过 `--config` 指定 JSON 配置文件（可通过 CLI 参数单项覆盖）。配置文件必须包含且仅允许以下 **14 个键**（定义于 [cnn/constants.py](cnn/constants.py) `ALLOWED_CONFIG_KEYS`）：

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
| `device` | `"auto"` / `"cuda"` / `"tpu"` / `"xla"` / `"cpu"` | 训练设备（支持 NVIDIA GPU 与 Google Cloud TPU `torch_tpu` / `torch_xla`） |
| `precision` | `"auto"` / `"bf16"` / `"fp16"` / `"fp32"` | 训练数值精度：`auto`（CUDA Ampere+ 选 `bf16` 且关闭 `GradScaler`，T4 等旧卡选 `fp16` + `GradScaler`，TPU 强制校验 `bf16`，CPU 选 `fp32`）；显式指定不支持的精度或 autocast 校验失败时**立即报错退出，绝不静默降级** |
| `num_workers` | `int >= 0` | PyTorch `DataLoader` 工作进程数（Windows 本地调试建议设 `0`） |
| `export_onnx` | `bool` | 训练结束后是否导出 `.onnx` 并做数值一致性校验 |

仓库内仅跟踪 **2 份正式 100 轮训练预设模板**（GPU 与 TPU 各 1 份）以及 `colab_runtime_manager.py long-keepalive` 专用的内部保活配置；其他临时调整参数生成的训练 JSON 请存放于临时目录（如 `/tmp/` 或会话 `scratch/`，`start_training.py` 支持直接传入外部路径），即使临时置于 `vision_training/configs/` 也会被 `.gitignore` 自动忽略、不会提交到 Git：

| 配置文件 | `epochs` (`tile/det/loc`) | `boards` (`train/val`) | `batch_size` | `det/loc_bs` | `lr` | `device` / `precision` | `num_workers` | `export_onnx` | 适用场景 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `configs/gpu_100epochs.json` | `100 / 100 / 100` | `400 / 60` | `64` | `8 / 8` | `0.001` | `cuda` / `auto` | `2` | `true` | **GPU 预设模板**（T4/L4/A100/H100 正式 100 轮训练） |
| `configs/tpu_100epochs.json` | `100 / 100 / 100` | `400 / 60` | `128` | `32 / 32` | `0.0014` | `tpu` / `bf16` | `8` | `true` | **TPU 预设模板**（TPU v5e/v6e 高吞吐 100 轮 BF16 训练，对齐 128-lane MXU） |
| `configs/keepalive_detector_5epochs.json` | `1 / 5 / 1` | `400 / 60` | `64` | `8 / 8` | `0.001` | `auto` / `auto` | `2` | `false` | `colab_runtime_manager.py long-keepalive` 内部周期性保活（不用于正式训练） |

---

### 4.2 `train_cnn.py` — 核心训练脚本

直接运行本地或云端已解压工作目录的训练流水线：

```powershell
# 查看帮助
.venv\Scripts\python.exe vision_training\train_cnn.py --help

# 示例：仅训练 tile 与 detector（GPU 100 轮模板）
python vision_training/train_cnn.py --config vision_training/configs/gpu_100epochs.json --stage tile,detector

# 示例：仅训练 locator，并临时覆盖轮数与学习率
python vision_training/train_cnn.py --config vision_training/configs/tpu_100epochs.json --stage locator --epochs-locator 60 --lr 0.0008
```

完整 CLI 参数列表（共 21 个选项）：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--config <path>` | **必填** | JSON 超参配置文件路径（如 `vision_training/configs/gpu_100epochs.json` 或 `vision_training/configs/tpu_100epochs.json`） |
| `--stage <stages>` | `all` | 要运行的训练阶段：`all`（依次执行 `tile,detector,locator`）、单阶段（`tile` / `detector` / `locator`）或逗号分隔子集（如 `tile,detector`） |
| `--data-dir <dir>` | `vision_training/data_set` | 真实切片数据集目录（支持 `tile/<class>/` 与直接 `<class>/` 布局，自动忽略 `table/`） |
| `--output-dir <dir>` | `vision_training/outputs` | 模型权重、ONNX、`labels.json`、`training_summary.json` 与可视化输出目录 |
| `--sample-screenshot <path>` | `None` | 可选（仅限手动本地运行 `train_cnn.py`）：训练结束后于本机生成样本图推理标注；`start_training.py` 调度（Colab/本地）不会自动传入该参数，推理应由本地 `infer_screenshot.py` 独立执行 |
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
| `--precision <p>` | 取自 JSON | 覆盖 `precision`（`auto` / `bf16` / `fp16` / `fp32`；不支持的设备/精度组合直接报错退出，不静默降级） |
| `--num-workers <int>` | 取自 JSON | 覆盖 `num_workers` |
| `--export-onnx` / `--no-onnx` | 取自 JSON | 覆盖 `export_onnx`（强制开启或关闭 ONNX 导出与数值校验） |
| `--tpu-compile <mode>` | `auto` | TPU 图编译模式：`auto`（探测并启用融合编译后端，不可用时显式告警并记录）、`on`（强制要求通过融合编译探针，失败直接报错退出）、`off`（显式关闭） |

---

### 4.3 `start_training.py` — 本地 / Colab 统一调度器

`start_training.py` 支持本地直接训练（`--target local`）或通过 **Google Colab REST API** 自动申请 GPU/TPU 运行时、上传轻量训练代码包 `mahjong_cnn_bundle.zip`、在云端通过 `rclone` 或 Google Drive 拉取/同步数据集与训练产物并回收运行时。

> **代码与数据分离设计**：
> `build_training_bundle()` 生成的 `vision_training/build/mahjong_cnn_bundle.zip` 仅包含训练代码、`configs/` 与 `test/`（**不包含**根目录 `mahjongsoul_advisor.py`、`infer_screenshot.py`、样本截图及 `data_set/` 图片，也不含本地敏感凭据）。训练图片建议提前打包上传至 Google Drive 的 `data_set.zip`，通过 `--drive-mount-method rclone` 拉取至云端本地 SSD 训练，结束后将 `outputs/` 回传 Drive 并下载回本地。

#### 完整 CLI 参数列表（共 27 个选项）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--target {colab,local}` | `colab` | 执行目标：`colab` 走远程 REST API 调度，`local` 在本机直接启动 `train_cnn.py` |
| `--config <path>` | **必填**（非 `--list-specs` 时） | JSON 训练配置文件路径 |
| `--stage <stages>` | `all` | 同 `train_cnn.py`：`all` / `tile` / `detector` / `locator` 或逗号组合 |
| `--data-dir <dir>` | `vision_training/data_set` | 本地数据集目录（打包与上传整个 `data_set/`，不区分 `tile/` 与 `table/`，含图片与 `*_boxes.txt` 等标注文件，仅跳过 `.gitkeep` 等占位文件，由训练代码按模型读取对应子目录） |
| `--build-dir <dir>` | `vision_training/build` | 打包输出目录（存放 `mahjong_cnn_bundle.zip`） |
| `--output-dir <dir>` | `vision_training/outputs` | 训练结果本地保存目录 |
| `--package-only` | `False` | 仅打包生成 `mahjong_cnn_bundle.zip`，不执行实际训练 |
| `--accelerator <spec>` | `T4` | Colab 加速器规格：GPU（`T4`、`L4`、`G4`、`A100`、`H100`）、TPU（`V5E1`、`V6E1`）、CPU（`NONE`）或自动选型（`AUTO`：按 `L4 > T4 > G4 > A100 > H100 > V5E1 > V6E1` 顺序探测可用配额） |
| `--high-mem` | `False` | 申请高内存（High-RAM）Colab 运行时 |
| `--access-token <str>` | `None` | 手动传入 Google OAuth2 Access Token |
| `--token-file <path>` | `None` | 包含 Access Token 的文本文件（或配合 `GOOGLE_OAUTH_ACCESS_TOKEN` / ADC / `gcloud auth print-access-token`） |
| `--quota-project <id>` | `None` | GCP Quota Project ID（与 `--token-file` / ADC 配合使用） |
| `--api-base-url <url>` | Colab 官方 API | 自定义 Colab API Endpoint（调试或代理用） |
| `--existing-runtime <target>` | `None` | 复用由 `colab_runtime_manager.py` 预分配的 Colab 实例：支持 `runtimes/<id>`、裸 `<id>`、`--out-file` 导出的 JSON 文件（单对象或 1 元素数组）或 `auto`（自动匹配唯一活跃实例；仅在显式传非 `AUTO` 的 `--accelerator` 时按型号过滤）。不新申请卡且无论训练成败**绝不自动释放**；与 `--runtime-name` 互斥且不可用于 `--target local` |
| `--runtime-name <name>` | `None` | 向后兼容参数：复用已有 Colab 运行时名称（行为同 `--existing-runtime`，不新申请也不自动释放；不可与 `--existing-runtime` 同时传入） |
| `--runtime-id <id>` | `None` | 新建 Colab 运行时可选指定的 RFC-1034 `runtimeId` |
| `--keep-runtime` | `False` | 训练完成后保留新申请的 Colab 运行时不主动释放 |
| `--list-specs` | `False` | 查询当前账号在 Colab 上实际可用的 GPU/TPU 规格并退出（无需 `--config`） |
| `--run-remote-tests` | `False` | 在云端训练开始前先运行 `vision_training/test` 单元测试 |
| `--timeout <sec>` | `7200.0` | 单次远程等待超时时间（秒） |
| `--wait-interval <sec>` | `3.0` | 算力配额不足或待命时的重试间隔（秒） |
| `--wait-retries <int>` | `99` | 最大等待重试次数（默认 `99` 即共 100 次尝试；设 `0` 则失败不重试） |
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
.venv\Scripts\python.exe vision_training\start_training.py --package-only --config vision_training\configs\gpu_100epochs.json

# 3. 通过 Colab T4 + rclone 自动拉取 Drive 数据集训练（如仅补训 locator）
.venv\Scripts\python.exe vision_training\start_training.py `
  --target colab `
  --config vision_training\configs\gpu_100epochs.json `
  --stage locator `
  --accelerator T4 `
  --drive-mount-method rclone

# 4. 本机直接训练（需要本地 Python 环境已安装 PyTorch / ONNX）
python vision_training/start_training.py --target local --config vision_training/configs/gpu_100epochs.json --stage tile
```

> **TPU 注意事项**：当 `--accelerator` 为 `V5E1` / `V6E1`（或 `--accelerator AUTO` 回退到 TPU）时，`start_training.py` 会自动注入 `torch_xla` 检查逻辑，并在云端将参数设备自动解析为 `tpu`；若云端未装 `torch_xla` 会即时报错退出。

#### Colab 网页端手动训练 (`colab_train_cnn.ipynb`)

如果不使用 REST API 命令行调度，也可在 Google Colab 网页打开 [colab_train_cnn.ipynb](colab_train_cnn.ipynb)，挂载 Google Drive 后直接依次执行 Cell（挂载 Drive -> 配置依赖与解压数据集 -> 运行 `train_cnn.py` -> 回传 ONNX 与日志）。

---

### 4.4 `colab_runtime_manager.py` — Colab 单例守护进程算力管理、双模式保活与 `--existing-runtime` 复用工作流

当需要在稀缺加速器（如 `V5E1`、`V6E1`、`A100`）上进行多轮训练、调参或排障时，可使用独立 CLI 工具 `vision_training/colab_runtime_manager.py` 将“申请/持有/保活算力”与“执行训练”解耦：先申请并交给常驻单例守护进程自动保活，再通过 `start_training.py --existing-runtime` 反复复用，最后按需显式 `release` 或 `exit` 清理。

#### 单例持久化守护进程与双模式保活机制

- **持久化单例守护进程（每个 `--state-dir` 仅 1 个，默认 `vision_training/outputs/runtime_manager/`）**：
  - `acquire`（默认后台模式）自动启动或复用同一个单例守护进程，通过本机回环 HTTP IPC 通信；连续或并发申请多台实例共享同一守护进程。
  - 无论申请成功、失败还是被 `stop` 中止，**守护进程均持续保持存活**，并自动将申请成功的实例纳入托管列表。
  - 凭据安全：Google OAuth `access_token` 与 Colab 代理 Token 仅保存在守护进程内存中，绝不写入 `daemon.json`（POSIX `0600`）、任务 JSON、`--out-file` 或任何日志。
- **机制一：官方机制普通保活（自动对全部托管实例生效）**：
  - 在 `expireTime` 到期前主动调用 `GET /v1beta/runtimes/{id}` 刷新 Colab 代理 Token（5 分钟提前量），并周期性在专用会话 `_colab_rm_keepalive.ipynb` 上执行纯 Python 轻量心跳维持活跃状态。
  - **纯 Python 心跳绝不导入 `torch` / `torch_xla` / `torch_tpu`**，不会占用 GPU 显存，也不会锁定独占的 TPU `/dev/accel0` 设备。
- **机制二：长效周期性训练保活（`long-keepalive` / `cancel-long-keepalive`，支持预位）**：
  - **当前仅支持单个实例**（多实例支持为后续 TODO；若已有实例启用或已预位长效保活，重复启用会明确报错）。
  - **支持在申请到加速卡实例前预位**：当当前无活跃实例时直接运行 `long-keepalive`（不传 `<runtime>`），或显式传入 `--arm`，守护进程会进入预位（`armed`）状态等待；一旦后续 `acquire` 成功申请到加速卡实例，立即自动绑定该实例并按 `--interval` / `--immediate` 开始保活（倒计时从申请成功时刻起算）。单次 `acquire` 失败或被 `stop` 取消均不会解除预位；可随时通过 `cancel-long-keepalive` 解除预位。
  - 默认先等待 **30 分钟（`--interval 1800`）** 再执行第 1 轮（传 `--immediate` 可立即开始），之后每隔 30 分钟将训练代码 + Git 跟踪的独立轻量数据集 `vision_training/keepalive_data_set/`（38 类共 76 张 PNG，**不依赖 Google Drive 或 `rclone`**）+ 补丁后的 `colab_train_cnn.ipynb` 一并打包为 `keepalive_training_package.zip`，上传至隔离目录 `/content/keepalive_work/`，在 `_colab_rm_keepalive_train.ipynb` 上训练 5 轮全盘牌面位置+类别检测器 `MahjongDetectorCNN`（`--stage detector`，默认配置 `vision_training/configs/keepalive_detector_5epochs.json`：`boards_per_epoch=400`、`val_boards=60`、`export_onnx=false`），**不回收任何训练输出**并在结束后清理远端工作目录，循环运行直至手动取消。
  - 调用 `cancel-long-keepalive` 可立即取消长效保活（含解除预位）并中断当前正在运行的保活训练（中断远端 kernel + 删除 `_colab_rm_keepalive_train.ipynb` 会话以立刻释放 GPU/TPU），单例守护进程继续维持普通保活。

#### 全部 10 个规范单名子命令一览（无别名）

所有子命令均支持与 `start_training.py` 一致的认证与端点参数：`--access-token`、`--token-file`、`--quota-project`、`--api-base-url`。

| 子命令 | 核心参数与用途 |
| :--- | :--- |
| `specs` | `[--json]` — 查询当前账号可用的 Colab 运行时规格 |
| `acquire` | `--accelerator <TYPE>`（`T4` / `L4` / `G4` / `A100` / `H100` / `V5E1` / `V6E1` / `NONE` / `AUTO`）、`[--high-mem]`、`[--runtime-id <id>]`、`[--wait-interval 3]`、`[--wait-retries 99]`、`[--wait-timeout 300]`、`[--out-file <path>]`、`[--log-file <path>]`、`[--state-dir <dir>]`、`[--foreground]`、`[--json]` — 默认向单例守护进程提交后台抢卡任务并写日志到 `<state-dir>/logs/<job_id>.log`；成功后自动纳入守护进程执行官方机制普通保活（守护进程不退出）；支持 `--foreground` 前台同步阻塞模式，以及 `--stop [--job-id <id>] [--accelerator <TYPE>] [--all] [--stop-timeout 5]` 取消排队中的抢卡任务 |
| `stop` | `[<job_id>...] [--job-id <id>] [--accelerator <TYPE>] [--all] [--stop-timeout 5] [--state-dir <dir>] [--json]` — **仅**取消仍在等待/重试中的后台抢卡任务；**不关闭单例守护进程，也不释放已申请实例** |
| `status` | `[<job_id>] [--accelerator <TYPE>] [--running-only] [--state-dir <dir>] [--json]` — 查看抢卡任务进度（`STATUS` 列含尝试计数如 `running (2/100)`）、日志路径，以及单例守护进程存活、托管实例数与长效保活摘要 |
| `list` | `[--accelerator <TYPE>]`、`[--variant <GPU/TPU/CPU>]`、`[--state-dir <dir>]`、`[--json]` / `[--names-only]`、`[--out-file <path>]` — 列出当前活跃的 Colab 实例；表格包含 `TRAINING`（`yes (keepalive)` / `yes (external)` / `no`）与 `KEEPALIVE`（`long` / `basic` / `-`）列；`--json` 包含 `is_training`、`training_source`、`training_display`、`keepalive_managed`、`long_keepalive_enabled` 字段 |
| `get` | `<target>`（`runtimes/<id>`、裸 `<id>` 或 `<file.json>`）、`[--state-dir <dir>]`、`[--json]` — 查询单个实例的状态、连接信息以及训练/保活状态字段 |
| `release` | `<target>...`（`runtimes/<id>`、裸 `<id>` 或 `<file.json>`）或 `--all [--accelerator <TYPE>] [--variant <GPU/TPU/CPU>]`，可选 `[--wait-timeout 120]`、`[--state-dir <dir>]`、`[--json]` — 释放指定实例或全部匹配实例并从守护进程取消托管（目标参数与 `--all` 互斥；守护进程本身保持运行） |
| `long-keepalive` | `[<runtime>] [--arm] [--interval 1800] [--data-dir <path>] [--config <path>] [--immediate] [--state-dir <dir>] [--json]` — 在单个实例上启用或预位长效周期性 `detector` 5 轮训练保活（省略 `<runtime>` 时：1 台活跃实例自动选中，0 台活跃实例自动预位并在后续 `acquire` 成功后自动开始保活；也可显式传 `--arm` 为下一次新申请实例预位；若守护进程未运行会自动启动） |
| `cancel-long-keepalive` | `[--wait-timeout 15] [--state-dir <dir>] [--json]` — 取消长效保活（含解除预位）并**立即中止**当前运行中的保活训练（中断远端 kernel + 删除 `_colab_rm_keepalive_train.ipynb` 会话释放 GPU/TPU）；单例守护进程继续运行维持普通保活 |
| `exit` | `[--keep-runtimes] [--wait-timeout 120] [--stop-timeout 5] [--state-dir <dir>] [--json]` — 关闭单例守护进程并全量清理：中止活跃抢卡任务与长效保活训练、关闭守护进程 Jupyter 会话、**默认释放全部由守护进程托管的远端 Colab 实例**（传入 `--keep-runtimes` 时保留远端实例），并清理 `<state_dir>/tmp/`、`daemon.json`、`daemon.lock` |

#### 典型预分配、保活与复用训练端到端示例

```bash
# 1. 查询可用规格与当前活跃实例（含 TRAINING / KEEPALIVE 状态列）
.venv/bin/python vision_training/colab_runtime_manager.py specs
.venv/bin/python vision_training/colab_runtime_manager.py list

# 2. 申请并托管一台 V5E1 实例（自动启动或复用单例守护进程，分配后自动进入官方机制普通保活）
.venv/bin/python vision_training/colab_runtime_manager.py acquire \
  --accelerator V5E1 \
  --wait-interval 3 --wait-retries 99 \
  --log-file /tmp/colab_acquire_v5e1.log \
  --out-file /tmp/colab_runtime.json

# 2b. 查看抢卡进度与守护进程摘要，或仅取消排队中的抢卡任务（守护进程保持运行）
.venv/bin/python vision_training/colab_runtime_manager.py status
.venv/bin/python vision_training/colab_runtime_manager.py stop <job_id>
# 或: .venv/bin/python vision_training/colab_runtime_manager.py acquire --stop --all
# （若需前台同步阻塞执行，可追加 --foreground）

# 3. （可选）对单台实例开启长效周期性训练保活（默认 30 分钟后启动第 1 轮，每 30 分钟训练 5 轮 detector）
#    也可在申请到加速卡实例前直接运行 long-keepalive（无活跃实例时自动预位，或传 --arm 显式预位），申请成功后自动开始保活
.venv/bin/python vision_training/colab_runtime_manager.py long-keepalive /tmp/colab_runtime.json
# 预位示例（申请前或抢卡重试期间运行）：
# .venv/bin/python vision_training/colab_runtime_manager.py long-keepalive [--arm] [--interval 1800] [--immediate]
# 若需立即启动第 1 轮保活训练，可追加 --immediate

# 4. 复用前务必检查 list 的 TRAINING / KEEPALIVE 状态；若正在运行保活训练或启用了 long-keepalive，先取消保活训练释放 GPU/TPU
.venv/bin/python vision_training/colab_runtime_manager.py list
.venv/bin/python vision_training/colab_runtime_manager.py cancel-long-keepalive
.venv/bin/python vision_training/colab_runtime_manager.py list  # 确认 TRAINING = no

# 5. 在已有实例上运行正式训练（支持 runtimes/<id>、裸 ID、JSON 文件或 auto）
.venv/bin/python vision_training/start_training.py \
  --config vision_training/configs/tpu_100epochs.json \
  --stage tile \
  --drive-mount-method rclone \
  --existing-runtime /tmp/colab_runtime.json

# 或直接按资源名 / auto 连接唯一活跃实例（未显式传 --accelerator 时不会按默认 T4 过滤）
.venv/bin/python vision_training/start_training.py \
  --config vision_training/configs/gpu_100epochs.json \
  --stage locator \
  --drive-mount-method rclone \
  --existing-runtime auto

# 6. 全部训练完成后按需释放单个实例，或用 exit 一键释放全部托管实例并关闭守护进程
.venv/bin/python vision_training/colab_runtime_manager.py release /tmp/colab_runtime.json
# 或关闭守护进程并默认释放全部托管的远端实例与本地临时文件：
.venv/bin/python vision_training/colab_runtime_manager.py exit
# 若仅需关闭本地守护进程而保留远端实例：
.venv/bin/python vision_training/colab_runtime_manager.py exit --keep-runtimes
```

> **生命周期契约**：使用 `--existing-runtime`（或向后兼容的 `--runtime-name`）时，`start_training.py` **绝不会新申请实例**，且无论训练成功或失败都**绝不会删除/释放该实例**——仅关闭本次临时 Jupyter session，并打印 `Keeping externally managed Colab runtime alive: <name> (release via vision_training/colab_runtime_manager.py release <name>)`。复用前务必通过 `list` 确认 `TRAINING = no`（若存在保活训练先执行 `cancel-long-keepalive`）；不再需要算力时通过 `release` 或 `exit` 手动释放，并确保 `--out-file` 生成的 JSON 不落入 Git 仓库。

---

## 5. 本地推理与主程序集成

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

## 6. 数据清洗工具 (`clean_dataset.py`)

### 6.1 切片采集与 MPSZ 目录规范

运行主程序 `--save-tiles` 时会自动把每局切片写入 `vision_training/data_set/tile/<标签>/`，也可人工放入按标签分目录的图像：

- **标准牌面（37 类）**：`1m`–`9m`（万）、`1p`–`9p`（筒）、`1s`–`9s`（索）、`0m`/`0p`/`0s`（红宝牌 5）、`1z`–`7z`（东南西北白发中）。
- **负样本类别（1 类）**：`bad`（空牌槽、牌背、遮挡或边界框截断，用于抑制检测器误检）。

> 根目录 `AGENTS.md` / `mahjongsoul_advisor.py` 及 `clean_dataset.py` 读写含中文路径图像均统一使用 `np.fromfile` / `Path.read_bytes` + `cv2.imdecode` 与 `cv2.imencode` + `Path.write_bytes`。

### 6.2 `clean_dataset.py` 功能说明与完整参数列表

[clean_dataset.py](clean_dataset.py) 提供数据集清洗与方向增强两项独立工作流（两种模式下均支持 `--dry-run` 预览，且必须经交互确认 `[y/N]` 后才写入或删除磁盘文件）：

1. **高相似冗余样本清洗模式（默认）**：按目录独立计算视觉相似度（`0.0–1000.0` 标度，融合 **60% 分块结构相似度 12-patch SSIM + 40% 归一化 RGB 像素 RMSE**），剔除静态连续冗余切片同时保留光照/宝牌流光/立直暗化差异；默认非递归，启用 `-r` 时遍历子目录并在每个子目录内部独立去重。
2. **逆时针 90° 横置增强模式（`--rotate-left`）**：支持单个图片文件或目录（目录默认非递归，可配合 `-r`），为正立牌面切片无损生成逆时针旋转 90° 的新副本（追加 `_rot90l` 后缀，不覆盖原图；自动跳过 `table/` 目录与已有 `_rot90l` 副本）。**注意：启用 `--rotate-left` 时仅执行旋转，不执行去重删除。**

```powershell
# 1. 预览全目录递归相似度清洗结果（不实际删除文件）
.venv\Scripts\python.exe vision_training\clean_dataset.py --recursive --dry-run

# 2. 对指定目录执行清洗（自定义相似度阈值 970 并打印明细）
.venv\Scripts\python.exe vision_training\clean_dataset.py vision_training\data_set\tile -r -t 970 -v

# 3. 批量生成缺失的逆时针 90 度横置牌增强样本 (*_rot90l.png，仅生成新图，不删原图)
.venv\Scripts\python.exe vision_training\clean_dataset.py --recursive --rotate-left
```

完整 CLI 参数列表（共 8 个参数）：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `path`（位置参数） | `vision_training/data_set/tile` | 要清洗的目录路径（启用 `--rotate-left` 时也支持单个图片文件；与 `--dir` 互斥） |
| `--dir <path>` | `None` | 要清洗的目录路径（显式参数形式，启用 `--rotate-left` 时也支持单个图片文件；与位置参数 `path` 互斥） |
| `-t, --threshold <float>` | `960` | 判定为冗余的最低相似度阈值，范围 `[0, 1000]`（默认 `960`，即 96.0% 相似） |
| `-r, --recursive` | `False` | 递归遍历全部子目录（清洗模式下按子目录独立去重；`--rotate-left` 模式下跳过 `table/` 目录） |
| `--dry-run` | `False` | 预览模式：仅统计与打印计划删除或待生成的路径，不修改磁盘文件 |
| `-v, --verbose` | `False` | 打印每组冗余文件匹配详情或每张待旋转文件的输出映射明细 |
| `--workers <int>` | `8` | 并发读取、特征提取或图像旋转的线程数（必须 `>= 1`） |
| `--rotate-left` | `False` | 将目标图片逆时针旋转 90° 并另存为 `_rot90l` 后缀新文件（不覆盖原图；启用时仅执行旋转，不执行去重删除） |

---

## 7. 单元测试

`vision_training/test/` 下包含全部模块回归测试：

```powershell
# 运行数据清洗与横置增强工具单元测试
.venv\Scripts\python.exe -m unittest -v vision_training/test/test_clean_dataset.py

# 运行 Colab 算力管理 CLI 单元测试
.venv\Scripts\python.exe -m unittest -v vision_training/test/test_colab_runtime_manager.py

# 运行 start_training（打包逻辑 / 参数传递 / rclone / Colab API Mock）测试
.venv\Scripts\python.exe -m unittest -v vision_training/test/test_start_training.py

# 运行整个 vision_training/test 测试套件
.venv\Scripts\python.exe -m unittest discover -s vision_training/test -v
```

> 说明：若当前本地 `.venv` 未安装 `torch` / `onnx`，`test_cnn_pipeline.py` 中的部分 PyTorch/ONNX 端到端用例会自动 `skip`；全部与打包、调度及数据清洗相关的纯 Python 与 OpenCV 用例均可在本地完整通过。云端训练可通过 `start_training.py --run-remote-tests` 在拥有 PyTorch 的 Colab 环境中执行完整测试。
