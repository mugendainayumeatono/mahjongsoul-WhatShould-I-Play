# `tile_cnn.onnx`（70 Epochs）实机评估与推理性能剖析报告

> 评估日期：2026-12-04  
> 评估脚本：`vision_training/infer_screenshot.py`  
> 测试数据集：`test_data/`（全部 11 张雀魂实机截图，含 9 份 `*_result.txt` 基准真值 + 2 张人工视觉核验）

---

## 一、模型产物检查结果

在 `vision_training/outputs/` 中确认存在最新训练完成的 **38 类单牌分类器 CNN**（同时打包于 `vision_training/build/mahjong_cnn_outputs.zip`）：

| 项目 | 详情 |
|---|---|
| 模型文件 | `vision_training/outputs/tile_cnn.onnx`（31.05 MB）、`vision_training/outputs/tile_cnn_best.pt`（31.14 MB）、`vision_training/outputs/labels.json` |
| 训练时间 | `2026-12-04 04:18–04:22 UTC`（北京时间 `2026-12-04 12:18–12:22` / 本机 EST `2026-12-03 23:22:27`） |
| 训练配置 | `vision_training/configs/custom_tile_70epochs.json`：`stage: "tile"`（仅单牌分类器，`board_detector: null`），`epochs_tile = 70`，`batch_size = 64`，`lr = 0.001`，`seed = 42`，Colab CUDA 训练耗时 `213.31 s` |
| 数据集规模 | 共 `2,772` 张切片（含 `1,386` 张 `_rot90l` 旋转样本），分层分组切分：训练集 `2,360` / 验证集 `412`，覆盖全部 `38` 类（37 种日麻 MPSZ + `bad` 难负样本） |
| 稀缺类别 | `0m`、`5m`、`6m`、`8m`、`0p`、`4p`、`0s`、`4s`、`7s`（唯一组数在 8–19 组之间） |
| 训练与导出指标 | 最佳验证准确率 **`97.33%`**（Epoch 46，`val_loss = 0.5518`），最终 Epoch 70 验证准确率 `97.09%`（`val_loss = 0.5413`），PyTorch vs ONNX 最大绝对误差 `7.15e-7` |

> **附注**：`vision_training/outputs/` 中另有一组早 1 小时（北京时间 `11:22` / EST `2026-12-03 22:22:18`）的 `board_detector.onnx`（18.95 MB）、`board_detector_best.pt`（19.04 MB）与 `sample_annotated_detector.png`，属于更早一次未充分收敛的检测器运行产物，不在本次 70-epoch `stage: "tile"` 训练范围内。

---

## 二、使用 `infer_screenshot.py` 的识别准确率测试结果

测试命令（本地 `.venv` 纯 OpenCV DNN 推理，无需 PyTorch）：

```bash
.venv/bin/python vision_training/infer_screenshot.py \
  --image "<test_data/*.png>" \
  --mode hybrid \
  --tile-model "vision_training/outputs/tile_cnn.onnx" \
  --out "debug_output/cnn_test/<stem>_hybrid.png" \
  --json-out "debug_output/cnn_test/<stem>_hybrid.json"
```

### 1. `--mode hybrid`（主程序几何定位 + `tile_cnn.onnx` 单牌分类）

#### 1.1 9 张含基准真值（`test_data/*_result.txt`）截图汇总

| 评估维度 | 识别结果 |
|---|---|
| 整图 100% 完全匹配（手牌 + 四家牌河 + 四家副露 + 汇总完全一致） | **8 / 9**（`88.9%`） |
| 手牌单牌准确率 | **113 / 113（100.00%）**，9/9 全对 |
| 副露单牌准确率 | **61 / 61（100.00%）**，36/36 家位全对 |
| 牌河单牌准确率 | **299 / 302（99.01%）**，34/36 家位全对 |
| 全部单牌总准确率 | **473 / 476（99.37%）** |
| 平均识别耗时（当前 Linux VM，CPU OpenCV DNN） | **`4,314.5 ms` / 图**（范围 `1,660.4 ms` – `7,451.6 ms`） |

#### 1.2 全部 11 张测试截图逐图对照

| 截图文件 | 手牌 | 牌河 | 副露 | 识别耗时 | 差异明细 |
|---|---|---|---|---:|---|
| `test_data/上家副漏.png` | 100% | 100% | 100% | 3,087.5 ms | 整图 100% 全对 |
| `test_data/下家&对家副露.png` | 100% | 100% | 100% | 3,774.2 ms | 整图 100% 全对 |
| `test_data/下家立直.png` | 100% | 44 / 47 | 100% | 7,451.6 ms | 3 处同类误判：下家(右) 1 张 + 上家(左) 2 张带宝牌斜向白色高光的 **`5p` → `3p`** |
| `test_data/对家立直.png` | 100% | 100% | 100% | 5,513.5 ms | 整图 100% 全对 |
| `test_data/对手牌5P的识别.png` | 100% | 100% | 100% | 1,951.0 ms | 整图 100% 全对 |
| `test_data/测试图_11.png` | 100% | 100% | 100% | 5,390.5 ms | 整图 100% 全对 |
| `test_data/测试图_12.png` | 100% | 100% | 100% | 4,093.8 ms | 整图 100% 全对 |
| `test_data/测试图_13.png` | 100% | 100% | 100% | 5,908.2 ms | 整图 100% 全对 |
| `test_data/自家副露_明杆.png` | 100% | 100% | 100% | 1,660.4 ms | 整图 100% 全对 |
| `test_data/测试图14.png` *(无真值，人工核验)* | 100% (13/13) | 100% (5/5) | 100% (0 组) | 1,767.8 ms | 整图 100% 全对（18/18） |
| `test_data/测试图21.png` *(无真值，人工核验)* | 100% (14/14) | 28 / 29 | 100% (9/9) | 4,091.4 ms | 1 处误判：对家(上)牌河第 5 张赤五筒 **`0p` → `0m`**（51/52，3 组副露 `碰[777z] 吃[456s] 碰[111z]` 全对） |

- **全部 11 张截图合计**：**542 / 546 张牌正确（`99.27%`）**，**9 / 11 张整图零失误**。
- **跨平台优势**：CNN 推理不依赖 Windows 系统中文字体（传统 CV 字符模板在无中文字体的 Linux 环境下对万子/字牌误判率显著升高，本机仅 `76.63%`）。

### 2. `--mode detector`（旧 `board_detector.onnx` + 新 `tile_cnn.onnx` 精修）

- 使用默认 `--score-thresh 0.35` 测试 `测试图_12.png`、`下家&对家副露.png`、`自家副露_明杆.png` 均返回 **`Detected 0 tiles`**（与 `vision_training/outputs/sample_annotated_detector.png` 一致；检测器热力图输出峰值在 `测试图_12.png` 上仅 `0.232`）。
- 当下调至 `--score-thresh 0.15` 时：
  - `测试图_12.png`：检测器输出 12 个低分背景/牌山误检框，新 `tile_cnn.onnx` 精修器将它们全部准确判定为 `bad`（`bad_p = 0.887–0.927`）并过滤掉，最终返回 0 误检。
  - 全屏高分辨率截图 `下家&对家副露.png`、`自家副露_明杆.png` 在 `thresh=0.15` 下仅检出 10 张与 6 张。
- 结论：如需使用端到端 `--mode detector`，需重新运行 `--stage detector` 完整训练检测器。

### 3. 识别误差分析与数据扩充建议

1. **`5p` 宝牌强斜向反光误判为 `3p`**（`下家立直.png` 全部 3 处误差）：该局宝牌指示牌为 `4p / 4z / 2p`，`5p` 牌面带有斜向白色宝牌流光，刚好遮挡五筒对角两个黑点，使其局部形似三筒 `3p`。建议补充左右家牌河中带强斜向高光/宝牌流光的 `5p` 切片（当前训练集中 `5p` 仅 22 组 / 44 张）。
2. **赤五筒 `0p` 误判为 `0m`**（`测试图21.png` 唯一误差）：`0p` 属于 `training_summary.json` 标记的稀缺类（仅 15 组 / 30 张），建议重点扩充各家牌河与手牌中的赤宝牌（`0m`、`0p`、`0s`）及其他稀缺类样本。

---

## 三、推理耗时异常排查与性能剖析

> **问题**：不使用模型推理（纯传统 CV）在 Windows 上单图仅 ~326–554 ms，但接入 `tile_cnn.onnx` 后实测单图耗时达到 `1.7–7.5 s`（平均 `4.31 s`），明显慢于预期。

### 1. 同机逐阶段实测拆分（`mahjongsoul_advisor.analyze_mahjong_image`）

| 测试图 | 亮牌数 (`classify_tile` 调用次数) | 传统 CV 总耗时 | 传统 CV 分类耗时 | CNN Hybrid 总耗时 | CNN 推理耗时 (`_forward_probs`) | 几何分割/其他耗时 |
|---|---:|---:|---:|---:|---:|---:|
| `自家副露_明杆.png` | 20 | 704.0 ms | 105.4 ms（**5.27 ms/张**） | 2,342.0 ms | 1,385.5 ms（**69.27 ms/张**） | ~780–956 ms |
| `测试图_12.png` | 58 *(2张暗杠牌背跳过)* | 1,012.6 ms | 229.2 ms（**3.95 ms/张**） | 5,278.8 ms | 4,498.0 ms（**77.55 ms/张**） | ~781 ms |
| `下家立直.png` | 66 | 1,069.3 ms | 289.2 ms（**4.38 ms/张**） | 7,140.9 ms | 6,239.5 ms（**94.54 ms/张**） | ~780–902 ms |
| `测试图_13.png` | 87 | 2,034.7 ms | 503.3 ms（**5.79 ms/张**） | 6,784.7 ms | 5,602.9 ms（**64.40 ms/张**） | ~1,182 ms |

补充微基准测试（当前环境 OpenCV `5.1.0`，`cv2.getNumThreads() == 2`）：
- **模型冷加载耗时**（`cv2.dnn.readNetFromONNX` 解析 31 MB 权重）：**`711.6 ms`**（每次单图 CLI 启动都会触发；`--watch` 常驻模式下仅加载一次）
- **单张牌内部拆分**（20 次平均）：图像预处理（`letterbox_square_rgb + normalize_rgb_chw`）仅 **`0.27 ms`**，`cv2.dnn.forward()` 占 **`62.90 ms`**（> 99.5%）
- **线程数影响**（`batch=1`）：1 线程 `98.07 ms/张`、2 线程 `57.01 ms/张`、4 线程 `82.89 ms/张`（超核数争用变慢）
- **Batch 大小影响**：

| Batch 大小 | 单 Batch 耗时 | 均摊单张耗时 | 相对 `batch=1` 提速 |
|---:|---:|---:|---:|
| 1 | 68.12 ms | 68.12 ms/张 | 1.00× |
| 8 | 451.77 ms | 56.47 ms/张 | 1.21× |
| 16 | 808.89 ms | **50.56 ms/张** | **1.35×** |
| 32 | 1,968.89 ms | 61.53 ms/张 | 1.11× |
| 64 | 3,943.97 ms | 61.62 ms/张 | 1.11× |

- **排除了重复调用问题**：`classify_tile` 对每张亮牌只调用恰好 **1 次**，瓶颈 100% 集中在单次 `cv2.dnn.forward()` 过慢。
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

### 2. 四大根本原因（按影响主次排序）

#### 原因 1（最核心）：`MahjongTileCNN` 并非轻量网络，而是 **ResNet-18 量级的重型 CNN**
- `vision_training/cnn/models.py` 中 `MahjongTileCNN` 通道配置为 `3 → 32 → 48 → 64 → 128 → 256 → 384`，4 个 stage 各含 **2 个标准 3×3 残差块**（共 **18 层标准稠密 3×3 卷积** + 4 层 1×1 shortcut），且 stem 在 `64×64` 与 `32×32` 保持高分辨率；`vision_training/train_cnn.py` 将 `width_mult` 硬编码为 `1.0`。
- 精确计算结果：
  - **参数量**：**`7.76M` 参数**（FP32 权重 **31.1 MB**，为 MobileNetV2 的 2.2 倍）
  - **单牌计算量**：**`510.3M MACs = 1.02 GFLOPs / 张`**（对比：标准 ResNet-18 跑一张 224×224 ImageNet 图像才 `1.8 GFLOPs`）
  - **整帧计算量**：一局截图含 60–87 张牌，累计需执行 **`61–89 GFLOPs`**——相当于每帧在 CPU 上完整跑 **34–50 遍 ResNet-18**！
- 对 `64×64`、38 类固定牌面任务而言属于严重过参数化。

#### 原因 2：`--mode hybrid` 保留全部传统几何分割 + `batch=1` 逐张串行前向
- `mahjongsoul_advisor.py`（L5728–L5804）在 `hybrid` 模式下仍然执行全套传统几何定位（窗口检测 + 透视校正 + 手牌/牌河/副露分割，本机耗时 `~780–1,180 ms`，Windows 物理机约 `~300–450 ms`），仅把原本 `4–5 ms/张` 的传统单牌模板分类替换成了 CNN；只要 CNN 单张耗时高于 `4 ms`，`hybrid` 总耗时就必然慢于纯传统 CV。
- 所有牌在 `for` 循环中逐张以 `batch=1` 送入 `self._net.setInput(nchw)` → `forward()`，未收集整图全部牌切片做批量前向推理。

#### 原因 3：推理后端仅为纯 CPU FP32 的 OpenCV DNN
- 当前 `.venv` 未安装 `onnxruntime`，仅依赖 OpenCV DNN 跑 FP32 权重，缺乏 ONNX Runtime 的图融合优化、高效多线程 SGEMM 以及 INT8 动态/静态量化支持。

#### 原因 4：测试环境（Linux 虚拟机）CPU 核数少且屏蔽了 AVX2/FMA 指令集
- `lscpu` 显示当前测试机仅 **2 核 vCPU（无超线程）**，虚拟化层**屏蔽了 `avx2`、`fma`（FMA3）与 `avx512f`**（仅暴露到 `avx`），导致 OpenCV DNN 内置的 AVX2/FMA3/AVX-512 加速核全部无法启用。
- 连纯传统 CV 在这台虚拟机上都要 `704–2,035 ms`（平均 `1,098 ms`，而 Windows 物理机为 `326–554 ms`，硬件差距约 2–4 倍）。
- **但即使迁移到 Windows 多核 + AVX2 物理机**：由于单帧算力仍高达 `61–89 GFLOPs`，使用 OpenCV DNN 逐张跑当前 31 MB 模型预计仍需 **`~0.8–2.0 s`**，依然会慢于传统 CV 的 `500 ms`。因此核心解决方向仍是模型轻量化与批量推理。

---

## 四、后续性能优化路线（按投入产出比排序）

| 优先级 | 优化项 | 具体方案 | 预期效果 |
|---|---|---|---|
| **P0（最关键）** | **模型轻量化** | ① 在 `train_cnn.py` 开放 `width_mult`（如 `0.25`：参数量降到 ~0.50M / 2 MB、算力 ~68 MFLOPs，直接快 **15×**）；<br>② 进一步将残差块改为 **MobileNet 风格深度可分离卷积（DWConv + PWConv）**，压缩至 `< 0.3M 参数 / < 1 MB / ~15–25 MFLOPs` | 单牌 CPU 推理从 `65–95 ms` 降至 **`< 1–2 ms`**（整图 60 张牌 `< 60–100 ms`，提速 **15×–50×**），同时保持 99%+ 准确率 |
| **P1（零训练成本）** | **整图批量推理** | 在 `TileCnnBackend` 新增 `classify_tiles_batch(crops)`，在 `mahjongsoul_advisor.py` 中合并手牌 + 牌河 + 副露切片按 `batch=16` 统一前向 | 立即减少 Python/C++ 调用与内存搬运开销，直接提速 **25%–35%** |
| **P2（推理加速）** | **可选 `onnxruntime` + INT8 / DirectML** | 保留 OpenCV DNN 零依赖回退，检测到 `onnxruntime` 时优先使用（Windows 可直接启用 CPU AVX2+INT8 量化或 DirectML GPU 加速） | CPU 端再提速 **2×–4×**，GPU 端整图分类可压至 **`< 10 ms`** |
| **P3（常驻提速）** | **`--watch` 跨帧切片缓存** | 在持续监视模式下复用已加载模型（免去 `711 ms` 加载耗时），并对位置/像素未变化的牌河与副露槽位跳过重复分类 | 实时监视单帧增量识别耗时可稳定控制在 **`< 100–200 ms`** |
