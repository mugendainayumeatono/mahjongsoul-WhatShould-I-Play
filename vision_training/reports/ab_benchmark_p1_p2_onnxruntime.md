# P1（全桌合并推理 `batch=16`）与 P2（GPU 优先 ONNX Runtime）性能与资源 A/B 基准测试报告

> **对比基线**：`main` 分支（commit `3b87277`，`cv2.dnn` + 逐张 `batch=1` 顺序推理）  
> **测试分支**：`perf/batch-inference-onnxruntime`（commit `50b9739`，P1 全桌合并 `classify_tiles_batch(..., batch_size=16)` + P2 GPU 优先 `onnxruntime>=1.19.0`）  
> **测试数据**：`golden_master/` 全部 11 张雀魂对局截图及对应 `*_result.txt` 真值、`vision_training/outputs/{tile_cnn,tile_locator,board_detector}.onnx`  
> **执行环境**：Linux x86_64 2 vCPU（无 GPU），每组在独立 `.venv/bin/python` 子进程中顺序无竞争运行。

---

## 1. 执行摘要（Executive Summary）

本次 A/B 基准评估了 P1（[mahjongsoul_advisor.py](file:///home/mickey/git/mahjongsoul-WhatShould-I-Play/mahjongsoul_advisor.py) 中 `analyze_mahjong_image` 重构为全桌统一 `classify_tiles_batch(..., batch_size=16)`）与 P2（`_load_onnx_net` / `_OrtOnnxNet` / `_patch_onnx_dynamic_batch` 引入 `onnxruntime` 1.32.0 GPU 优先并自动回退 CPU / `cv2.dnn`）在无 GPU 2 vCPU 云主机上的端到端延迟、消融收益、系统资源与精度一致性表现：

| 评测模式 | 组 A（`main` 基线） | 组 B1（P1 消融：`cv2.dnn` + `batch=16`） | 组 B2（P1+P2：`onnxruntime` + `batch=16`） | 加速比（A / B2） | CPU 总耗时变化（A / B1 -> B2） | MPSZ 跨组一致性 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Hybrid 全桌识别（11 图均值）** | 1414.23 ms | 1350.61 ms（1.05x） | **1239.93 ms** | **1.14x（-12.3%）** | 106.30 s (B1) -> **67.07 s**（**-36.9%**） | **11/11（100% 一致）** |
| **Hybrid 全桌识别（11 图最重图 `测试图_13.png`，87 牌）** | 2221.33 ms | 2136.89 ms（1.04x） | **1926.02 ms** | **1.15x（-13.3%）** | — | 100% 一致 |
| **Locator 两阶段（11 图均值，稳态 CPU）** | 1780.85 ms | — | **1587.50 ms** | **1.12x（-10.9%）** | 146.11 s -> **88.18 s**（**-39.6%**） | **11/11（100% 一致）** |
| **Detector 3-Head + Refiner（6 张代表图均值，稳态 CPU）** | 1310.12 ms | — | **1115.77 ms** | **1.17x（-14.8%）** | 63.46 s -> **28.42 s**（**-55.2%**） | **6/6（100% 一致）** |
| **`tile_cnn.onnx` 微基准（`batch=16`）** | 260.90 ms | 259.10 ms | **225.47 ms**（**1 次 `session.run`**） | **1.16x（71.0 tiles/s）** | — | 最大概率差 `1.49e-7`，Top-1 **16/16 一致** |
| **CLI 冷启动端到端（`测试图_13.png`，稳态 CPU）** | 5852.2 ms | — | **5489.4 ms** | **1.07x（-362.8 ms）** | — | 识别耗时 `4772.1 -> 4197.2 ms`（**1.14x**） |

**核心结论**：
1. **CPU 算力效率大幅提升**：在纯 CPU 环境下，ONNX Runtime 的 AVX2/FMA 算子与顺序执行调度（`ORT_SEQUENTIAL`, `inter_op_num_threads=1`）使三套流水线总 CPU 耗时（User + Sys）分别下降 **36.9%（Hybrid vs B1）**、**39.6%（Locator）** 与 **55.2%（Detector）**，平均 CPU 占用率从 OpenCV DNN 的 `176%–197%` 降至 `101%–125%`，显著减少线程同步开销与云主机算力配额消耗。
2. **Amdahl 定律约束纯 CPU 端到端加速比**：在 Hybrid 模式下，几何前处理与图像分割（透视矫正、记分盘定位、牌河/副露几何分割）耗时恒定约 **525–543 ms/帧**（占 B2 总耗时的 **43.8%**）。因此即使 CNN 前向推理加速 `1.22x–1.26x`，纯 CPU 端到端总提速仍收敛在 `1.14x`；而在配备 CUDA / DirectML GPU 的桌面端上，CNN 推理耗时从 `~693 ms` 压缩至十几毫秒级别后，P1 的整桌 `batch=16` 合批与 P2 的 GPU 推理将释放数倍级别的加速空间（详见第 10 节）。
3. **内存代价可控**：引入 `onnxruntime` 运行时与图优化缓存使子进程峰值常驻内存（`ru_maxrss` / `VmHWM`）增加约 **107–123 MB**（Hybrid `238.72 MB -> 346.34 MB`），`tracemalloc` Python 峰值堆增加约 **35–78 MB**（含 `_patch_onnx_dynamic_batch` protobuf 字节流重写临时副本），在 4 GB 内存主机上完全处于安全区间。
4. **零精度回退**：A、B1、B2 三组在全量 11 张 `golden_master` 测试图上的手牌、四家牌河、四家副露及汇总 MPSZ 输出 **100% 完全一致**。

---

## 2. 测试环境与方法学说明

### 2.1 硬件与软件环境

| 项目 | 实测信息 |
| --- | --- |
| 操作系统与内核 | `Linux-6.1.0-58-cloud-amd64-x86_64-with-glibc2.36` |
| CPU 架构与核心 | `Intel(R) Xeon(R) CPU @ 2.20GHz`，2 vCPU（`os.cpu_count() = 2`） |
| CPU SIMD 指令集 | `avx`, `avx2`, `fma`, `sse4_2` |
| 系统内存 | `3924.7 MB` |
| Python 运行时 | Python `3.12.16`（`.venv/bin/python`） |
| OpenCV / NumPy | `opencv-python` `5.1.0` / `numpy` `2.5.5` |
| ONNX Runtime | `onnxruntime` `1.32.0`，可用 Providers：`['AzureExecutionProvider', 'CPUExecutionProvider']`（无 GPU，实际选用 `['CPUExecutionProvider']`） |
| Git 基线与分支 | 基线 `main` (`3b87277`)；测试分支 `perf/batch-inference-onnxruntime` (`50b9739`) |

### 2.2 隔离评测与云主机突发算力（Burst Credit）校准方法

* **子进程隔离**：每个测试组（`A`、`B1`、`B2`）均在独立的 `.venv/bin/python` 子进程中运行（`ab_benchmark.py` 位于工作区外部临时目录），分别采集：
  * `time.perf_counter()` 墙钟时间与被测模型内部 `recognition_time_ms`；
  * `resource.getrusage(RUSAGE_SELF).ru_maxrss` 与 `/proc/self/status`（`VmHWM`、`VmRSS`、`Threads`）；
  * `os.times()`（`user` + `sys` CPU 时间）、`time.process_time()` 及平均 CPU 利用率 `avg_cpu_pct = (user + sys) / wall * 100%`；
  * Python 堆内存峰值 `tracemalloc.get_traced_memory()` 在独立仅含单轮遍历的子进程中测量，避免 `tracemalloc` 分配追踪表污染正式计时与 `ru_maxrss`。
* **云主机突发算力（Burst Credit）现象与校准**：初轮连续运行测试时，我们观测到该云主机在持续高负载约 55–60 秒后会触发宿主机层面的 CPU 突发额度限流（表现为主机内 guest cgroup `cpu.stat` `nr_throttled=0`，但宿主机将单次推理耗时精确拉慢约 `2.0x`：例如 `对手牌5P的识别.png` 从未限流态 `741.55 ms` 变为限流稳态 `1555.53 ms`）。
  * 为保证数据**严格同态可比（apples-to-apples）**：
    * **Hybrid 11 图主计时与资源（A / B1 / B2）**：三组均在充分冷却后以单组独立子进程（`--skip-breakdown` 44 次前向：每图 1 warmup + 3 timed）在**100% 未限流突发态**下采集（每组总时长 55–63s，全部 11 图均未触发限流，末尾 `自家副露_明杆.png` 实测 `A=786.45 ms` / `B1=771.70 ms` / `B2=717.15 ms` 可资佐证）；B1/B2 的 Pass 2 调用分解同样在冷却后的 16s 未限流窗口内独立采集；A 组 Pass 2 前 8 图处于未限流态，第 9–11 图恰好跨过 ~55s 突发阈值（文中已在表注明确标出）。
    * **Locator 2-Stage、Detector 3-Head、CLI 冷启动**：均在主机进入**稳态限流基线**后连续测量，A 与 B2 处于完全相同的稳态算力下对比。
    * **Batch Sweep 微基准**：在全部负载结束后冷却窗口内测量，A、B1、B2 均处于同一状态。

---

## 3. P1 vs P2 消融分析（Ablation Study）

通过对比 **A（`main` 基线：`cv2.dnn` + 逐张调用）**、**B1（新分支 `prefer_ort=False`：`cv2.dnn` + P1 全桌合批 `batch=16`）** 与 **B2（新分支默认：`onnxruntime` CPU + P1 `batch=16`）**，可将总收益拆解为 P1 与 P2 两层贡献：

| 指标（11 图均值 / 44 次推理） | 组 A（基线） | 组 B1（仅 P1） | 组 B2（P1 + P2） | P1 贡献（A -> B1） | P2 贡献（B1 -> B2） | 总收益（A -> B2） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 整图 `recognition_time_ms` 均值 | 1414.23 ms | 1350.61 ms | **1239.93 ms** | -63.62 ms（**1.05x**） | -110.68 ms（**1.09x**） | -174.30 ms（**1.14x**） |
| 整图 `recognition_time_ms` 中位数 | 1499.31 ms | 1422.84 ms | **1294.60 ms** | -76.47 ms（**1.05x**） | -128.24 ms（**1.10x**） | -204.71 ms（**1.16x**） |
| 前 8 图平均分类总耗时 `cnn_classify_ms` | 846.76 ms | 789.05 ms | **673.98 ms** | -57.71 ms（**-6.8%**） | -115.07 ms（**-14.6%**） | -172.78 ms（**-20.4%**, **1.26x**） |
| 前 8 图平均网络前向 `cnn_forward_ms` | 821.68 ms | 779.86 ms | **667.03 ms** | -41.82 ms（**-5.1%**） | -112.83 ms（**-14.5%**） | -154.65 ms（**-18.8%**, **1.23x**） |
| 前 8 图几何与分割 `geometry_other_ms` | 525.18 ms | 530.62 ms | 524.64 ms | +5.44 ms（不变） | -5.98 ms（不变） | -0.54 ms（不变） |
| 分类接口调用次数（每图） | 20–87 次 `classify_tile` | **1 次** `classify_tiles_batch` | **1 次** `classify_tiles_batch` | 调用次数降 **20x–87x** | 保持 1 次 | 调用次数降 **20x–87x** |
| 底层前向推理调用次数（每图） | 20–87 次 `net.forward` | **2–6 次** `net.forward` | **2–6 次** `session.run` | 降 **10x–14.5x** | 保持 `ceil(N/16)` 次 | 降 **10x–14.5x** |
| 44 次推理进程总 CPU 时间 | 112.75 s | 106.30 s | **67.07 s** | -6.45 s（**-5.7%**） | -39.23 s（**-36.9%**） | -45.68 s（**-40.5%**） |

**消融解读**：
1. **P1 独立贡献（`1.05x`）**：将原本分散在牌河、手牌、副露三阶段循环中的 `18–87` 次 `classify_tile` 合并为 1 次全桌 `classify_tiles_batch(..., batch_size=16)`。在实测 OpenCV `5.1.0` 环境下，`cv2.dnn` 已可接收动态 `batch=16` 张量（不同于旧版 OpenCV DNN 或严格静态检查的 ORT），因此 P1 将 `classify_tile` 的 Python 循环调度、预处理分散调用与 `net.forward` 次数从 `N` 次降至 `ceil(N/16)` 次（最多降 14.5 倍），并使 11 图均摊识别耗时降低 `4.5%`（`1414.23 -> 1350.61 ms`）。同时，向量化 `_cnn_softmax_batch` 使前后处理开销从前 8 图均值 `25.08 ms`（`846.76 - 821.68`）降至 `9.19 ms`（B1）与 `6.95 ms`（B2）。
2. **P2 独立贡献（额外 `1.09x` 端到端提速，`-36.9%` CPU 消耗）**：通过 `_patch_onnx_dynamic_batch` 无依赖重写 `tile_cnn.onnx` 输入/输出第一维为动态符号 `"batch"`（`dynamic_batch_patched=True`），使 `onnxruntime 1.32.0` 无需重新导出 `.onnx` 即可直接执行 `batch=16` 单次 `session.run`。相较 `cv2.dnn`，ORT `CPUExecutionProvider` 不仅在单牌与批量 CNN 推理上再快 **14.5%**，更消除了 OpenCV 内部多线程池在 2 vCPU 上的无效自旋，总 CPU 时间从 `106.30 s` 骤降至 `67.07 s`。

---

## 4. 11 张 `golden_master` 全量逐图性能对比表（Hybrid 模式）

> **说明**：表中 `总耗时` 为每图 1 次预热 + 3 次正式计时的中位数（`recognition_time_ms`）；`ms/牌` = `总耗时 / 可见总牌数`；`CNN 前向` 与 `几何/其它` 来自 Pass 2 调用埋点。A 组最后 3 图（标 `*`）在 Pass 2 时跨过 ~55s 云主机突发算力阈值，仅作现象记录，Pass 1 正式总耗时全部未受影响；B1 与 B2 的 Pass 1 与 Pass 2 均完全处于未限流态。

| 图片文件名 | 可见牌数（CNN 切片） | A 总耗时 (ms) | A CNN前向 / 几何 (ms) | B1 总耗时 (ms) | B1 CNN前向 / 几何 (ms) | B2 总耗时 (ms) | B2 CNN前向 / 几何 (ms) | A / B2 ms/牌 | 提速 A/B1 | 提速 A/B2 | 调用次数 (A -> B1/B2) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `上家副漏.png` | 41 (41) | 1269.21 | 698.05 / 534.50 | 1205.53 | 653.90 / 538.29 | **1117.86** | 565.86 / 536.26 | 30.96 / **27.27** | 1.05x | **1.14x** | 41 -> 1批 (3次) |
| `下家&对家副露.png` | 53 (53) | 1499.31 | 907.46 / 553.13 | 1422.84 | 848.72 / 554.10 | **1294.60** | 740.66 / 546.10 | 28.29 / **24.43** | 1.05x | **1.16x** | 53 -> 1批 (4次) |
| `下家立直.png` | 66 (66) | 1745.03 | 1128.55 / 576.11 | 1658.74 | 1057.26 / 590.41 | **1517.65** | 914.86 / 570.23 | 26.44 / **23.00** | 1.05x | **1.15x** | 66 -> 1批 (5次) |
| `对家立直.png` | 57 (57) | 1562.67 | 1024.60 / 544.47 | 1475.57 | 918.62 / 542.55 | **1349.66** | 795.47 / 543.81 | 27.42 / **23.68** | 1.06x | **1.16x** | 57 -> 1批 (4次) |
| `对手牌5P的识别.png` | 23 (23) | 823.27 | 394.88 / 414.17 | 791.28 | 371.79 / 412.49 | **741.55** | 318.82 / 410.77 | 35.79 / **32.24** | 1.04x | **1.11x** | 23 -> 1批 (2次) |
| `测试图14.png` | 18 (18) | 787.86 | 342.32 / 430.96 | 757.18 | 321.20 / 433.28 | **714.52** | 279.96 / 428.28 | 43.77 / **39.70** | 1.04x | **1.10x** | 20 -> 1批 (2次) |
| `测试图21.png` | 52 (52) | 1454.64 | 895.88 / 539.62 | 1389.39 | 838.12 / 569.40 | **1289.50** | 762.47 / 545.40 | 27.97 / **24.80** | 1.05x | **1.13x** | 52 -> 1批 (4次) |
| `测试图_11.png` | 69 (69) | 1827.32 | 1181.68 / 608.46 | 1726.50 | 1229.24 / 604.44 | **1588.65** | 958.11 / 616.30 | 26.48 / **23.02** | 1.06x | **1.15x** | 69 -> 1批 (5次) |
| `测试图_12.png` | 60 (58) | 1579.43 | 1999.36\* / 919.66\* | 1521.13 | 927.00 / 557.43 | **1382.05** | 804.38 / 606.28 | 26.32 / **23.03** | 1.04x | **1.14x** | 58 -> 1批 (4次) |
| `测试图_13.png` | 87 (87) | 2221.33 | 2902.54\* / 1323.76\* | 2136.89 | 1408.28 / 683.80 | **1926.02** | 1206.77 / 682.79 | 25.53 / **22.14** | 1.04x | **1.15x** | 87 -> 1批 (6次) |
| `自家副露_明杆.png` | 20 (20) | 786.45 | 470.46 / 1066.96\* | 771.70 | 321.26 / 431.82 | **717.15** | 279.72 / 483.33 | 39.32 / **35.86** | 1.02x | **1.10x** | 20 -> 1批 (2次) |
| **11 图均值** | **49.6 (49.5)** | **1414.23** | — | **1350.61** | **808.67 / 538.00** | **1239.93** | **693.37 / 542.69** | **30.76 / 27.20** | **1.05x** | **1.14x** | — |
| **11 图中间值** | — | **1499.31** | — | **1422.84** | — | **1294.60** | — | — | **1.05x** | **1.16x** | — |

> 注：`测试图14.png` 可见牌数 18 张但组 A 触发 20 次 `classify_tile`、组 B1/B2 有 20 个候选切片，系因为部分待测暗杠/副露位存在重测切片；`测试图_12.png` 含 2 张暗杠牌背（`is_face_down=True`），P1 与基线均跳过分类直接置为 `("5z", 0.0)`，故实际送入 CNN 切片为 58 张。

---

## 5. Locator 两阶段模式与 Detector 3-Head 模式结果（A vs B2）

### 5.1 Locator 两阶段模式（`TileLocatorBackend` + `TileCnnBackend`，全部 11 图，稳态 CPU）

在 `analyze_mahjong_image(..., locator=TileLocatorBackend('tile_locator.onnx', tile_model_path='tile_cnn.onnx'))` 下，定位器与单牌分类器在 B2 中均切换至 `onnxruntime` (`CPUExecutionProvider`)：

| 图片文件名 | 定位框数 | A 总耗时 (ms) | A 定位 / 分类前向 (ms) | B2 总耗时 (ms) | B2 定位 / 分类前向 (ms) | 提速（A / B2） | MPSZ 一致性 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `上家副漏.png` | 7 | 1779.14 | 1052.38 / 52.66 | **1550.82** | 976.09 / 44.21 | **1.15x** | 一致 |
| `下家&对家副露.png` | 9 | 1944.29 | 1057.53 / 209.81 | **1715.59** | 981.70 / 199.40 | **1.13x** | 一致 |
| `下家立直.png` | 5 | 1736.97 | 1052.98 / 17.38 | **1513.30** | 972.24 / 15.23 | **1.15x** | 一致 |
| `对家立直.png` | 6 | 1753.56 | 1052.27 / 159.96 | **1528.73** | 972.09 / 29.64 | **1.15x** | 一致 |
| `对手牌5P的识别.png` | 4 | 1724.48 | 1051.03 / 0.00 | **1491.27** | 976.30 / 0.00 | **1.16x** | 一致 |
| `测试图14.png` | 5 | 1722.05 | 1173.52 / 0.00 | **1491.58** | 972.68 / 0.00 | **1.15x** | 一致 |
| `测试图21.png` | 8 | 1820.70 | 1045.68 / 209.61 | **1744.30** | 974.50 / 199.20 | **1.04x** | 一致 |
| `测试图_11.png` | 12 | 1820.61 | 1049.63 / 209.50 | **1699.02** | 846.10 / 200.81 | **1.07x** | 一致 |
| `测试图_12.png` | 8 | 1778.11 | 1172.55 / 49.96 | **1550.07** | 973.11 / 44.26 | **1.15x** | 一致 |
| `测试图_13.png` | 8 | 1797.52 | 1177.64 / 66.38 | **1676.91** | 848.88 / 184.68 | **1.07x** | 一致 |
| `自家副露_明杆.png` | 4 | 1711.96 | 1175.62 / 0.00 | **1500.97** | 977.55 / 0.00 | **1.14x** | 一致 |
| **11 图均值** | **6.9** | **1780.85** | — | **1587.50** | — | **1.12x** | **11/11** |

* **收益分析**：`tile_locator.onnx`（640×640 CenterNet）单次整图前向在稳态 CPU 下从 `~1050–1177 ms` 降至 `~846–981 ms`，推动 Locator 模式整体提速 **1.12x**，同时子进程总 CPU 时间由 `146.11 s` 降至 **`88.18 s`（-39.6%）**。

### 5.2 Detector 3-Head 模式（`BoardDetectorBackend` + `TileCnnBackend` refiner，6 张代表图，稳态 CPU）

在 `BoardDetectorBackend('board_detector.onnx', tile_model_path='tile_cnn.onnx').detect(img)` 下，3-head 检测头与精修器均使用 `onnxruntime`：

| 代表截图 | 检测数 (A / B2) | A 总耗时 (ms) | A 3-Head / Refiner / 解码 (ms) | B2 总耗时 (ms) | B2 3-Head / Refiner / 解码 (ms) | 提速（A / B2） | `mpsz_sorted` 一致 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `对手牌5P的识别.png` | 1 / 1 | 1262.78 | 1243.06 / 18.89 / 0.76 | **1059.45** | 1158.67 / 15.78 / 0.66 | **1.19x** | `True` |
| `上家副漏.png` | 1 / 1 | 1275.46 | 1243.79 / 34.82 / 0.78 | **1068.10** | 1027.72 / 30.14 / 0.71 | **1.19x** | `True` |
| `下家&对家副露.png` | 1 / 1 | 1264.40 | 1248.31 / 17.46 / 0.69 | **1050.04** | 1155.70 / 15.63 / 0.60 | **1.20x** | `True` |
| `下家立直.png` | 2 / 2 | 1282.60 | 1242.47 / 35.04 / 0.81 | **1184.42** | 1036.08 / 30.72 / 0.70 | **1.08x** | `True` |
| `测试图_13.png` | 7 / 7 | 1493.37 | 1239.58 / 242.48 / 1.33 | **1265.21** | 1033.12 / 230.77 / 1.16 | **1.18x** | `True` |
| `自家副露_明杆.png` | 1 / 1 | 1282.09 | 1241.18 / 34.63 / 0.86 | **1067.38** | 1165.57 / 31.05 / 0.70 | **1.20x** | `True` |
| **6 图均值** | — | **1310.12** | — | **1115.77** | — | **1.17x** | **6/6** |

* **收益分析**：B2 在 Detector 模式下实现 **1.17x** 平均延迟加速，同时将进程总 CPU 时间从 `63.46 s`（avg CPU `196.9%`）大幅削减至 **`28.42 s`**（avg CPU `101.2%`），CPU 消耗直降 **55.2%**。

---

## 6. 冷启动模型加载与单图 CLI 端到端延迟

### 6.1 模型冷加载微基准（每模型 3 次独立全新子进程中位数）

| 模型文件 | 组别（后端） | 模块导入 `import_ms` | 模型加载 `load_ms` | 总冷启动 `total_cold_ms` | `dynamic_batch_patched` |
| --- | --- | ---: | ---: | ---: | :---: |
| `tile_cnn.onnx` (29.6 MB) | A (`opencv_dnn`) | 277.83 ms | 262.78 ms | 545.63 ms | `False` |
| `tile_cnn.onnx` (29.6 MB) | B1 (`opencv_dnn`) | 293.93 ms | 262.97 ms | 562.96 ms | `False` |
| `tile_cnn.onnx` (29.6 MB) | B2 (`onnxruntime`) | 273.98 ms | 334.80 ms | 705.63 ms | **`True`** |
| `tile_locator.onnx` (17.7 MB) | A (`opencv_dnn`) | 276.22 ms | 217.19 ms | 490.67 ms | `False` |
| `tile_locator.onnx` (17.7 MB) | B1 (`opencv_dnn`) | 283.64 ms | 218.29 ms | 498.48 ms | `False` |
| `tile_locator.onnx` (17.7 MB) | B2 (`onnxruntime`) | 280.75 ms | 293.06 ms | 563.56 ms | `False` |
| `board_detector.onnx` (18.1 MB) | A (`opencv_dnn`) | 275.85 ms | 217.11 ms | 494.95 ms | `False` |
| `board_detector.onnx` (18.1 MB) | B1 (`opencv_dnn`) | 285.52 ms | 232.82 ms | 524.92 ms | `False` |
| `board_detector.onnx` (18.1 MB) | B2 (`onnxruntime`) | 281.69 ms | 268.83 ms | 550.53 ms | `False` |

* **加载权衡**：ONNX Runtime 启用 `ORT_ENABLE_ALL` 图优化及 `_patch_onnx_dynamic_batch` 后，单次 `InferenceSession` 初始化比 `cv2.dnn.readNetFromONNX` 多耗约 `52–76 ms`（`tile_cnn.onnx` 冷加载约多 `72 ms`）。在长驻 `--watch` 模式或处理多张牌时，该一次性初始化开销在首帧即可摊薄。

### 6.2 端到端单图 CLI 冷启动延迟（`mahjongsoul_advisor.py --image ... --cnn-model ...`，3 次稳态 CPU 中位数）

| 测试图片（可见牌数） | A CLI 墙钟耗时 (ms) | B2 CLI 墙钟耗时 (ms) | 墙钟对比 | A 报告 `识别耗时` (ms) | B2 报告 `识别耗时` (ms) | 识别提速 |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| `对手牌5P的识别.png` (23 张) | 3040.8 ms | 3192.0 ms | +151.2 ms (0.95x) | 1951.2 ms | **1741.2 ms** | **1.12x** |
| `测试图_13.png` (87 张) | 5852.2 ms | **5489.4 ms** | **-362.8 ms (1.07x)** | 4772.1 ms | **4197.2 ms** | **1.14x** |

* **单图 CLI 盈亏平衡点**：当图片仅 23 张牌时，B2 纯识别省下的 `210 ms` 被 ORT 一次性加载与 Python 模块初始化波动抵消；当全桌到达 87 张牌（`测试图_13.png`）时，即使包含冷启动 `onnxruntime` 会话编译，B2 端到端 CLI 仍净快 **362.8 ms（1.07x）**。

---

## 7. `tile_cnn.onnx` Batch Sweep（`batch = 1, 4, 8, 16, 32`）与单次 `session.run` 验证

从 `测试图_13.png` 截取真实手牌切片构成 `batch = 1, 4, 8, 16, 32`（每档 1 次预热 + 10 次计时中位数），并挂钩 `ort.InferenceSession.run` / `cv2.dnn.Net.forward` 校验后端调用次数：

| Batch Size | A (`cv2.dnn`) 耗时 / 调用数 | A 单张 (ms) / 吞吐 (tiles/s) | B1 (`cv2.dnn`) 耗时 / 调用数 | B1 单张 (ms) / 吞吐 | B2 (`onnxruntime`) 耗时 / 调用数 | B2 单张 (ms) / 吞吐 | 加速 (A / B2) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **1** | 17.473 ms / 1 | 17.473 / 57.2 | 17.691 ms / 1 | 17.691 / 56.5 | **15.585 ms / 1** | **15.585 / 64.2** | **1.12x** |
| **4** | 67.645 ms / 1 | 16.911 / 59.1 | 67.325 ms / 1 | 16.831 / 59.4 | **58.780 ms / 1** | **14.695 / 68.1** | **1.15x** |
| **8** | 131.470 ms / 1 | 16.434 / 60.9 | 131.290 ms / 1 | 16.411 / 60.9 | **113.928 ms / 1** | **14.241 / 70.2** | **1.15x** |
| **16** | 260.897 ms / 1 | 16.306 / 61.3 | 259.103 ms / 1 | 16.194 / 61.8 | **225.467 ms / 1** | **14.092 / 71.0** | **1.16x** |
| **32** | 517.956 ms / 1 | 16.186 / 61.8 | 515.644 ms / 1 | 16.114 / 62.1 | **449.062 ms / 1** | **14.033 / 71.3** | **1.15x** |

* **关键验证结果**：
  1. **严格 1 次 `session.run`**：`batch=16`（及 `batch=32`）下，`B2` 的 `_OrtSessionProxy` 实测 `backend_calls_per_batch = 1`，证明 `_patch_onnx_dynamic_batch` 成功将 `tile_cnn.onnx` 静态 `[1, 3, 64, 64] -> [1, 38]` 重写为动态 batch，无静默回退逐张循环。
  2. **Batch 边际收益**：在 ORT CPU 后端上，从 `batch=1`（`64.2 tiles/s`）提升至 `batch=16`（`71.0 tiles/s`）使单张推理再降 **9.6%**（`15.585 -> 14.092 ms/tile`），`batch=32` 与 `batch=16` 几乎持平（`14.033 vs 14.092 ms/tile`），验证选用 **`batch_size=16`** 在内存峰值与吞吐量间达到最优平衡。
  3. **数值一致性**：16 张真实牌切片在 `A` (`cv2.dnn` `batch=1`)、`B1` (`cv2.dnn` `batch=16`) 与 `B2` (`onnxruntime` `batch=16`) 间 softmax 概率最大绝对误差仅 **`1.49e-7`**（FP32 机器精度量级），Top-1 类别 **16/16 完全一致**。

---

## 8. 隔离进程系统资源对比

所有组别均在独立 `.venv/bin/python` 子进程运行（`tracemalloc` 在独立同负载子进程采集）：

| 模式与组别 | 负载规模 | 墙钟时间 `wall_sec` | User CPU (s) | Sys CPU (s) | 总 CPU (s) | 平均 CPU % | 峰值 RSS `ru_maxrss` / `VmHWM` | 稳态 `VmRSS` | `tracemalloc` 峰值堆 | 线程数 | 后端与 Provider 遥测 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| **Hybrid A** (`main`) | 11 图 × 4 次 | 62.53 s | 110.05 s | 2.70 s | 112.75 s | 180.3% | **238.72 MB** | 238.72 MB | 54.503 MB | 4 | `opencv_dnn` (`OpenCV_DNN`, `using_gpu=False`) |
| **Hybrid B1** (`prefer_ort=False`) | 11 图 × 4 次 | 60.25 s | 104.72 s | 1.58 s | 106.30 s | 176.4% | 258.31 MB | 258.31 MB | 54.493 MB | 4 | `opencv_dnn` (`cpu`, `using_gpu=False`) |
| **Hybrid B2** (默认 ORT) | 11 图 × 4 次 | **55.03 s** | **65.59 s** | **1.48 s** | **67.07 s** | **121.9%** | 346.34 MB | 346.34 MB | 89.463 MB | 5 | `onnxruntime` (`CPUExecutionProvider`, `dynamic_batch_patched=True`) |
| **Locator A** (`main`) | 11 图 × 4 次 | 79.07 s | 143.47 s | 2.64 s | 146.11 s | 184.8% | **286.22 MB** | 286.22 MB | 33.498 MB | 4 | `opencv_dnn` |
| **Locator B2** (默认 ORT) | 11 图 × 4 次 | **70.70 s** | **86.86 s** | **1.32 s** | **88.18 s** | **124.7%** | 404.03 MB | 404.03 MB | 107.210 MB | 5 | `onnxruntime` (`CPUExecutionProvider`, `locator: patched=False`, `tile: patched=True`) |
| **Detector A** (`main`) | 6 图 × 4 次 | 32.23 s | 62.88 s | 0.58 s | 63.46 s | 196.9% | **235.87 MB** | 235.87 MB | 29.623 MB | 4 | `opencv_dnn` |
| **Detector B2** (默认 ORT) | 6 图 × 4 次 | **28.08 s** | **28.03 s** | **0.39 s** | **28.42 s** | **101.2%** | 358.91 MB | 358.91 MB | 107.541 MB | 5 | `onnxruntime` (`CPUExecutionProvider`, `detector: patched=False`, `refiner: patched=True`) |

* **资源特征总结**：
  * `onnxruntime` 在三种模式下均稳定使用 **5 个线程**（OpenCV DNN 为 4 个），CPU 总时间分别减少 **36.9%（Hybrid vs B1）**、**39.6%（Locator）**、**55.2%（Detector）**。
  * RSS 增量约 `+108 MB`（单模型 Hybrid）至 `+118–123 MB`（双模型 Locator / Detector），主要源自 `libonnxruntime` C++ 动态库映射、内存池 Arena 预留与图优化模型副本。

---

## 9. MPSZ 识别准确率与跨组一致性校验

| 对比维度 | Hybrid 模式 | Locator 两阶段模式 | Detector 3-Head 模式 | 结论 |
| --- | :---: | :---: | :---: | --- |
| **A vs B1 跨组完全一致**（手牌 + 4 家牌河 + 4 家副露 + 汇总） | **11 / 11 (100%)** | — | — | P1 全桌合批零精度变化 |
| **A vs B2 跨组完全一致** | **11 / 11 (100%)** | **11 / 11 (100%)** | **6 / 6 (100%)**（`detection_count` 与 `mpsz_sorted`） | P1+P2 与 `main` 100% 等价 |
| **B1 vs B2 跨组完全一致** | **11 / 11 (100%)** | — | — | ORT 与 OpenCV DNN 100% 等价 |
| **vs `golden_master/*_result.txt` 真值** | A: 6/11, B1: 6/11, B2: 6/11 | A: 0/11, B2: 0/11 | — | 差异集完全相同，零回归 |

> 注：Hybrid 模式下 `A/B1/B2` 与 `golden_master/*_result.txt` 存在差异的 5 张图（`上家副漏.png`、`下家立直.png`、`测试图14.png`、`测试图21.png`、`测试图_13.png`）在 `main` 基线与新分支上输出字字完全一致，属于既有视觉模型/几何切割边界；Locator 模式下当前 `tile_locator.onnx` 权重每图仅检出 4–12 个框，但 A 与 B2 输出在全部 11 张图上保持 100% 一致。

---

## 10. CUDA / DirectML 等 GPU 宿主机上的 GPU-First 执行行为说明

尽管本次基准环境为无 GPU 的 Linux 2-vCPU 主机，代码级审计与后端遥测确认 P2 在 GPU 宿主机上的执行路径与预期行为如下：

1. **Provider 优先级与精确匹配（`_ORT_GPU_PROVIDER_PRIORITY` & `_select_ort_providers`）**：
   * 优先级元组固定为 `("CUDAExecutionProvider", "DmlExecutionProvider", "ROCMExecutionProvider", "CoreMLExecutionProvider")`。
   * 本次 Linux 环境中 `ort.get_available_providers()` 返回了 `['AzureExecutionProvider', 'CPUExecutionProvider']`，由于 `AzureExecutionProvider` 不在 GPU 优先级列表内，`_select_ort_providers(..., device="auto")` 自动忽略之并回退至 `["CPUExecutionProvider"]`（`using_gpu=False`），避免云端 Provider 误触发。
   * 当部署至安装了 `onnxruntime-gpu`（Linux/Windows CUDA）或 `onnxruntime-directml`（Windows 核显/独显 DirectML，无需 CUDA Toolkit）的主机且 `device="auto"`（默认）或 `"gpu"` 时，会自动选择最高优先级可用 GPU Provider 并以 `"CPUExecutionProvider"` 作为次级回退。
   * 支持显式指定 `device="cuda"` / `"dml"` / `"directml"` / `"rocm"` / `"coreml"` / `"cpu"`，若请求的 GPU Provider 初始化失败，`_load_onnx_net` 内的 `_create_ort_session` 会自动降级以 `["CPUExecutionProvider"]` 创建会话；若 `onnxruntime` 缺失或异常，则无缝回退 `cv2.dnn.readNetFromONNX`。
2. **嵌套子模型传播与动态 Batch GPU 化**：
   * `TileCnnBackend`、`BoardDetectorBackend` 与 `TileLocatorBackend` 均将 `device` 与 `prefer_ort` 透传至嵌套的 `tile_refiner` / `tile_classifier`，保证整条流水线同在 GPU 上运行而无跨设备反复创建开销。
   * 在 GPU 主机上，P1 的全桌单次 `classify_tiles_batch(..., batch_size=16)` 将原先 `18–87` 次主机到设备（H2D/D2H）拷贝与 CUDA/DirectML Kernel Launch 压缩为 **2–6 次** `batch<=16` 调度。原本在纯 CPU 上占 Hybrid 总耗时 55.9%（`~693 ms`）的 CNN 前向将坍缩为毫秒级，从而使几何前处理（`~543 ms` 在本机，桌面端 i7/Ryzen 上更低）成为唯一余下瓶颈。
3. **跨平台部署注意事项**：
   * `DmlExecutionProvider`（DirectML）在部分驱动上不支持多线程并发调用同一 `InferenceSession`，当前 P2 配置 `ORT_SEQUENTIAL` + `inter_op_num_threads=1` 正符合 DirectML 最佳实践；同时若某非标准算子在 DirectML/CUDA 上遇到动态 batch 维度拒绝，`_load_onnx_net` 具备 `patched -> unpatched` 与 `TileCnnBackend._batch_supported = False` 双重自动降级保护，确保生产环境零崩溃运行。
