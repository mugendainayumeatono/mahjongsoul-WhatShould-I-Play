---
name: mahjong-cnn-colab-training
description: >-
  Project-specific operational runbook for training Mahjong Soul CNN models
  (MahjongTileCNN, MahjongDetectorCNN & MahjongLocatorCNN) via
  vision_training/start_training.py and managing Google Colab compute runtimes
  (pre-allocating, querying, reusing via --existing-runtime, and releasing) via
  vision_training/colab_runtime_manager.py on Google Colab REST API using
  separated code (mahjong_cnn_bundle.zip) and Google Drive dataset
  (data_set.zip via rclone). Use when the user asks to train or retrain the
  vision CNN models, acquire/list/inspect/release Colab GPU/TPU runtimes, train
  on a pre-allocated Colab runtime, create a custom training config, update the
  Drive dataset archive, or verify Colab training logs and exported ONNX
  outputs.
---

# 雀魂 CNN 模型 Colab 端到端训练操作手册

适用于本仓库 `vision_training/` 下从零训练 `MahjongTileCNN`（38 类单牌分类器）、`MahjongDetectorCNN`（37 类 CenterNet-FPN 全盘检测器）与 `MahjongLocatorCNN`（无类别 CenterNet-FPN 麻将牌定位器）的标准端到端云端训练流程。

## 核心架构约定（必守）

1. **代码与数据集严格分离**：
   - `mahjong_cnn_bundle.zip` 仅含代码、配置与示例图（~1.05 MB，**0 张数据集图片**）。
   - `data_set.zip` 独立存放 38 类切片（`<class>/<img.png>`，含 37 类 MPSZ + `bad`），托管于 Google Drive `gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip`。
   - **严禁向 Google Drive 逐个上传大量散装 PNG 切片**（Google Drive 创建小文件限速约 2–4 个/秒）；数据集同步必须以单个 `data_set.zip` 形式进行。
2. **默认走无头 `rclone` 链路**：
   - 使用 `--drive-mount-method rclone` 时，`start_training.py` 仅上传代码包（~1.05 MB）与临时 `rclone.conf`，由 Colab 远端挂载 `gdrive:` 后通过 `rclone copyto` 拉取 `data_set.zip` 并解压到工作区训练。
3. **仓库与凭证卫生**：
   - 严禁提交 `vision_training/data_set/*`、`vision_training/build/`、`vision_training/outputs/`、`rclone.conf`、`debug_output/`，以及临时生成的运行时 JSON（如 `--out-file` 产物）或 OAuth Token 文件；所有临时运行时描述文件与训练日志均应写入会话 `<scratch_dir>/`；严禁执行 `git push`。

---

## 步骤 1：事先确认训练参数、自定义配置、运行时模式与加速卡回退策略（禁止臆测）

`vision_training/start_training.py` 强制要求显式指定 `--config`，且训练会消耗 Colab GPU/TPU 算力。**启动前必须向用户逐项确认清楚以下所有未明确事项**：

### 1.1 训练配置选择与自定义配置文件生成

若用户未提及训练参数，必须先向用户确认选用哪种方式：
- **预设 `full.json`**（`vision_training/configs/full.json`）：正式全量训练（60 轮单牌 + 40 轮检测器 + 40 轮定位器 × 400 棋盘）。
- **预设 `smoke.json`**（`vision_training/configs/smoke.json`）：冒烟验证（5 轮单牌 + 3 轮检测器 + 3 轮定位器 × 64 棋盘，T4 约 1–2 分钟）。
- **用户单独指定 config 参数**：
  1. 先读取 `vision_training/configs/full.json` 与 `vision_training/configs/smoke.json` 作为参考基线，核对所选 `--stage` 必需的全部参数：
     - **公共必需参数（所有 stage）**：`lr`（`> 0` 浮点数）、`seed`（整数）、`device`（非空字符串，通常 `"auto"`）、`num_workers`（`>= 0` 整数）、`export_onnx`（布尔值）。
     - **单牌分类器必需参数（包含 `tile` 或 `all`）**：`epochs_tile`（`>= 1` 整数）、`batch_size`（`>= 1` 整数）。
     - **全盘检测器必需参数（包含 `detector` 或 `all`）**：`epochs_detector`（`>= 1` 整数）、`boards_per_epoch`（`>= 1` 整数）、`val_boards`（`>= 1` 整数）、`detector_batch_size`（`>= 1` 整数）。
     - **麻将牌定位器必需参数（包含 `locator` 或 `all`）**：`epochs_locator`（`>= 1` 整数）、`boards_per_epoch`（`>= 1` 整数，与检测器共用）、`val_boards`（`>= 1` 整数，与检测器共用）、`locator_batch_size`（`>= 1` 整数）。
  2. **逐项检查缺失参数并持续向用户确认**：对照上述必需键，列出用户尚未指定的参数（可附上 `full.json` / `smoke.json` 中的参考值方便决策），**严禁未经确认擅自默默补齐缺省值**；必须继续与用户确认，直到全部必需参数齐备。
  3. **创建新配置文件并校验完整性**：在 `vision_training/configs/` 下新建 JSON 配置文件（如 `vision_training/configs/<custom_name>.json`，不覆盖 `full.json` 与 `smoke.json`），将全部确认后的参数写入，并校验配置文件格式与参数完备性（运行 `validate_training_config` 校验通过，确认无缺项、无非法类型或未知键）：
     ```bash
     .venv/bin/python -c "from pathlib import Path; from vision_training.start_training import validate_training_config; print(validate_training_config(Path('vision_training/configs/<custom_name>.json'), stage='<all|tile|detector|locator|tile,locator>'))"
     ```

### 1.2 其余启动项、运行时生命周期模式与加速卡缺货回退策略（均须事先确认）

1. **训练阶段（`--stage`）**：`all`（默认，依次训练 `tile -> detector -> locator`）、`tile`（仅单牌）、`detector`（仅全盘检测器）、`locator`（仅牌位置定位器）或逗号分隔子集（如 `tile,locator`）。
2. **数据集是否需要重新打包上传 Drive**：
   - 无新切片：直接复用 Drive 现有的 `gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip`（跳过步骤 3）。
   - 本地 `vision_training/data_set/` 有新增或清洗：需先执行步骤 3 生成并更新 Drive 上的 `data_set.zip`。
3. **运行时生命周期模式（Runtime Lifecycle Mode）**：
   - **复用已有预分配实例**（由 `vision_training/colab_runtime_manager.py` 管理）：直接通过 `start_training.py --existing-runtime <runtimes/<id> | <id> | <runtime.json> | auto>` 连接现有实例；训练期间不会新申请算力，结束后也不会自动释放。
   - **先独立申请并保留常驻实例，再复用训练**（推荐用于 `V5E1` / `V6E1` / `A100` 等稀缺卡需要多次迭代、调参或排障的场景）：先用 `colab_runtime_manager.py acquire` 抢占并持久化实例，再按需多次执行 `start_training.py --existing-runtime ...`，待全部任务完成后再经用户确认手动 `release`。
   - **单次自动申请并自动释放**（默认模式）：直接运行 `start_training.py`（不传 `--existing-runtime` / `--runtime-name`），由脚本按本次任务自动申请加速卡，训练完成或失败后立即自动释放。
4. **目标加速器规格（`--accelerator`）与缺货回退策略**：
   - 统一通过 `--accelerator` 参数指定，型号名称与 `start_training.py --list-specs` / `colab_runtime_manager.py specs` 返回值完全一致：
     - **GPU**：`T4` / `L4` / `G4` / `A100` / `H100`（`--accelerator <T4|L4|G4|A100|H100>`，可选 `--high-mem`）
     - **TPU**：`V5E1`（`SHAPE_STANDARD`，16 GB HBM）/ `V6E1`（`SHAPE_STANDARD`，32 GB HBM）（`--accelerator <V5E1|V6E1>`）
     - **CPU / 自动**：`NONE`（CPU）/ `AUTO`（按优先级自动选取可用加速器）
   - **同时事先确认当 Colab 报 `CreateAssignment: generic::resource_exhausted` 时的回退策略**（例如：按用户同意的顺位如 `V6E1 -> V5E1 -> L4 -> T4` 或 `A100 -> L4 -> T4` 自动回退、暂停询问用户再换卡，或直接中止）。
   - **禁止**在未事先取得用户确认的情况下擅自切换 GPU/TPU 规格。

---

## 步骤 2：环境与远端预检

使用项目虚拟环境（Linux: `.venv/bin/python`；Windows: `.venv\Scripts\python.exe`）执行只读检查：

1. 检查 Colab 认证、可用硬件规格与当前活跃运行时：
   ```bash
   .venv/bin/python vision_training/colab_runtime_manager.py specs
   .venv/bin/python vision_training/colab_runtime_manager.py list
   ```
   - 也可使用 `.venv/bin/python vision_training/start_training.py --list-specs` 查询可用规格。
   - 通过 `colab_runtime_manager.py list` 核对当前是否已有可复用的预分配实例，或是否存在异常残留的未释放运行时（若环境同时提供 Colab MCP 工具，也可交叉核对 `list_runtimes`）。
2. 检查本地 `rclone` 配置及 Google Drive 数据集归档状态：
   ```bash
   rclone listremotes
   rclone ls gdrive:AI/mahjongsoul-WhatShould-I-Play
   ```
   - 确认 `[gdrive]` 存在，且 `gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip` 已就绪（缺失或需更新时进入步骤 3）。

---

## 步骤 3：（按需）分离打包并更新 Google Drive `data_set.zip`

仅在本地 `vision_training/data_set/` 有新增/清洗切片、或 Google Drive 缺少 `data_set.zip` 时执行：

1. 确认本地 `vision_training/data_set/` 包含完整类别目录与图片，且 `.gitkeep` 保留。
2. 清理旧的 `vision_training/build/` 后执行 `--package-only`：
   ```bash
   rm -rf vision_training/build
   .venv/bin/python vision_training/start_training.py \
     --config vision_training/configs/<config_name>.json \
     --drive-mount-method rclone \
     --package-only
   ```
3. 核验 `vision_training/build/` 产出精确 **3 个文件**：
   - `colab_train_cnn.ipynb`
   - `mahjong_cnn_bundle.zip`（核对 zip 清单确认 **0 张数据集图片**）
   - `data_set.zip`（核对 zip 清单确认类别数与总切片数符合预期）
4. 更新 Google Drive 单文件包：
   - 替换重要历史包前先在 Drive 同目录用 `rclone copyto` 留存 `.bak` 备份。
   - 单文件上传至 `gdrive:AI/mahjongsoul-WhatShould-I-Play/`：
     ```bash
     rclone copyto vision_training/build/data_set.zip gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip
     rclone copyto vision_training/build/mahjong_cnn_bundle.zip gdrive:AI/mahjongsoul-WhatShould-I-Play/mahjong_cnn_bundle.zip
     ```
   - 用 `rclone ls` / `rclone md5sum` 核对远端字节数与 MD5 与本地一致。

---

## Colab 算力管理工具（`colab_runtime_manager.py`）用法

`vision_training/colab_runtime_manager.py` 用于独立管理 Google Colab GPU/TPU 运行时生命周期（先抢卡保留、随时查询、供多次训练复用、按需释放）。全部子命令均共享认证与 API 参数：`--access-token`、`--token-file`、`--quota-project`、`--api-base-url`（默认复用与 `start_training.py` 相同的 ADC / `gcloud` / 环境变量 / MCP 凭据解析链）。

1. **查询可用硬件规格（`specs` / 别名 `list-specs`）**：
   ```bash
   .venv/bin/python vision_training/colab_runtime_manager.py specs
   .venv/bin/python vision_training/colab_runtime_manager.py specs --json
   ```
2. **申请并保留常驻实例（`acquire` / 别名 `create`，默认后台守护进程）**：
   - 复用与 `start_training.py` 相同的规格选择与缺货/超时等待重试逻辑（默认 `--wait-interval 30`、`--wait-retries 50`、`--wait-timeout 300`）。
   - **默认行为（后台守护进程 + 文件日志）**：执行 `acquire` 启动后会自动转为脱离终端的后台守护进程继续抢卡，并将完整日志写入 `<state-dir>/logs/<job_id>.log`（默认 `vision_training/outputs/runtime_manager/logs/<job_id>.log`，已在 `.gitignore` 忽略范围内；也可用 `--log-file` 指定路径），分配成功后**保持实例持续存活**，直到用户显式执行 `release`。
   - 传入 `--foreground` 可切回前台同步阻塞模式；传入 `--json` 时标准输出仅打印纯 JSON（后台模式输出任务元数据含 `job_id`/`pid`/`log_file`，前台模式输出标准化运行时信息并将进度重定向到 `stderr`）。
   ```bash
   # 默认后台守护进程申请（推荐用于 V5E1/V6E1/A100 等稀缺卡长时间抢占）
   .venv/bin/python vision_training/colab_runtime_manager.py acquire \
     --accelerator <T4|L4|G4|A100|H100|V5E1|V6E1|NONE|AUTO> \
     [--high-mem] \
     [--runtime-id <id>] \
     [--wait-interval 30] [--wait-retries 50] [--wait-timeout 300] \
     [--log-file <scratch_dir>/acquire.log] \
     [--state-dir <state_dir>] \
     --out-file <scratch_dir>/colab_runtime.json \
     [--json]

   # 查询后台抢卡任务状态与日志路径（acquire-status / 别名 jobs, status）
   .venv/bin/python vision_training/colab_runtime_manager.py acquire-status [--running-only] [--json]
   .venv/bin/python vision_training/colab_runtime_manager.py acquire-status <job_id> [--json]

   # 停止正在等待/重试的后台抢卡进程（acquire --stop 或独立子命令 stop-acquire / stop / cancel-acquire）
   .venv/bin/python vision_training/colab_runtime_manager.py acquire --stop [--job-id <job_id>] [--accelerator <TYPE>] [--all] [--stop-timeout 5] [--json]
   .venv/bin/python vision_training/colab_runtime_manager.py stop-acquire [<job_id>...] [--accelerator <TYPE>] [--all] [--stop-timeout 5] [--json]
   ```
   - 说明：`acquire --stop` 仅中止仍在等待/重试的后台申请进程（不会释放已经成功分配的实例；已分配实例仍需用 `release` 释放）。若当前存在多个运行中抢卡任务且未指定 `--job-id` / `--accelerator` / `--all`，会列出候选任务并报错提示。
3. **列出当前活跃实例（`list` / 别名 `ls`）**：
   ```bash
   # 人类可读表格
   .venv/bin/python vision_training/colab_runtime_manager.py list

   # 按加速器或类型筛选并导出 JSON
   .venv/bin/python vision_training/colab_runtime_manager.py list \
     --accelerator V5E1 --variant TPU --json --out-file <scratch_dir>/active_runtimes.json

   # 仅输出规范资源名（每行一个 runtimes/<id>，可直接传给 start_training.py --existing-runtime）
   .venv/bin/python vision_training/colab_runtime_manager.py list --names-only
   ```
4. **查看单个实例详情（`get` / 别名 `inspect`）**：
   - 支持完整资源名（`runtimes/<id>`）、裸 ID（`<id>`）或 `acquire`/`list --out-file` 导出的 JSON 文件：
   ```bash
   .venv/bin/python vision_training/colab_runtime_manager.py get <runtimes/<id>|<id>|<scratch_dir>/colab_runtime.json> [--json]
   ```
5. **释放实例（`release` / 别名 `delete`）**：
   ```bash
   # 释放单个或多个实例（支持 runtimes/<id>、裸 ID 或 --out-file 导出的 JSON 文件）
   .venv/bin/python vision_training/colab_runtime_manager.py release <runtimes/<id>|<id>|<scratch_dir>/colab_runtime.json> [...] [--wait-timeout 120] [--json]

   # 释放全部（或按 --accelerator / --variant 过滤后的）活跃实例
   .venv/bin/python vision_training/colab_runtime_manager.py release --all [--accelerator <TYPE>] [--variant <GPU|TPU|CPU>] [--wait-timeout 120] [--json]
   ```
   - 注意：位置参数目标与 `--all` 必须二选一（不可同时传入）；`--accelerator` / `--variant` 仅在与 `--all` 搭配时有效。
6. **凭证与临时文件卫生（必守）**：
   - `--out-file` 保存的运行时 JSON 文件、以及任何临时 `--token-file` / OAuth 凭证文件，**必须放在会话 `<scratch_dir>/` 或仓库外目录**，严禁写入仓库跟踪路径或提交到 Git。

---

## 步骤 4：启动 Colab REST API 云端训练

根据步骤 1.2 与用户确认的运行时生命周期模式，选择对应启动方式（均使用无缓冲输出并将完整日志同步落盘到会话 `<scratch_dir>/`，禁止落盘到仓库目录）：

### 模式 A：标准单次自动申请并自动释放（默认）

```bash
set -o pipefail
.venv/bin/python -u vision_training/start_training.py \
  --config vision_training/configs/<config_name>.json \
  --stage <all|tile|detector|locator|tile,locator> \
  --drive-mount-method rclone \
  --accelerator <A100|H100|L4|G4|T4|V5E1|V6E1|NONE|AUTO> \
  2>&1 | tee <scratch_dir>/colab_train.log
```

### 模式 B：复用已有预分配实例（`--existing-runtime` 模式）

支持通过资源名/裸 ID、JSON 文件或 `auto` 连接由 `colab_runtime_manager.py` 预分配的运行中实例：

```bash
set -o pipefail

# 方式 1：直接传入资源名（runtimes/<id>）或裸 ID（<id>）
.venv/bin/python -u vision_training/start_training.py \
  --config vision_training/configs/<config_name>.json \
  --stage <all|tile|detector|locator|tile,locator> \
  --drive-mount-method rclone \
  --existing-runtime runtimes/<id> \
  2>&1 | tee <scratch_dir>/colab_train.log

# 方式 2：传入 colab_runtime_manager.py acquire/list --out-file 导出的 JSON 文件（支持单对象或单元素数组）
.venv/bin/python -u vision_training/start_training.py \
  --config vision_training/configs/<config_name>.json \
  --stage <all|tile|detector|locator|tile,locator> \
  --drive-mount-method rclone \
  --existing-runtime <scratch_dir>/colab_runtime.json \
  2>&1 | tee <scratch_dir>/colab_train.log

# 方式 3：自动匹配当前唯一活跃实例（未显式传 --accelerator 时不会按默认 T4 过滤；
# 若显式传入非 AUTO 的 --accelerator 则按该型号过滤；0 个或多个匹配时明确报错并列出候选）
.venv/bin/python -u vision_training/start_training.py \
  --config vision_training/configs/<config_name>.json \
  --stage <all|tile|detector|locator|tile,locator> \
  --drive-mount-method rclone \
  --existing-runtime auto \
  2>&1 | tee <scratch_dir>/colab_train.log
```

> **重要生命周期契约（`--existing-runtime` / 向后兼容 `--runtime-name`）**：
> - `--existing-runtime` 与 `--runtime-name` 不可同时传入，且仅支持 `--target colab`。
> - 启用 `--existing-runtime`（或 `--runtime-name`）时，`start_training.py` **绝不新申请实例**，且无论训练成功或失败都**绝不释放/删除该实例**——仅关闭本次临时 Jupyter session，并在日志末尾打印 `Keeping externally managed Colab runtime alive: <name> (release via vision_training/colab_runtime_manager.py release <name>)`。
> - 实例需在不再使用时由用户或经用户确认后执行 `colab_runtime_manager.py release` 显式释放。

### 执行与等待注意事项

1. 后台执行时按配置合理设置 `NotificationTimeoutSeconds`（如 `smoke.json` 设 `180`、`full.json` 设 `600`），**禁止轮询**，等待系统唤醒。
2. **资源缺货/分配超时处理**：`start_training.py`（模式 A）与 `colab_runtime_manager.py acquire` 均内置加速卡等待重试（默认 `--wait-interval 30` 秒、`--wait-retries 50` 次；传 `--wait-retries 0` 可关闭）。若耗尽重试后仍报 `CreateAssignment: generic::resource_exhausted` 或 `context deadline exceeded`，先通过 `colab_runtime_manager.py list` 核实无残留运行时，再严格按步骤 1.2 中与用户事先约定的回退策略执行。

---

## 步骤 5：训练日志、指标与产物验收

训练退出码为 `0` 后逐项核验：

1. **日志关键节点核对**：
   - 本地仅上传 `mahjong_cnn_bundle.zip` 与 `rclone.conf`，且明确跳过本地 `data_set.zip` 上传。
   - 远端成功安装并挂载 `[rclone] Mounted gdrive: at /content/drive/MyDrive`。
   - 远端通过 `rclone copyto` 拉取 Drive 上的 `data_set.zip` 并解压出预期数量的类别与切片。
   - PyTorch CUDA 或 TPU（`torch_tpu` / `torch_xla`）可用，各阶段训练无 `NaN`/异常中断，ONNX vs PyTorch 数值一致性最大误差均 `< 1e-3`。
   - 成功下载并解压 `mahjong_cnn_outputs.zip` 至 `vision_training/outputs/`，并按运行模式核对末尾生命周期日志：
     - **模式 A（自动申请）**：日志末尾出现 `Releasing Colab runtime: ...`。
     - **模式 B（`--existing-runtime` / `--runtime-name` 复用）**：日志末尾出现 `Keeping externally managed Colab runtime alive: <name> (release via vision_training/colab_runtime_manager.py release <name>)`（确认未误释放外部托管实例）。
2. **产物与指标汇报**：
   - 检查 `vision_training/outputs/` 包含：`tile_cnn.onnx`、`board_detector.onnx`、`tile_locator.onnx`（按 `--stage`）、`labels.json`、`training_summary.json`、`training_curves.png`、`sample_annotated_detector.png`、`sample_annotated_locator.png` 及 `.pt` 权重。
   - 读取 `vision_training/outputs/training_summary.json`，向用户汇报：总样本数与 train/val 划分、单牌分类器最佳 `val_acc` / `val_loss`、检测器最佳 `val_loss`（`hm`/`box`/`cls`）、定位器最佳 `val_loss`（`hm`/`box`）、ONNX 数值误差、总耗时与实际使用的加速设备/后端（`device` / `device_backend`）。
3. **本地 OpenCV DNN 冒烟推理验证**（无需 PyTorch）：
   ```bash
   .venv/bin/python vision_training/infer_screenshot.py \
     --image "test_data/测试图_12.png" \
     --mode locator \
     --locator-model vision_training/outputs/tile_locator.onnx \
     --tile-model vision_training/outputs/tile_cnn.onnx \
     --out <scratch_dir>/smoke_locator_vis.png
   ```
   - 确认退出码 `0` 且输出有效 PNG，验证后清理临时图片（如训练了 `detector`，也可用 `--mode detector --detector-model vision_training/outputs/board_detector.onnx` 冒烟验证）。

---

## 步骤 6：收尾检查与本地提交

1. **按运行模式核查 Colab 运行时状态**：
   - **模式 A（自动申请）**：运行 `.venv/bin/python vision_training/colab_runtime_manager.py list`（或 Colab MCP `list_runtimes`）核实无残留运行时，且日志已确认 `Releasing Colab runtime: ...`。
   - **模式 B（`--existing-runtime` / 外部托管常驻实例）**：**严禁未经用户确认擅自释放外部托管实例**；在最终汇报中明确告知该实例仍保持存活，并给出可直接执行的释放命令提醒用户避免算力配额泄漏：
     ```bash
     .venv/bin/python vision_training/colab_runtime_manager.py release <runtimes/<id>>
     # 或释放当前账号下全部活跃实例：
     .venv/bin/python vision_training/colab_runtime_manager.py release --all
     ```
2. **检查 `git status -s` 保持干净**：
   - 确认无临时运行时 JSON（`--out-file` 产物）、日志或凭据文件遗留在仓库目录中。
   - 若本次为纯训练且未新增自定义配置或代码改动，无需提交。
   - 若本次新建了受跟踪的自定义配置文件（`vision_training/configs/<custom_name>.json`）或修改了代码，按根目录 `AGENTS.md` 跑完相关单元测试后执行本地 `git add` + `git commit`（**严禁 `git push`**，严禁提交 `data_set/*`、`build/`、`outputs/`、`debug_output/`）。
