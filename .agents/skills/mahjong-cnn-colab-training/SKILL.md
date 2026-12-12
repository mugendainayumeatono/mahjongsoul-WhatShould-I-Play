---
name: mahjong-cnn-colab-training
description: >-
  Project-specific operational runbook for training Mahjong Soul CNN models
  (MahjongTileCNN, MahjongDetectorCNN & MahjongLocatorCNN) via
  vision_training/start_training.py and managing Google Colab compute runtimes
  (persistent singleton daemon pre-allocation, official active-kernel
  keep-alive, long-term periodic training keep-alive via
  long-keepalive/cancel-long-keepalive, training status inspection via
  list/get, reusing via --existing-runtime, releasing, and full cleanup via
  exit) via vision_training/colab_runtime_manager.py on Google Colab REST API
  using separated code (mahjong_cnn_bundle.zip) and Google Drive dataset
  (data_set.zip via --drive-mount-method gdrive / rclone). Use when the user
  asks to train or retrain the vision CNN models, acquire/keep-alive/list/
  inspect/release/exit Colab GPU/TPU runtimes, train on a pre-allocated Colab
  runtime, create a custom training config, update the Drive dataset archive,
  or verify Colab training logs and exported ONNX outputs.
---

# 雀魂 CNN 模型 Colab 端到端训练操作手册

适用于本仓库 `vision_training/` 下从零训练 `MahjongTileCNN`（38 类单牌分类器）、`MahjongDetectorCNN`（37 类 CenterNet-FPN 全盘检测器）与 `MahjongLocatorCNN`（无类别 CenterNet-FPN 麻将牌定位器）的标准端到端云端训练流程。

## 核心架构约定（必守）

1. **代码与数据集严格分离及各模型数据源约定**：
   - `mahjong_cnn_bundle.zip` 仅含训练代码与配置（~1 MB，不含 `mahjongsoul_advisor.py`、`infer_screenshot.py`、示例截图及任何数据集图片）。
   - `data_set.zip` 独立打包整个 `vision_training/data_set/` 目录（统一包含 `tile/<class>/` 38 类单牌切片与 `table/` 真实整桌截图 `*_raw.<ext>` + `*_boxes.txt` 标注文件，跳过 `.gitkeep` 等占位/系统冗余文件），本项目实际托管于 Google Drive `MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip`（rclone：`gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip`）。
   - **各模型训练数据源与 15% 分层验证集划分**（已彻底移除旧版合成牌桌生成器与旋转文件名后缀剥离分组逻辑）：
     - `tile`（`MahjongTileCNN`）：`<data_dir>/tile/<class>/`（38 类：37 类 MPSZ + `bad`），15% 按类分层验证划分。
     - `detector`（`MahjongDetectorCNN`）：`<data_dir>/table/`（真实整桌截图 `*_raw.<ext>` + `*_boxes.txt`，同时使用边界框位置与 37 类牌面标签，支持空桌 0-box 负样本帧），15% 分层验证划分（空/非空帧与多标签牌种联合分层）。
     - `locator`（`MahjongLocatorCNN`）：`<data_dir>/table/`（真实整桌截图 `*_raw.<ext>` + `*_boxes.txt`，**仅使用边界框位置，忽略牌面标签**，支持空桌 0-box 负样本帧），15% 分层验证划分。
   - **`train_cnn.py --data-dir` 约定**：默认值为 `data_set`（指向数据集根目录，**不要**传 `data_set/tile`）；`train_cnn.py` 内部按所选 `--stage` 严格拆解 `<data_dir>/tile/` 与 `<data_dir>/table/`（仅校验当前阶段所需子目录，无平铺回退）。
   - **严禁向 Google Drive 逐个上传大量散装 PNG 切片**（Google Drive 创建小文件限速约 2–4 个/秒）；数据集同步必须以单个 `data_set.zip` 形式进行。
2. **`--drive-mount-method` 默认值 vs 本项目正式训练强制传参（重要，严禁混淆）**：
   - **CLI 默认行为**：当 `start_training.py` 省略 `--drive-mount-method` 时，CLI 默认值为 **`none`**——本地会打包 `mahjong_cnn_bundle.zip` 与 `data_set.zip` 并直接通过 Jupyter Contents API 上传至 Colab，不挂载 Google Drive。
   - **正式训练走 Google Drive `gdrive` 模式（底层仍由 `rclone` 驱动）**：Google Drive 无头挂载选项已从旧名 `rclone` 重命名为 **`--drive-mount-method gdrive`**（底层仍使用 `rclone.conf`、`rclone mount`、`rclone copyto`）。在**非 `--package-only`** 模式下使用 `--drive-mount-method gdrive` / `drive_mount` 或 `--target local` 时，`start_training.py` **不会**在本地打包或上传 `data_set.zip`，仅上传代码包（~1 MB）与临时 `rclone.conf`，由云端直接从 Google Drive 拉取 `data_set.zip` 并解压训练。
   - **严格 Drive 路径校验（无自动探测）与代码默认路径 vs 本项目实际路径**：
     - 云端数据集导入已移除旧版 `WORK_DIR` Priority 1 检查，也**不再**自动探测其他 Drive 路径或回退散装目录；只严格校验 `--drive-data-dir` 指向的 `.zip`（或 `<dir>/data_set.zip`），缺失或为空立即抛出 `FileNotFoundError`。
     - **代码默认值**（未显式传参时）：
       - `--drive-data-dir`：`MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip`
       - `--drive-project-dir`：`/content/drive/MyDrive/mahjongsoul-WhatShould-I-Play`
     - **本项目实际 Google Drive 路径位于 `AI/` 子目录下**：
       - 实际数据集包：`MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip`（rclone：`gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip`）
       - 实际项目目录：`/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play`
     - **因此本项目正式 Colab 训练不可依赖代码默认值，每条正式训练命令都必须显式传入**：
       ```bash
       --drive-mount-method gdrive \
       --drive-data-dir MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip \
       --drive-project-dir /content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play
       ```
3. **Colab 上传前强制清理（防复用实例脏数据残留）**：
   - 每次 Colab REST API 训练启动时，`start_training.py` 会先创建远程 Jupyter 会话，并在**上传任何文件之前**执行预清理脚本，清空 `/content` 下除已挂载 Google Drive（`drive` 及其他活跃挂载点）之外的全部残留文件与目录（含历史 `mahjong_cnn_work/`、`mahjong_cnn_outputs.zip`、`data_set.zip`、`rclone.conf` 等，无需按模式维护白名单），再上传本次新鲜输入文件，保证在 `--existing-runtime` 复用实例上零脏数据残留（手动浏览器 Notebook `colab_train_cnn.ipynb` 亦在首个代码 Cell 执行同等上传前清理）。
4. **仓库与凭证卫生**：
   - 严禁提交 `vision_training/data_set/*`、`vision_training/build/`、`vision_training/outputs/`、`rclone.conf`、`debug_output/`，以及临时生成的训练参数 JSON（`.gitignore` 已默认忽略 `vision_training/configs/` 下除预设模板外的其他 `.json`）、运行时 JSON（如 `--out-file` 产物）或 OAuth Token 文件；所有临时配置 JSON、运行时描述文件与训练日志均应写入会话 `<scratch_dir>/`；严禁执行 `git push`。

---

## 步骤 1：事先确认训练参数、自定义配置、运行时模式与加速卡回退策略（禁止臆测）

`vision_training/start_training.py` 执行训练时强制要求显式指定 `--config`（仅 `--package-only`、`--list-specs`、`--run-remote-tests` 可省略），且训练会消耗 Colab GPU/TPU 算力。**启动前必须向用户逐项确认清楚以下所有未明确事项**：

### 1.1 训练配置选择与自定义配置文件生成

若用户未提及训练参数，必须先向用户确认选用哪种方式：
- **GPU 预设模板 `gpu_100epochs.json`**（`vision_training/configs/gpu_100epochs.json`）：GPU 正式 100 轮三阶段训练模板（100 轮单牌 `tile/` + 100 轮检测器 `table/` + 100 轮定位器 `table/`，`batch_size=64`、`detector_batch_size=8`、`locator_batch_size=8`、`lr=0.001`、`seed=42`、`device="cuda"`、`precision="auto"`、`num_workers=2`、`export_onnx=true`）。
- **TPU 预设模板 `tpu_100epochs.json`**（`vision_training/configs/tpu_100epochs.json`）：TPU 正式 100 轮三阶段高吞吐 BF16 训练模板（100 轮单牌 `tile/` + 100 轮检测器 `table/` + 100 轮定位器 `table/`，`batch_size=128`、`detector_batch_size=32`、`locator_batch_size=32`、`lr=0.0014`、`seed=42`、`device="tpu"`、`precision="bf16"`、`num_workers=8`、`export_onnx=true`，充分压榨 128-lane MXU 与多核数据供给）。
- *(注：`vision_training/configs/keepalive_detector_5epochs.json` 专用于 `colab_runtime_manager.py long-keepalive` 周期性保活，基于 `keepalive_data_set/table/` 真实整桌样本，`epochs_detector=5`、`detector_batch_size=4`、`export_onnx=false`，不用于正式模型训练与导出。)*
- **用户单独指定/临时修改 config 参数**：
  1. 先读取 `vision_training/configs/gpu_100epochs.json` 与 `vision_training/configs/tpu_100epochs.json` 作为参考基线，核对所选 `--stage` 必需的全部参数（全局允许且仅允许以下 **12 个配置键**）：
     - **公共必需参数（所有 stage）**：`lr`（`> 0` 浮点数）、`seed`（整数）、`device`（非空字符串，如 `"cuda"` / `"tpu"` / `"auto"`）、`precision`（`"auto"` / `"bf16"` / `"fp16"` / `"fp32"`；不支持的精度组合直接报错退出，绝不静默降级）、`num_workers`（`>= 0` 整数）、`export_onnx`（布尔值）。
     - **单牌分类器必需参数（包含 `tile` 或 `all`）**：`epochs_tile`（`>= 1` 整数）、`batch_size`（`>= 1` 整数）。
     - **全盘检测器必需参数（包含 `detector` 或 `all`）**：`epochs_detector`（`>= 1` 整数）、`detector_batch_size`（`>= 1` 整数）。
     - **麻将牌定位器必需参数（包含 `locator` 或 `all`）**：`epochs_locator`（`>= 1` 整数）、`locator_batch_size`（`>= 1` 整数）。
  2. **逐项检查缺失参数并持续向用户确认**：对照上述必需键，列出用户尚未指定的参数（可附上 `gpu_100epochs.json` / `tpu_100epochs.json` 中的参考值方便决策），**严禁未经确认擅自默默补齐缺省值**；必须继续与用户确认，直到全部必需参数齐备。
  3. **创建临时配置文件并校验完整性（严禁提交到 Git）**：在会话 `<scratch_dir>/` 下新建临时 JSON 配置文件（如 `<scratch_dir>/<custom_name>.json`，绝不覆盖 `gpu_100epochs.json` / `tpu_100epochs.json`，且**严禁将临时训练 JSON 提交到 Git**；`start_training.py` 支持直接传入仓库外路径并自动打包为 `vision_training/configs/_selected_config.json`），将全部确认后的参数写入，并运行 `validate_training_config` 校验通过：
     ```bash
     .venv/bin/python -c "from pathlib import Path; from vision_training.start_training import validate_training_config; print(validate_training_config(Path('<scratch_dir>/<custom_name>.json'), stage='<all|tile|detector|locator|tile,locator>'))"
     ```

### 1.2 其余启动项、运行时生命周期模式与加速卡缺货回退策略（均须事先确认）

1. **训练阶段（`--stage`）**：`all`（默认，依次训练 `tile -> detector -> locator`）、`tile`（仅单牌）、`detector`（仅全盘检测器）、`locator`（仅牌位置定位器）或逗号分隔子集（如 `tile,locator`）。
2. **数据集是否需要重新打包上传 Drive**：
   - 无新切片：直接复用 Drive 现有的 `gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip`（跳过步骤 3）。
   - 本地 `vision_training/data_set/` 有新增或清洗：需先执行步骤 3 生成并更新 Drive 上的 `data_set.zip`。
3. **运行时生命周期模式（Runtime Lifecycle Mode）**：
   - **复用已有预分配实例**（由 `vision_training/colab_runtime_manager.py` 管理）：直接通过 `start_training.py --existing-runtime <runtimes/<id> | <id> | <runtime.json> | auto>` 连接现有实例；训练期间不会新申请算力，结束后也不会自动释放。**启动前必须先用 `colab_runtime_manager.py list` 检查 `TRAINING` 与 `KEEPALIVE` 状态，必要时先执行 `cancel-long-keepalive` 中止保活训练**。
   - **先独立申请并保留常驻实例，再复用训练**（推荐用于 `V5E1` / `V6E1` / `A100` 等稀缺卡需要多次迭代、调参或排障的场景）：先用 `colab_runtime_manager.py acquire` 抢占并交给常驻单例守护进程自动保活（按需可选 `long-keepalive` 启用长效周期性训练保活），再按需多次执行 `start_training.py --existing-runtime ...`，待全部任务完成后经用户确认手动 `release` 或 `exit`。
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

1. 检查 Colab 认证、可用硬件规格与当前活跃运行时（含训练与保活状态）：
   ```bash
   .venv/bin/python vision_training/colab_runtime_manager.py specs
   .venv/bin/python vision_training/colab_runtime_manager.py list
   ```
   - 也可使用 `.venv/bin/python vision_training/start_training.py --list-specs` 查询可用规格。
   - `colab_runtime_manager.py list`（可传 `--state-dir` 指定状态目录，`--json` 输出包含 `is_training`、`training_source`、`training_display`、`keepalive_managed`、`long_keepalive_enabled`）除硬件规格外，还会展示每台实例的 **`TRAINING`**（`yes (keepalive)` / `yes (external)` / `no`）与 **`KEEPALIVE`**（`long` / `basic` / `-`）状态，用于核对是否存在可复用预分配实例、异常残留实例，以及实例当前是否正被保活训练或外部任务占用（若环境同时提供 Colab MCP 工具，也可交叉核对 `list_runtimes`）。
   - 若准备复用某实例执行 `--existing-runtime` 训练，而其 `TRAINING` 为 `yes (keepalive)` 或 `KEEPALIVE` 为 `long`，请严格按**步骤 4 模式 B**先评估并执行 `cancel-long-keepalive`；若 `TRAINING` 为 `yes (external)`，须先向用户预警确认。
2. 检查本地 `rclone` 配置及 Google Drive 数据集归档状态：
   ```bash
   rclone listremotes
   rclone ls gdrive:AI/mahjongsoul-WhatShould-I-Play
   ```
   - 确认 `[gdrive]` 存在，且 `gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip` 已就绪（缺失或需更新时进入步骤 3）。

---

## 步骤 3：（按需）分离打包并更新 Google Drive `data_set.zip`

仅在本地 `vision_training/data_set/` 有新增/清洗切片、或 Google Drive 缺少 `data_set.zip` 时执行：

1. 确认本地 `vision_training/data_set/`（含 `tile/` 类别目录切片与 `table/` 整桌原图及标注文件）内容完整，且 `.gitkeep` 保留。
2. 清理旧的 `vision_training/build/` 后执行 `--package-only`（**仅打包、不训练，且无需传入 `--config` 或其他训练期参数**；若额外传 `--config` 也会同步校验并写入 Notebook 模板）：
   ```bash
   rm -rf vision_training/build
   .venv/bin/python vision_training/start_training.py --package-only
   ```
   - *(说明：不传 `--package-only` 时，使用 `--drive-mount-method gdrive` / `drive_mount` 或 `--target local` 均**不会**在本地打包 `data_set.zip`；只有 Colab 使用默认 `--drive-mount-method none` 时才在训练启动前打包并直传 `data_set.zip`。)*
3. 核验 `vision_training/build/` 产出精确 **3 个文件**：
   - `colab_train_cnn.ipynb`
   - `mahjong_cnn_bundle.zip`（核对 zip 清单确认 **0 张数据集图片**）
   - `data_set.zip`（核对 zip 清单确认完整包含 `tile/` 切片与 `table/` 整桌图片/标注文件，且不含 `.gitkeep`）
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

`vision_training/colab_runtime_manager.py` 用于独立管理 Google Colab GPU/TPU 运行时生命周期（先抢卡保留、常驻守护进程保活、随时查询训练/保活状态、供多次训练复用、按需释放与退出清理）。

- **10 个规范单名子命令（无别名）**：`acquire`、`stop`、`status`、`list`、`get`、`release`、`specs`、`long-keepalive`、`cancel-long-keepalive`、`exit`。
- **共享认证与端点参数**：全部子命令均支持 `--access-token`、`--token-file`、`--quota-project`、`--api-base-url`（默认复用与 `start_training.py` 相同的 ADC / `gcloud` / 环境变量 / MCP 凭据解析链）。
- **持久化单例守护进程（每个 `--state-dir` 仅 1 个，默认 `vision_training/outputs/runtime_manager/`）**：
  - `acquire`（默认后台模式）自动启动或复用同一个单例守护进程；连续或并发申请多个实例均共享同一守护进程。
  - 无论 `acquire` 成功、失败还是被 `stop` 中止，**单例守护进程均持续存活**，并对全部由其托管的实例自动执行 **Colab 官方机制普通保活**：在 `expireTime` 到期前主动调用 `GET /v1beta/runtimes/{id}` 刷新代理 Token，并周期性在专用会话 `_colab_rm_keepalive.ipynb` 上执行纯 Python 轻量心跳（**不导入 `torch` / `torch_xla` / `torch_tpu`，绝不占用 GPU 显存或锁定独占 TPU `/dev/accel0`**）。
  - 安全约束：Google OAuth `access_token` 与 Colab 代理 Token 仅保留在守护进程内存中，绝不写入 `daemon.json`（POSIX 权限 `0600`）、`jobs/*.json`、`--out-file` 或任何日志文件。

### 核心子命令速查

1. **查询可用硬件规格（`specs`）**：
   ```bash
   .venv/bin/python vision_training/colab_runtime_manager.py specs
   .venv/bin/python vision_training/colab_runtime_manager.py specs --json
   ```
2. **申请并托管常驻实例（`acquire`，默认后台单例守护进程）**：
   - 复用与 `start_training.py` 相同的规格选择与缺货/超时等待重试逻辑（默认 `--wait-interval 3`、`--wait-retries 99` 即共 100 次尝试、`--wait-timeout 300`）。
   - **默认行为（后台单例守护进程 + 文件日志）**：向单例守护进程提交抢卡任务，日志写入 `<state-dir>/logs/<job_id>.log`（默认 `vision_training/outputs/runtime_manager/logs/<job_id>.log`，已在 `.gitignore` 中忽略；也可用 `--log-file` 指定路径）。分配成功后自动注册进守护进程托管列表并持续执行官方机制普通保活，直至显式 `release` 或 `exit`。
   - 传入 `--foreground` 可切回前台同步阻塞模式；传入 `--json` 时标准输出仅打印纯 JSON。
   ```bash
   # 默认后台申请（自动启动或复用单例守护进程，多实例抢占共享同一守护进程）
   .venv/bin/python vision_training/colab_runtime_manager.py acquire \
     --accelerator <T4|L4|G4|A100|H100|V5E1|V6E1|NONE|AUTO> \
     [--high-mem] \
     [--runtime-id <id>] \
     [--wait-interval 3] [--wait-retries 99] [--wait-timeout 300] \
     [--log-file <scratch_dir>/acquire.log] \
     [--state-dir <state_dir>] \
     --out-file <scratch_dir>/colab_runtime.json \
     [--json]

   # 查询抢卡任务进度（如 running (2/100)）以及单例守护进程存活/托管实例/长效保活摘要
   .venv/bin/python vision_training/colab_runtime_manager.py status [--running-only] [--state-dir <dir>] [--json]
   .venv/bin/python vision_training/colab_runtime_manager.py status <job_id> [--state-dir <dir>] [--json]

   # 仅取消仍在等待/重试中的后台抢卡任务（不会关闭守护进程，也不会释放已申请实例）
   .venv/bin/python vision_training/colab_runtime_manager.py stop [<job_id>...] [--job-id <job_id>] [--accelerator <TYPE>] [--all] [--stop-timeout 5] [--state-dir <dir>] [--json]
   .venv/bin/python vision_training/colab_runtime_manager.py acquire --stop [--job-id <job_id>] [--accelerator <TYPE>] [--all] [--stop-timeout 5] [--state-dir <dir>] [--json]
   ```
3. **长效周期性训练保活（`long-keepalive` / `cancel-long-keepalive`，支持预位）**：
   - **适用场景**：在官方机制轻量心跳之外，为需要更长周期保持活跃的单台实例定期运行轻量 GPU/TPU 训练负载（**目前仅支持单个实例**，多实例长效保活为后续 TODO）。
   - **预位模式（Pre-arm）**：允许用户在**申请到加速卡实例前**（或 `acquire` 仍在后台缺货重试时）预先启动 `long-keepalive`：省略 `<runtime>` 且当前无活跃实例时会自动进入预位（`armed`）状态（或传入 `--arm` 显式为下一次新申请到的实例预位）。一旦后续 `acquire` 成功申请到加速卡实例并注册进守护进程，长效保活将**自动绑定该实例并开始计时/执行**（默认自申请成功起等待 `--interval` 后启动第 1 轮，传 `--immediate` 则在申请成功后立即启动第 1 轮）；期间单次 `acquire` 失败或被 `stop` 中止不会解除预位，可配合缺货回退继续抢卡，随时可用 `cancel-long-keepalive` 解除预位。
   - **工作机制**：默认先等待 **30 分钟（`--interval 1800`）** 再执行第 1 轮（传 `--immediate` 可立即开始），之后每隔 30 分钟将训练代码 + 与 `data_set/` 格式一致的 Git 跟踪独立轻量数据集 `vision_training/keepalive_data_set/`（含 `tile/` 38 类共 76 张 PNG 与 `table/` 6 帧 `796×597` 真实整桌截图及 `*_boxes.txt` 标注，含 5 帧非空 + 1 帧空桌 0-box 负样本，**不依赖 Google Drive / `rclone`**）+ 补丁后的 `colab_train_cnn.ipynb` 一并打包为 `keepalive_training_package.zip`，上传至隔离目录 `/content/keepalive_work/`，在 `_colab_rm_keepalive_train.ipynb` 上以 `--stage detector --data-dir vision_training/keepalive_data_set` 训练 5 轮全盘位置+牌面检测器 `MahjongDetectorCNN`（配置 `vision_training/configs/keepalive_detector_5epochs.json`：`epochs_detector=5`、`detector_batch_size=4`、`export_onnx=false`），**不回收任何训练产物**并在结束后清理 `/content/keepalive_work/`，持续循环直至手动取消。
   ```bash
   # 开启或预位单实例长效周期性训练保活（省略 <runtime> 时：1 台活跃实例自动选中；0 台活跃实例自动预位等待申请成功；也可显式传 --arm 为下一次新申请实例预位）
   .venv/bin/python vision_training/colab_runtime_manager.py long-keepalive \
     [<runtimes/<id>|<id>|<scratch_dir>/colab_runtime.json>] \
     [--arm] \
     [--interval 1800] \
     [--data-dir vision_training/keepalive_data_set] \
     [--config vision_training/configs/keepalive_detector_5epochs.json] \
     [--immediate] \
     [--state-dir <dir>] \
     [--json]

   # 取消长效保活（含解除预位）并立即中止正在运行的保活训练（中断远端 kernel + 删除 _colab_rm_keepalive_train.ipynb 会话以立刻释放 GPU/TPU；单例守护进程保持运行以维持普通保活）
   .venv/bin/python vision_training/colab_runtime_manager.py cancel-long-keepalive \
     [--wait-timeout 15] [--state-dir <dir>] [--json]
   ```
4. **列出活跃实例与训练/保活状态（`list`）**：
   - 表格新增 **`TRAINING`**（`yes (keepalive)` / `yes (external)` / `no`）与 **`KEEPALIVE`**（`long` / `basic` / `-`）两列；`--json` 附加 `is_training`、`training_source`、`training_display`、`keepalive_managed`、`long_keepalive_enabled` 字段；支持 `--state-dir`。
   ```bash
   # 人类可读表格（含 TRAINING 与 KEEPALIVE 列）
   .venv/bin/python vision_training/colab_runtime_manager.py list [--state-dir <dir>]

   # 按加速器或类型筛选并导出 JSON
   .venv/bin/python vision_training/colab_runtime_manager.py list \
     --accelerator V5E1 --variant TPU [--state-dir <dir>] --json --out-file <scratch_dir>/active_runtimes.json

   # 仅输出规范资源名（每行一个 runtimes/<id>，可直接传给 start_training.py --existing-runtime）
   .venv/bin/python vision_training/colab_runtime_manager.py list --names-only
   ```
5. **查看单个实例详情（`get`）**：
   - 支持完整资源名（`runtimes/<id>`）、裸 ID（`<id>`）或 `acquire`/`list --out-file` 导出的 JSON 文件，同样展示 `is_training` / `training_source` / `keepalive_managed` / `long_keepalive_enabled`（支持 `--state-dir`）：
   ```bash
   .venv/bin/python vision_training/colab_runtime_manager.py get <runtimes/<id>|<id>|<scratch_dir>/colab_runtime.json> [--state-dir <dir>] [--json]
   ```
6. **释放实例（`release`）与退出守护进程并全量清理（`exit`）**：
   ```bash
   # 释放单个或多个实例（同步从守护进程取消托管，但守护进程本身继续运行）
   .venv/bin/python vision_training/colab_runtime_manager.py release <runtimes/<id>|<id>|<scratch_dir>/colab_runtime.json> [...] [--wait-timeout 120] [--state-dir <dir>] [--json]

   # 释放全部（或按 --accelerator / --variant 过滤后的）活跃实例
   .venv/bin/python vision_training/colab_runtime_manager.py release --all [--accelerator <TYPE>] [--variant <GPU|TPU|CPU>] [--wait-timeout 120] [--state-dir <dir>] [--json]

   # 关闭单例守护进程并全量清理：中止全部抢卡与保活训练、关闭守护进程 Jupyter 会话、默认释放全部由守护进程托管的远端 Colab 实例，并删除 <state_dir>/tmp/、daemon.json、daemon.lock
   .venv/bin/python vision_training/colab_runtime_manager.py exit [--keep-runtimes] [--wait-timeout 120] [--stop-timeout 5] [--state-dir <dir>] [--json]
   ```
   - **停止/释放语义区分（必记）**：
     - `stop`（或 `acquire --stop`）：**仅**取消仍在重试中的后台抢卡任务；不关闭守护进程、不取消长效保活、不释放已申请实例。
     - `cancel-long-keepalive`：取消长效周期性训练保活并**立即中止**当前正在进行的保活训练释放 GPU/TPU；单例守护进程保持运行以维持普通保活，实例保持存活。
     - `release`：释放指定（或 `--all` 匹配的）远端实例并通知守护进程取消托管；守护进程本身保持运行（位置参数目标与 `--all` 互斥，`--accelerator` / `--variant` 仅与 `--all` 同用）。
     - `exit`：彻底关闭单例守护进程并清理全部本地临时/IPC/锁文件（`<state_dir>/tmp/`、`daemon.json`、`daemon.lock`），**默认会同时释放全部由守护进程托管的远端 Colab 实例**；仅当显式传入 `--keep-runtimes` 时保留远端实例。
7. **凭证与临时文件卫生（必守）**：
   - `--out-file` 保存的运行时 JSON 文件、以及任何临时 `--token-file` / OAuth 凭证文件，**必须放在会话 `<scratch_dir>/` 或仓库外目录**，严禁写入仓库跟踪路径或提交到 Git。

---

## 步骤 4：启动 Colab REST API 云端训练

根据步骤 1.2 与用户确认的运行时生命周期模式，选择对应启动方式（均使用无缓冲输出并将完整日志同步落盘到会话 `<scratch_dir>/`，禁止落盘到仓库目录）。

> **强制传参提醒**：本项目 Google Drive 数据集与项目目录位于 `AI/` 子目录下，**不可依赖代码默认值**（默认 `--drive-mount-method` 为 `none`；默认 `--drive-data-dir` 为 `MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip`；默认 `--drive-project-dir` 为 `/content/drive/MyDrive/mahjongsoul-WhatShould-I-Play`）。以下全部正式 Colab 训练命令均必须显式带上 `--drive-mount-method gdrive`、`--drive-data-dir MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip` 与 `--drive-project-dir /content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play`。
> （若改为浏览器手动运行 `vision_training/colab_train_cnn.ipynb`，同样需在首个代码 Cell 将 `DRIVE_DATA_DIR` 与 `DRIVE_PROJECT_DIR` 改为上述 `AI/` 路径；该 Cell 会在上传/挂载前自动清空 `/content` 下除 `drive`/挂载点外的残留文件，并在后续数据检视 Cell 扫描真实 `tile/` 与 `table/` 数据集。）

### 模式 A：标准单次自动申请并自动释放（默认）

```bash
set -o pipefail
.venv/bin/python -u vision_training/start_training.py \
  --config vision_training/configs/<config_name>.json \
  --stage <all|tile|detector|locator|tile,locator> \
  --drive-mount-method gdrive \
  --drive-data-dir MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip \
  --drive-project-dir /content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play \
  --accelerator <A100|H100|L4|G4|T4|V5E1|V6E1|NONE|AUTO> \
  2>&1 | tee <scratch_dir>/colab_train.log
```

### 模式 B：复用已有预分配实例（`--existing-runtime` 模式）

#### 复用前强制预检：检查保活训练状态并按需中止（必守）

在复用任何已有预分配实例运行 `start_training.py --existing-runtime ...` 之前，Agent **必须先运行 `colab_runtime_manager.py list`** 确认该实例的 **`TRAINING`** 与 **`KEEPALIVE`** 状态：

```bash
# 1. 先检查目标实例是否正在执行保活训练或启用了长效保活
.venv/bin/python vision_training/colab_runtime_manager.py list
```

- **若 `TRAINING = yes (keepalive)` 或 `KEEPALIVE = long`**：保活训练正在占用（或按 30 分钟周期即将抢占）GPU 显存或独占的 TPU `/dev/accel0` 设备，直接并发启动正式训练会触发显存 OOM 或 TPU 设备冲突。在必要时（尤其是正在运行保活训练或长效保活将在本次正式训练期间触发时），**必须先停止保活训练并再次运行 `list` 确认 `TRAINING = no`**，然后再执行用户要求的 `start_training.py --existing-runtime ...` 命令：
  ```bash
  # 2. 取消长效保活并立即中止当前运行中的保活训练（中断远端 kernel + 删除保活训练会话；普通轻量保活继续维持）
  .venv/bin/python vision_training/colab_runtime_manager.py cancel-long-keepalive

  # 3. 复检 list 确认目标实例已变为 TRAINING = no 后，再启动正式训练
  .venv/bin/python vision_training/colab_runtime_manager.py list
  ```
- **若 `TRAINING = yes (external)`**：检测到该实例上已有其他外部训练/计算会话（如另一个 `mahjong_cnn_training.ipynb`）正在运行。**必须先暂停并向用户明确告警**，由用户确认等待其结束、手动中止或更换实例，严禁盲目强行并发启动。

#### 启动复用训练

确认目标实例空闲（`TRAINING = no`）后，支持通过资源名/裸 ID、JSON 文件或 `auto` 连接由 `colab_runtime_manager.py` 预分配的运行中实例：

```bash
set -o pipefail

# 方式 1：直接传入资源名（runtimes/<id>）或裸 ID（<id>）
.venv/bin/python -u vision_training/start_training.py \
  --config vision_training/configs/<config_name>.json \
  --stage <all|tile|detector|locator|tile,locator> \
  --drive-mount-method gdrive \
  --drive-data-dir MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip \
  --drive-project-dir /content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play \
  --existing-runtime runtimes/<id> \
  2>&1 | tee <scratch_dir>/colab_train.log

# 方式 2：传入 colab_runtime_manager.py acquire/list --out-file 导出的 JSON 文件（支持单对象或单元素数组）
.venv/bin/python -u vision_training/start_training.py \
  --config vision_training/configs/<config_name>.json \
  --stage <all|tile|detector|locator|tile,locator> \
  --drive-mount-method gdrive \
  --drive-data-dir MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip \
  --drive-project-dir /content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play \
  --existing-runtime <scratch_dir>/colab_runtime.json \
  2>&1 | tee <scratch_dir>/colab_train.log

# 方式 3：自动匹配当前唯一活跃实例（未显式传 --accelerator 时不会按默认 T4 过滤；
# 若显式传入非 AUTO 的 --accelerator 则按该型号过滤；0 个或多个匹配时明确报错并列出候选）
.venv/bin/python -u vision_training/start_training.py \
  --config vision_training/configs/<config_name>.json \
  --stage <all|tile|detector|locator|tile,locator> \
  --drive-mount-method gdrive \
  --drive-data-dir MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip \
  --drive-project-dir /content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play \
  --existing-runtime auto \
  2>&1 | tee <scratch_dir>/colab_train.log
```

> **重要生命周期契约（`--existing-runtime` / 向后兼容 `--runtime-name`）**：
> - `--existing-runtime` 与 `--runtime-name` 不可同时传入，且仅支持 `--target colab`。
> - 启用 `--existing-runtime`（或 `--runtime-name`）时，`start_training.py` **绝不新申请实例**，且无论训练成功或失败都**绝不释放/删除该实例**——仅关闭本次临时 Jupyter session，并在日志末尾打印 `Keeping externally managed Colab runtime alive: <name> (release via vision_training/colab_runtime_manager.py release <name>)`。
> - 若启动前执行过 `cancel-long-keepalive`，单例守护进程仍保持运行以提供官方机制普通保活；实例需在不再使用时由用户或经用户确认后执行 `colab_runtime_manager.py release` 或 `colab_runtime_manager.py exit` 显式释放。

### 执行与等待注意事项

1. 后台执行时按配置合理设置 `NotificationTimeoutSeconds`（如短轮次冒烟临时配置设 `180`、100 轮 `gpu_100epochs.json` / `tpu_100epochs.json` 设 `600`），**禁止轮询**，等待系统唤醒。
2. **资源缺货/分配超时处理**：`start_training.py`（模式 A）与 `colab_runtime_manager.py acquire` 均内置加速卡等待重试（默认 `--wait-interval 3` 秒、`--wait-retries 99` 次即共 100 次尝试；传 `--wait-retries 0` 可关闭）。若耗尽重试后仍报 `CreateAssignment: generic::resource_exhausted` 或 `context deadline exceeded`，先通过 `colab_runtime_manager.py list` 核实无残留运行时，再严格按步骤 1.2 中与用户事先约定的回退策略执行。

---

## 步骤 5：训练日志、指标与产物验收

训练退出码为 `0` 后逐项核验：

1. **日志关键节点核对**：
   - 本地明确跳过 `data_set.zip` 打包（`Skipped data_set.zip packaging (not needed for --target colab, --drive-mount-method gdrive).`）。
   - 远端先建立会话并执行上传前清理（`Running pre-upload cleanup on Colab runtime...` / `Pre-upload cleanup ...`，清空 `/content` 下除 `drive`/挂载点外的残留数据），随后仅上传 `mahjong_cnn_bundle.zip` 与 `rclone.conf`，并跳过本地 `data_set.zip` 上传（`Skipping local data_set.zip upload (dataset will be loaded from mounted Google Drive via 'gdrive').`）。
   - 远端成功安装并挂载 `[rclone] Mounted gdrive: at /content/drive/MyDrive`（或复用已挂载点）。
   - 远端严格按 `--drive-data-dir` 通过 `rclone copyto` 拉取 `gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip` 并解压，随后 `train_cnn.py` 按所选阶段扫描 `tile/`（单牌切片数与 15% train/val 划分）和/或 `table/`（非空帧、空帧、标注框数与 15% train/val 划分）。
   - PyTorch CUDA 或 TPU（`torch_tpu` / `torch_xla`）可用，各阶段训练无 `NaN`/异常中断，ONNX vs PyTorch 数值一致性最大误差均 `< 1e-3`。
   - 成功下载并解压 `mahjong_cnn_outputs.zip` 至 `vision_training/outputs/`，并按运行模式核对末尾生命周期日志：
     - **模式 A（自动申请）**：日志末尾出现 `Releasing Colab runtime: ...`。
     - **模式 B（`--existing-runtime` / `--runtime-name` 复用）**：日志末尾出现 `Keeping externally managed Colab runtime alive: <name> (release via vision_training/colab_runtime_manager.py release <name>)`（确认未误释放外部托管实例）。
2. **产物与指标汇报**：
   - 检查 `vision_training/outputs/` 包含：`tile_cnn.onnx`、`board_detector.onnx`、`tile_locator.onnx`（按 `--stage`）、`labels.json`、`training_summary.json`、`training_curves.png` 及 `.pt` 权重（Colab 云端仅做训练，不执行样本图推理，样本图推理统一在下一步于本机通过 `infer_screenshot.py` 独立执行）。
   - 读取 `vision_training/outputs/training_summary.json`，向用户汇报：`tile` / `table` 数据集统计与 15% train/val 划分（`dataset_summary`、`table_dataset_summary`、`split_counts`）、单牌分类器最佳 `val_acc` / `val_loss`、检测器最佳 `val_loss`（`hm`/`box`/`cls`）、定位器最佳 `val_loss`（`hm`/`box`）、ONNX 数值误差、总耗时与实际使用的加速设备/后端（`device` / `device_backend`）。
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
   - **模式 B（`--existing-runtime` / 外部托管常驻实例）**：**严禁未经用户确认擅自对外部托管实例执行 `release` 或 `exit`**（默认 `exit` 会释放全部由守护进程托管的远端实例并关闭守护进程）；在最终汇报中明确告知该实例仍保持存活（以及当前保活状态），并给出可直接执行的释放/退出命令提醒用户避免算力配额泄漏：
     ```bash
     # 释放指定实例（守护进程保持运行）：
     .venv/bin/python vision_training/colab_runtime_manager.py release <runtimes/<id>>
     # 或释放当前账号下全部活跃实例：
     .venv/bin/python vision_training/colab_runtime_manager.py release --all
     # 或关闭单例守护进程并默认释放全部托管远端实例（同时清理本地 tmp/daemon.json/daemon.lock）：
     .venv/bin/python vision_training/colab_runtime_manager.py exit
     # 若仅需关闭本地守护进程但保留远端实例，追加 --keep-runtimes：
     .venv/bin/python vision_training/colab_runtime_manager.py exit --keep-runtimes
     ```
2. **检查 `git status -s` 保持干净**：
   - 确认无临时训练参数 JSON、临时运行时 JSON（`--out-file` 产物）、日志或凭据文件遗留在仓库目录中。
   - 若本次为纯训练（即使使用了临时自定义参数 JSON）且未修改代码或报告，无需提交。
   - 若本次修改了代码、测试、训练报告或更新了预设模板（`gpu_100epochs.json` / `tpu_100epochs.json`），按根目录 `AGENTS.md` 跑完相关单元测试后执行本地 `git add` + `git commit`（**严禁 `git push`**，严禁提交临时训练 JSON、`data_set/*`、`build/`、`outputs/`、`debug_output/`）。
