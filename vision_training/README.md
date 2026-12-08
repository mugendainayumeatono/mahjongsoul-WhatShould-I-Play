# 视觉识别训练工作区 (`vision_training`)

本目录用于收集与管理雀魂麻将单张牌面图像切片数据集，服务于后续轻量级 **CNN 牌面分类器（Lightweight CNN Tile Classifier）** 的训练、验证与迭代。

---

## 目录结构

```text
vision_training/
├── README.md                     # 本说明文档
├── deduplicate_dataset.py        # 训练切片视觉相似度去重与清洗工具
├── test/                         # vision_training 单元与流水线测试目录
│   ├── test_cnn_pipeline.py      # CNN 训练与 ONNX 推理流水线测试套件
│   ├── test_deduplicate_dataset.py # deduplicate_dataset.py 单元与 CLI 测试套件
│   └── test_start_training.py    # start_training.py 离线单测套件
└── data_set/                     # 训练数据集根目录（通过 .gitkeep 保留目录结构）
    └── <mpsz_code>/              # 按标准日麻 MPSZ 单牌标签分目录存放
        └── *.png                 # 透视校正后的正立 BGR 单牌切片
```

### 37 种标准日麻 MPSZ 单牌标签

`vision_training/data_set/<mpsz_code>/*.png` 完整覆盖日本麻将全部 **37 种**单牌类别：

| 花色 / 类别 | MPSZ 标签 | 说明 |
|---|---|---|
| 万子 (`m`) | `1m`–`9m`, `0m` | 一万至九万；`0m` 为赤五万 |
| 筒子 (`p`) | `1p`–`9p`, `0p` | 一筒至九筒；`0p` 为赤五筒 |
| 索子 (`s`) | `1s`–`9s`, `0s` | 一索至九索；`0s` 为赤五索 |
| 字牌 (`z`) | `1z`–`7z` | 依次对应 东(`1z`)、南(`2z`)、西(`3z`)、北(`4z`)、白(`5z`)、发(`6z`)、中(`7z`) |

---

## 切片覆盖范围与命名规范

使用 `--save-tiles` 时，`mahjongsoul_advisor.py` 会将当前帧识别到的可见牌面按类别导出至 `<tile_dataset_dir>/<mpsz_code>/`。所有导出的图像均为**正立方向的 BGR PNG 切片**，且文件命名采用防覆盖机制（若目标文件名已存在，自动追加 `_1`、`_2` 等后缀）。

文件命名格式：

```text
<safe_tag>_<YYYYMMDD_HHMMSS_mmm>_<seq:04d>_<region_tag>.png
```

各区域 `region_tag` 规范如下：

- **自家下部手牌（Hand tiles）**
  - `hand_XX`：手牌区已理牌张（`XX` 为两位序号 `00`、`01`...）
  - `hand_drawn_XX`：右侧独立摸牌张（如第 14 张摸牌）
  - 均为下部手牌区的正立 BGR 切片。
- **四家牌河（River tiles）**
  - `river_<seat>_r<row>_<idx>[_riichi]`
  - `<seat>` 为座位标识（`self` / `right` / `opposite` / `left`），`r<row>` 为牌河行号，`<idx>` 为该行内两位序号。
  - 覆盖全部四家牌河，且均经过透视校正为正立 BGR 切片；横置立直牌（带 `_riichi` 后缀）会自动旋转摆正后保存。
- **四家副露（Meld tiles）**
  - `meld_<seat>_g<grp>_<type>_<idx>[_called|_kakan]`
  - `<seat>` 为座位标识，`g<grp>` 为该家第几组副露（两位序号），`<type>` 为副露类型，`<idx>` 为组内两位序号。
  - 覆盖全部四家副露，且均经过透视校正为正立 BGR 切片；横置鸣牌（`_called`）与加杠叠加牌（`_kakan`）均会自动旋转摆正后保存。
  - **暗杠牌背跳过规则**：暗杠中盖下的牌背（`is_face_down=True`）会刻意跳过不导出，仅导出亮出的牌面。

---

## 使用示例

### 1. 从本地截图导出训练切片到默认目录

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --image "test_data/测试图_12.png" --save-tiles
```

默认输出至 `vision_training/data_set/<mpsz_code>/`。

### 2. 指定自定义输出目录

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --image "test_data/测试图_12.png" --save-tiles --tile-dataset-dir "vision_training/custom_dataset"
```

### 3. 实时对局监视并自动去重采集

在 `--watch` 模式下，仅当识别到的手牌、四家牌河或四家副露状态发生变化时才会保存新一轮切片，避免连续相同画面产生重复样本：

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --watch --interval 0.5 --save-tiles
```

若使用全屏读屏捕获：

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --screen --watch --interval 0.5 --save-tiles
```

### 4. 按区域筛选导出（仅导出指定区域）

可配合 `--no-hand`、`--no-rivers`、`--no-melds` 只采集特定区域切片，例如仅采集四家牌河与副露：

```powershell
.venv\Scripts\python.exe mahjongsoul_advisor.py --image "test_data/下家&对家副露.png" --no-hand --save-tiles
```

---

## 数据去重与清洗 (`deduplicate_dataset.py`)

对局持续采集（尤其是 `--watch`）会生成大量高度重复的静止牌面样本。`vision_training/deduplicate_dataset.py` 用于在训练前对牌面切片目录进行**高精度、可交互确认**的视觉去重与清洗，完整支持中文路径，按文件名确定性顺序去重（不偏向高分辨率，兼顾清晰与模糊/低分辨率训练样本）。

### 视觉相似度评分（`0`–`1000`）

工具将任意两张切片统一归一化至 `24×36`（2:3 麻将牌标准宽高比）后计算 **`0`–`1000`** 连续视觉相似度分数：

- **`1000`**：完全相同的图像（像素与结构完全一致）。
- **`0`**：完全不相似的极端对照图像（例如全黑 vs 全白、棋盘格 vs 反色棋盘格）。
- **加权公式**：`0.6 × 12-patch 灰度结构相似度 (SSIM) + 0.4 × 归一化 RGB 像素 RMSE 保真度`，再线性映射至 `[0, 1000]`。
  - **12 分区灰度 SSIM（60%）**：将灰度图划分为 `4×3`（每块 `9×8` 像素）共 12 个局部区域计算结构相似度，对牌面轮廓、数字/花纹细节及局部伪影高度敏感。
  - **归一化 RGB RMSE 保真度（40%）**：保留光照强度、宝牌暖色/粉红流光以及立直暗化等颜色与亮度差异，避免把具有训练价值的光照变化样本误删。

### 为什么默认推荐阈值 `960`

默认相似度阈值为 **`960`**（`-t 960`），这是针对轻量级 CNN 牌面分类器训练集、在 **17,321** 张实机切片样本上标定得到的推荐值：

- **剔除冗余静止帧**：同一局连续帧中同位置、同光照的静止重复样本相似度通常落在 **`980`–`1000`**；阈值 `960` 可过滤约 **91.5%** 的高冗余重复切片，大幅减少过拟合与磁盘/训练开销。
- **保留样本多样性**：来自不同采集区域（手牌 / 牌河 / 副露）、不同座位透视、不同明暗光照、宝牌流光或立直暗化状态的同牌样本相似度通常落在 **`875`–`940`**，在 `960` 阈值下会完整保留，兼顾分类器泛化能力。
- 需要更保守去重时可调高阈值（如 `-t 985`，`1000` 表示仅删除字节或缩放后完全一致的图像）；需要更激进压缩时可适当降低阈值。

### 目录作用域：默认非递归 vs `-r` / `--recursive`

- **默认（非递归模式）**：仅扫描目标目录**直接包含**的图片文件，跳过子目录（若目标目录只有子目录而无直接图片，会提示跳过子目录数量并建议使用 `-r`）。适合直接对单个类别文件夹（如 `vision_training/data_set/1m`）去重。
- **递归模式（`-r` / `--recursive`）**：递归遍历目标目录及其全部子目录，但**严格在每个子目录内部独立去重**——不同类别目录（如 `5z/` 与其他类别目录，或不同子目录）之间的图片绝不会互相比较或误删。适合一次性清洗整个 `vision_training/data_set/`。

### 安全交互流程

1. **先统计，后确认**：工具始终先扫描并输出每个目录及总计的保留数、拟删除冗余文件数与不可读文件数；若存在损坏或不可读图片，会记录提示但**绝不会标记删除**。
2. **默认拒绝删除（`[y/N]`）**：发现待删除文件时，会明确提示将删除的文件数量与保留数量，并要求输入 `y` 或 `yes` 才真正执行删除；直接回车、`n`、`Ctrl+C` 或 EOF 均安全取消。
3. **只读预览与明细查看**：支持 `--dry-run` 仅预览结果而不提示/删除任何文件，支持 `-v` / `--verbose` 列出每张被判定为重复的文件、匹配到的保留锚点及对应相似度分数。

### 常用命令示例

```powershell
# 1. 预览整个数据集（递归各 MPSZ 子目录独立去重，不执行删除）
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py -r --dry-run

# 2. 交互式清洗整个数据集（默认目录 vision_training/data_set，默认阈值 960）
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py -r

# 3. 仅清洗单个类别目录（默认非递归）并输出详细匹配明细
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py --dir "vision_training/data_set/5z" -v --dry-run

# 4. 使用位置参数指定目录，并自定义更高阈值（仅剔除极近重复样本）
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py "vision_training/data_set" -r -t 985 --dry-run
```

### 图像左转 90 度并保存为新文件（`--rotate-left`）

若需将横置或方向有误的样本另存为正立方向的新副本，可向 `deduplicate_dataset.py` 传入 `--rotate-left`：

- **无损逆时针旋转 90°（不覆盖原图）**：将目标图片左转 90 度（逆时针 90°）并保存为新文件（默认命名为 `<原文件名>_rot90l.<扩展名>`；若目标已存在则自动追加 `_1`、`_2` 等序号，原图保持不变），完整兼容中文路径、灰度图与带透明通道图像（BGRA）。
- **只旋转、不去重**：启用 `--rotate-left` 时仅执行旋转扫描与生成新文件，**绝不执行相似度去重或删除任何文件**。
- **单文件与目录作用域**：支持直接指定单个图片文件或目录；指定目录时**默认非递归**（仅处理当前目录直接包含的图片），配合 `-r` / `--recursive` 可递归处理全部子目录。
- **预览与交互确认**：支持 `--dry-run` 只读预览待生成新图数量、`-v` / `--verbose` 列出每组 `原文件名 -> 新文件名` 映射明细，且实际生成新文件前会要求 `[y/N]` 明确确认（`y`/`yes` 才执行）。

```powershell
# 1. 将单张图片左转 90 度并保存为新文件（需交互确认，原图保持不变）
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py "vision_training/data_set/1m/sample.png" --rotate-left

# 2. 预览单个目录待生成左转新图及「原文件名 -> 新文件名」明细（默认非递归，不生成或修改文件）
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py --dir "vision_training/data_set/1m" --rotate-left -v --dry-run

# 3. 递归将目标目录及全部子目录下的图片左转 90 度并保存为新文件
.venv\Scripts\python.exe vision_training\deduplicate_dataset.py "vision_training/data_set" -r --rotate-left
```

---

## 从零训练 CNN 视觉识别与全盘检测流水线

本项目提供一套**完全从零初始化（Zero Pretrained Weights / 无任何预训练底模）**的轻量级 CNN 训练与推理流水线，支持在 Google Colab GPU 上一键训练，并在本地 Windows 仅依赖 OpenCV (`cv2.dnn.readNetFromONNX`) 完成推理，无需在本地安装 PyTorch。

### 1. 模型架构（全部从零初始化）

- **38 类单牌分类器 (`MahjongTileCNN`, `vision_training/cnn/models.py`)**
  - 输入：保持宽高比 letterbox 至 `64×64` RGB，归一化 `(x / 255.0 - 0.5) / 0.5`。
  - 主干：纯卷积残差式下采样特征塔（`3 -> 32 -> 48(s=2) -> 64 -> 128(s=2) -> 256(s=2) -> 384(s=2)`）+ 固定 `AvgPool2d(4)` + `Dropout` + `Linear(384, 38)`，全部采用 Kaiming Normal 从零初始化。
  - 类别：37 种标准日麻 MPSZ 单牌（`0m–9m`、`0p–9p`、`0s–9s`、`1z–7z`）+ 1 类 **`bad`** 难负样本（非牌面区域/背景/UI 误切干扰）。
  - 训练策略：按 `base_group`（如 `foo.png` 与 `foo_rot90l.png` 同组）做分层分组切分（`stratified_group_split`），结合逆平方根类别加权、Label Smoothing (`0.05`) 与多角度/宝牌流光/立直暗化/Cutout 数据增强。
- **37 类 CenterNet FPN 全盘检测器 (`MahjongDetectorCNN`, `vision_training/cnn/models.py`)**
  - 输入：letterbox 至 `640×640` RGB。
  - 结构：4 阶段从零初始化残差编码器（`C2..C5`）+ FPN（`96` 通道，最近邻上采样至步长 `stride=4` 的 `160×160` 特征图 `P2`）+ 三个检测头：`hm_head`（1 通道中心点热力图）、`box_head`（4 通道中心偏移与宽高对数回归）、`cls_head`（37 通道 MPSZ 分类）。
  - 合成训练棋盘（`vision_training/cnn/synthetic_board.py`）：动态拼装多尺度手牌、四家牌河（含横置立直牌与摸切暗化）、副露、宝牌指示带、散落多尺度牌（`20–76px`）及 `bad` 难负样本干扰块（无正框监督）。
- **无类别全盘麻将牌定位器 (`MahjongLocatorCNN`, `vision_training/cnn/models.py`)**
  - 输入：letterbox 至 `640×640` RGB。
  - 结构：与 `MahjongDetectorCNN` 同规格的 4 阶段从零初始化残差骨干（`base_channels=32`）+ FPN（`fpn_channels=96`，步长 `stride=4` 的 `160×160` 特征图 `P2`），但**仅保留两个定位头**：`hm_head`（1 通道牌中心点热力图）与 `box_head`（4 通道中心偏移与宽高对数回归），**不含牌面分类头（`cls_head`）**；损失函数为 FP32 静态形状 CenterNet Focal + 掩码 Smooth-L1（`MahjongLocatorLoss`），专注检测全盘所有麻将牌位置，随后由 `MahjongTileCNN` 识别牌面。
- **OpenCV DNN 兼容 ONNX 导出**：训练脚本导出 `opset_version=13` 的 `tile_cnn.onnx`、`board_detector.onnx` 与 `tile_locator.onnx`（避免 `AdaptiveAvgPool2d` 与动态算子），并自动校验 `cv2.dnn.readNetFromONNX` 与 PyTorch 数值一致性（误差 `< 1e-3`）。

### 2. 一键打包与 Colab REST API 自动化训练 (`start_training.py`)

`vision_training/start_training.py` 默认通过 **Google Colaboratory REST API**（`https://colaboratory.googleapis.com/v1beta`）与运行时代理（Jupyter Contents / WebSocket Channels）实现全自动端到端云端训练：自动申请 Colab GPU 运行时、上传训练压缩包、流式执行训练（默认直接训练；传入 `--run-remote-tests` 时则仅在远端执行 `vision_training/test/test_cnn_pipeline.py` 单元测试后直接退出，不开始训练）、下载并安全解压 `vision_training/outputs/`，并在结束或异常时自动销毁运行时（无需本地安装额外第三方依赖，亦无需打开浏览器）。

#### 2.1 首次认证准备（`colaboratory` OAuth2 Scope）

推荐通过 `gcloud` 配置带 `https://www.googleapis.com/auth/colaboratory` 权限的 Application Default Credentials（ADC）：

```bash
gcloud services enable colaboratory.googleapis.com
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

也可直接通过 `--access-token`、`--token-file <json>` 或环境变量 `COLAB_ACCESS_TOKEN` 传入 OAuth2 Token；若已配置本地 ADC 或系统 Colab MCP（如 `~/.gemini/config/mcp_config.json` 中的 `x-goog-user-project` 与 ADC `quota_project_id`），`start_training.py` 会自动读取并附带 `X-Goog-User-Project` 配额项目头（亦可用 `--quota-project` 或 `COLAB_QUOTA_PROJECT` 显式覆盖）。

#### 2.2 常用启动命令

```bash
# 1. 查询当前账号可用的 Colab 硬件规格（/v1beta/runtimespecs）
python vision_training/start_training.py --list-specs

# 2. 通过 Colab REST API 一键训练（必须通过 --config 指定训练参数配置文件，无默认值）
python vision_training/start_training.py --config vision_training/configs/full.json
python vision_training/start_training.py --config vision_training/configs/smoke.json

# 3. 指定加速器型号 / 大内存规格（直接对应 --list-specs 中的 accelerator 名称：GPU 为 L4 / T4 / G4 / A100，TPU 为 V5E1 / V6E1，CPU 为 NONE，自动选择为 AUTO）
python vision_training/start_training.py --config vision_training/configs/full.json --accelerator L4 --high-mem
python vision_training/start_training.py --config vision_training/configs/full.json --accelerator V5E1 --drive-mount-method rclone
python vision_training/start_training.py --config vision_training/configs/full.json --accelerator V6E1 --drive-mount-method rclone
python vision_training/start_training.py --config vision_training/configs/full.json --accelerator AUTO --drive-mount-method rclone

# 3.1 加速卡不可用或分配超时时自动等待重试（默认每 30 秒重试 1 次、最多重试 50 次；--wait-retries 0 可关闭重试）
python vision_training/start_training.py --config vision_training/configs/full.json --accelerator V6E1 --drive-mount-method rclone --wait-interval 30 --wait-retries 50

# 4. 指定训练单个或多个模型阶段（支持 tile / detector / locator / all 或逗号子集如 tile,locator），或仅在远端执行单测后退出
python vision_training/start_training.py --config vision_training/configs/full.json --stage tile
python vision_training/start_training.py --config vision_training/configs/full.json --stage detector
python vision_training/start_training.py --config vision_training/configs/full.json --stage locator
python vision_training/start_training.py --config vision_training/configs/full.json --stage tile,locator
python vision_training/start_training.py --run-remote-tests

# 5. 复用已有运行时或训练后保留运行时（--runtime-name / --keep-runtime）
python vision_training/start_training.py --config vision_training/configs/full.json --keep-runtime
python vision_training/start_training.py --config vision_training/configs/full.json --runtime-name runtimes/<id>

# 6. 仅构建分离后的代码包、数据集包与配置后的 Notebook（共 3 个产物，不调用远程 API）
python vision_training/start_training.py --config vision_training/configs/smoke.json --package-only

# 7. 通过 rclone 挂载 Google Drive 读取远端 data_set.zip（或 AI/data_set 目录）训练（无头 REST API 推荐；仅上传代码包与 rclone.conf，不上传本地 data_set.zip）
python vision_training/start_training.py --config vision_training/configs/full.json --drive-mount-method rclone --rclone-remote gdrive --drive-data-dir /content/drive/MyDrive/AI/data_set

# 8. 本地或直接脚本训练（需当前 Python 环境已安装 PyTorch；支持 --device auto / cuda / tpu / xla / cpu）
python vision_training/start_training.py --target local --config vision_training/configs/smoke.json --output-dir vision_training/outputs
python vision_training/train_cnn.py --config vision_training/configs/full.json --epochs-tile 80 --lr 0.0005
python vision_training/train_cnn.py --config vision_training/configs/full.json --device tpu
```

> **TPU 支持说明**：
> - Colab 当前经 `--list-specs` 实测返回的 TPU 规格名（均统一通过 `--accelerator` 指定）为 **`V5E1`**（`SHAPE_STANDARD`，单芯片 16 GB HBM）与 **`V6E1`**（`SHAPE_STANDARD`，单芯片 32 GB HBM）。
> - 训练脚本与远端启动器同时兼容 **TorchTPU（`torch_tpu`，原生 `torch.device("tpu")`）** 与 **PyTorch/XLA（`torch_xla`，`xla` 设备）** 双后端，自动启用 **`bfloat16`** 混合精度（不使用 FP16 `GradScaler`），且 TPU 上 `DataLoader` 多进程自动使用 `spawn` 上下文与静态形状损失函数以避免图重编译和 `fork` 死锁。

#### 2.2.1 训练参数配置文件（`vision_training/configs/`）

`train_cnn.py` 已移除全部训练超参数内置默认值，改为通过 JSON 配置文件 + 命令行覆盖的方式提供参数，**缺少任意必需训练参数将直接报错退出**；`--stage` 支持 `tile`、`detector`、`locator`、`all`（依次训练全部 3 个模型：`tile -> detector -> locator`）以及逗号分隔子集（如 `tile,locator`，自动去重并按规范顺序执行）：

- `vision_training/configs/smoke.json`：冒烟验证配置（单牌 5 epoch、检测器 3 epoch、定位器 3 epoch × 64 合成图/轮、验证 16 图、`batch_size=64`、`detector_batch_size=8`、`locator_batch_size=8`、`lr=0.001`、`seed=42`、`device="auto"`、`num_workers=0`、`export_onnx=true`）。
- `vision_training/configs/full.json`：完整训练配置（单牌 60 epoch、检测器 40 epoch、定位器 40 epoch × 400 合成图/轮、验证 60 图、`batch_size=64`、`detector_batch_size=8`、`locator_batch_size=8`、`lr=0.001`、`seed=42`、`device="auto"`、`num_workers=2`、`export_onnx=true`）。
- **优先级**：`train_cnn.py` 的命令行参数（如 `--epochs-tile`、`--epochs-detector`、`--epochs-locator`、`--locator-batch-size`、`--lr`、`--no-onnx` / `--export-onnx` 等）会覆盖 `--config` JSON 中的同名配置项；`start_training.py` 与 `train_cnn.py` 复用 `vision_training/cnn/constants.py` 的同一套纯 Python 校验逻辑，先在本地校验配置文件完整性再透传给远端或本地 `train_cnn.py`（支持传入自定义外部 JSON 路径）。

打包及下载产物路径（代码与数据集分离打包，均已加入 `.gitignore`）：
- `vision_training/build/mahjong_cnn_bundle.zip`：**仅包含代码、配置与示例截图**（`mahjongsoul_advisor.py`、`vision_training/cnn/*.py`、`vision_training/configs/*.json` 及外部选中配置、`train_cnn.py`、`infer_screenshot.py`、`test/test_cnn_pipeline.py`、`sample_screenshots/sample_game.png`），**不含任何 `data_set/` 图像**（约 ~1 MB）。
- `vision_training/build/data_set.zip`：**独立数据集压缩包**，按 `<class>/<img.png>` 存放 `data_dir` 下的类别切片图像（若本地 `data_dir` 含 0 张图像，仍会生成合法的空 `data_set.zip` 并输出提示日志，确保 `--package-only` 始终产出完整的 3 个文件）。远端与 Notebook 解压器均具备 Zip-Slip 路径穿越校验，且同时兼容 `<class>/<img.png>`、`data_set/<class>/<img.png>` 与 `vision_training/data_set/<class>/<img.png>` 三种目录布局。
- `vision_training/build/colab_train_cnn.ipynb`：按 `--config` / `--stage` / `--drive-mount-method` 写入配置的备用手动 Notebook。
- `vision_training/build/mahjong_cnn_outputs.zip` 与解压后的 `vision_training/outputs/`（含 `tile_cnn.onnx`、`board_detector.onnx`、`tile_locator.onnx`、`labels.json`、`training_summary.json`、`training_curves.png` 等）。

#### 2.3 Google Drive 挂载方式选择（`drive.mount()` vs `rclone`）与 `rclone` 配置说明

`start_training.py` 与 `colab_train_cnn.ipynb` 均支持通过参数切换 Google Drive 的挂载方式，并将代码上传与数据集来源解耦，以便适配**网页端 Colab** 与**无头 REST API / CLI 自动化训练**两种环境：

| 挂载参数值 | 实现方式与上传行为 | 适用场景 | 前置要求 |
|---|---|---|---|
| `none` | 不挂载 Drive（`start_training.py` 默认）；本地 `data_set/` 非空时分别上传 `mahjong_cnn_bundle.zip` 与 `data_set.zip` 至 `/content/` | 本地 `vision_training/data_set/` 已有切片，无需挂载 Drive | 本地 `data_set/` 非空 |
| `drive_mount` | 调用 `google.colab.drive.mount("/content/drive")`（`colab_train_cnn.ipynb` 默认）；REST 上传时**仅上传 `mahjong_cnn_bundle.zip`**，跳过本地 `data_set.zip` | **浏览器打开 Colab 网页端** 手动运行 Notebook | 需在浏览器前端弹出窗口中点选同意授权；无头 REST API 下会报 `ValueError: mount failed` |
| `rclone` | Colab 内安装并通过 `rclone mount` 挂载到 `/content/drive/MyDrive`；REST 启动器**仅上传 `mahjong_cnn_bundle.zip` 与 `rclone.conf`**，**不上传本地 `data_set.zip`**（即使本地 `data_set/` 非空） | **无头 REST API (`start_training.py`)** 与 **网页端 Colab** 通用 | 本地提前准备包含 Google Drive remote 的 `rclone.conf`，且 Drive 上存有 `data_set.zip` 或解压目录 |

##### A. 切换参数说明

1. **命令行启动器 (`start_training.py`)**：
   - `--drive-mount-method {none,drive_mount,rclone}`：显式指定挂载方式（传入 `drive_mount` 或 `rclone` 即可切换对应挂载代码；不传时 REST API 默认 `none`，`--package-only` 导出的 Notebook 保留 `drive_mount`）。
   - `--rclone-remote <name>`：`rclone.conf` 中的 Google Drive remote 名称（默认 `gdrive`）。
   - `--rclone-config <path>`：本地 `rclone.conf` 路径（默认依次查找 `$RCLONE_CONFIG`、`~/.config/rclone/rclone.conf`、`%APPDATA%\rclone\rclone.conf`、`~/.rclone.conf`）。
   - `--drive-data-dir <path>`：挂载后 Drive 中数据集目录或 `.zip` 路径（默认 `/content/drive/MyDrive/AI/data_set`，也支持传相对路径如 `AI/data_set`）。远端脚本按以下优先级准备 `WORK_DIR/vision_training/data_set`：
     1. 复用已存在的 `WORK_DIR/vision_training/data_set`；
     2. 解压本地 `/content/data_set.zip`（`none` 模式上传）；
     3. 优先检测 Drive 上的 `data_set.zip` 候选路径（`<DRIVE_PROJECT_DIR>/data_set.zip` → `<DRIVE_DATA_DIR>`（若为 `.zip` 文件）→ `<DRIVE_DATA_DIR>.zip` → `<DRIVE_DATA_DIR>/data_set.zip`），在 `rclone` 模式下通过 `rclone copyto` 高速拉取至 `/content/data_set.zip` 后安全解压；
     4. 回退同步未打包的 Drive 目录（`<DRIVE_DATA_DIR>`、`<DRIVE_PROJECT_DIR>/data_set`，`rclone` 模式用 `rclone copy`，否则 `shutil.copytree`）。
   - `--drive-project-dir <path>`：挂载后 Drive 中项目目录（默认 `/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play`）。

2. **Notebook 模板 (`colab_train_cnn.ipynb` Cell 2)**：
   - `DRIVE_MOUNT_METHOD = "drive_mount"`：可改为 `"drive_mount"`、`"rclone"` 或 `"none"`。
   - `RCLONE_REMOTE = "gdrive"`：`rclone` remote 名称。
   - `RCLONE_CONFIG_PATH = "/content/rclone.conf"`：Colab 中的 `rclone.conf` 路径（若不存在，网页端会弹出上传框）。
   - `DRIVE_DATA_DIR = "/content/drive/MyDrive/AI/data_set"`：Drive 数据集路径（支持目录或 `.zip`）。
   - `BUNDLE_NAME = "mahjong_cnn_bundle.zip"` / `DATASET_ZIP_NAME = "data_set.zip"`：分离后的代码包与数据集压缩包文件名。

##### B. 使用 `rclone` 挂载需要配置什么（完整步骤）

1. **安装 `rclone`（仅本地生成配置时需要；Colab 远端由脚本自动安装）**：
   - Linux：`curl -fsSL https://rclone.org/install.sh | sudo bash`（或 `sudo apt-get install -y rclone`）
   - Windows：`winget install Rclone.Rclone`
   - macOS：`brew install rclone`

2. **创建 Google Drive Remote（生成 `rclone.conf`）**：
   - 运行 `rclone config`，按提示依次选择：
     - `n` (New remote) → `name> gdrive`（须与 `--rclone-remote` / `RCLONE_REMOTE` 一致）
     - `Storage>` 选择 **`drive`**（Google Drive）
     - `client_id>` / `client_secret>`：建议填入自己在 Google Cloud Console 创建的桌面端 OAuth 凭据以提高 API 限额与稳定性（留空则使用 rclone 默认公共凭据）
     - `scope>`：选择 **`1` (`drive`)**（仅需读取数据集时选 `2` `drive.readonly` 即可；若还需 `colab_train_cnn.ipynb` 写回输出到 Drive 则选 `1`）
     - `service_account_file>`：留空（使用个人 Google 账号 OAuth 即可访问 `MyDrive`）
   - **如果当前操作的是无头 Linux 服务器（无本地浏览器）**：
     - 在 `Edit advanced config?` 选 `n`，在 `Use web browser to automatically authenticate rclone with remote?` 选 **`n`**。
     - 在**有浏览器的个人电脑**安装 `rclone` 后执行 `rclone authorize "drive"`（若配置了自定义 `client_id` 则加上对应参数），浏览器登录 Google 账号同意授权后，将终端输出的 `{"access_token":...}` JSON 完整粘贴回服务器上的 `config_token>` 提示。
   - 完成后可执行以下命令验证配置是否生效：
     ```bash
     rclone lsd gdrive:AI
     ```

3. **确认配置文件内容与位置**：
   - 配置文件默认位于 `~/.config/rclone/rclone.conf`（Windows 为 `%APPDATA%\rclone\rclone.conf`），其中应包含类似如下段落：
     ```ini
     [gdrive]
     type = drive
     scope = drive
     token = {"access_token":"...","token_type":"Bearer","refresh_token":"...","expiry":"..."}
     team_drive =
     ```
   - **安全提示**：`rclone.conf` 含 Google Drive 长期 `refresh_token`，**切勿提交到 Git**（仓库 `.gitignore` 已忽略 `rclone.conf` 与 `*.rclone.conf`）。通过 `start_training.py --drive-mount-method rclone` 运行时，脚本仅会将配置上传至本次临时 Colab 运行时并在训练结束后自动清理。

4. **准备 Google Drive 数据集并启动训练**：
   - 推荐直接上传由 `--package-only` 生成的 `data_set.zip` 至 Google Drive 的 `AI/mahjongsoul-WhatShould-I-Play/data_set.zip`（单文件高速 `rclone copyto` 拉取并解压，比散文件同步快得多）；亦兼容未打包目录 `AI/data_set/`（含 37 类 MPSZ 子目录及 `bad/`）。
   - 执行一键云端训练（每次仅上传约 ~1 MB 的 `mahjong_cnn_bundle.zip` 与 `rclone.conf`，无需重复上传数据集）：
     ```bash
     python vision_training/start_training.py \
       --config vision_training/configs/full.json \
       --drive-mount-method rclone \
       --rclone-remote gdrive \
       --rclone-config ~/.config/rclone/rclone.conf \
       --drive-data-dir /content/drive/MyDrive/AI/data_set
     ```

### 3. 可选：手动网页端 Google Colab 训练流程 (`colab_train_cnn.ipynb`)

1. 在 Colab 中打开 `colab_train_cnn.ipynb`（通过本地上传或 Google Drive `/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play`），并将运行时切换为 **GPU（`T4` / `L4` / `G4` / `A100`）** 或 **TPU（`V5E1` / `V6E1`）**。
2. 按顺序运行 Cell 2 – Cell 6：
   - **Cell 2**：配置 `TRAIN_CONFIG`（如 `"vision_training/configs/full.json"` 或 `"vision_training/configs/smoke.json"`） / `STAGE`（`"all"`、`"tile"`、`"detector"`、`"locator"` 或逗号子集如 `"tile,locator"`） / `DRIVE_MOUNT_METHOD`（`"drive_mount"` 或 `"rclone"`）等参数、检查 GPU (`torch.cuda.is_available()`) 或 TPU（自动探测/按需安装 `torch_tpu` / `torch_xla[tpu]`）、安装 `onnx`。
   - **Cell 3**：按 `DRIVE_MOUNT_METHOD` 挂载 Google Drive（支持 `drive.mount()` 与 `rclone`），三路自动加载纯代码包 `mahjong_cnn_bundle.zip`（`/content/` → `{DRIVE_PROJECT_DIR}/mahjong_cnn_bundle.zip` → `files.upload()`）并安全解压至 `/content/mahjong_cnn_work/`；随后按优先级加载数据集至 `vision_training/data_set/`：本地 `/content/data_set.zip` → Drive `data_set.zip`（`{DRIVE_PROJECT_DIR}/data_set.zip`、`{DRIVE_DATA_DIR}` 若为 `.zip`、`{DRIVE_DATA_DIR}.zip`、`{DRIVE_DATA_DIR}/data_set.zip`，`rclone` 模式自动使用 `rclone copyto` 高速拉取并校验 Zip-Slip 解压）→ 未打包 Drive 目录回退 → 网页端手动上传 `data_set.zip`。
   - **Cell 4**：运行 `vision_training/test/test_cnn_pipeline.py` 全量单元与 ONNX 一致性测试，并可视化 1 张合成训练棋盘预览。
   - **Cell 5**：实时流式执行 `vision_training/train_cnn.py` 完成训练与 ONNX 导出。
   - **Cell 6**：内联展示 `training_curves.png` 与示例截图检测图（含 `sample_annotated_detector.png`、`sample_annotated_locator.png`、`sample_annotated_hybrid.png`），打包 `mahjong_cnn_outputs.zip` 同步到 Google Drive 并触发浏览器下载。
3. 将下载或同步得到的 `vision_training/outputs/`（含 `tile_cnn.onnx`、`board_detector.onnx`、`tile_locator.onnx`、`labels.json` 等，目录已加入 `.gitignore`）解压至本地 `vision_training/outputs/`。

### 4. 本地 ONNX 推理与接入主程序 (`infer_screenshot.py` / `mahjongsoul_advisor.py`)

本地 `.venv` 无需安装 PyTorch，直接使用 OpenCV DNN 运行推理：

```powershell
# 1. 使用全盘检测器 + 单牌精修分类器识别截图并输出标注图
.venv\Scripts\python.exe vision_training\infer_screenshot.py `
  --image "test_data/测试图_12.png" `
  --mode detector `
  --detector-model "vision_training/outputs/board_detector.onnx" `
  --tile-model "vision_training/outputs/tile_cnn.onnx" `
  --out "debug_output/cnn_detector_vis.png"

# 2. 混合模式：沿用主程序几何定位，使用 CNN 替代传统分类器识别牌面
.venv\Scripts\python.exe vision_training\infer_screenshot.py `
  --image "test_data/测试图_12.png" `
  --mode hybrid `
  --tile-model "vision_training/outputs/tile_cnn.onnx"

# 3. 两阶段定位器 + 单牌分类器推理（通过 infer_screenshot.py 或主程序 advisor）
.venv\Scripts\python.exe vision_training\infer_screenshot.py `
  --image "test_data/测试图_12.png" `
  --mode locator `
  --locator-model "vision_training/outputs/tile_locator.onnx" `
  --tile-model "vision_training/outputs/tile_cnn.onnx" `
  --out "debug_output/cnn_locator_vis.png"

# 4. 在主程序 advisor 中启用 CNN 单牌分类器（支持 --image 与 --watch；叠加 --locator-model 启用两阶段 CNN 定位与牌面识别）
.venv\Scripts\python.exe mahjongsoul_advisor.py --image "test_data/测试图_12.png" --cnn-model "vision_training/outputs/tile_cnn.onnx"
.venv\Scripts\python.exe mahjongsoul_advisor.py --image "test_data/测试图_12.png" --locator-model "vision_training/outputs/tile_locator.onnx" --cnn-model "vision_training/outputs/tile_cnn.onnx"
```

### 5. 数据集扩充与精度提升建议

- **优先补齐稀缺牌类**：当前数据集中部分类别样本数较少（如 `8m` 仅 16 张、`6m` 约 22 张、`0m` / `0p` / `5m` 各约 30 张），建议针对这些类别在实战或牌谱截图中多采集不同座位、光照与立直/宝牌状态切片。
- **持续扩充 `bad` 难负样本**：收集非牌面切块（桌面纹理、角色立绘、分数盘、边框高光、空槽位等）放入 `vision_training/data_set/bad/`，可显著降低全盘检测器误检与分类器假阳性。
- **去重保留多样性**：采集后使用 `.venv\Scripts\python.exe vision_training\deduplicate_dataset.py -r` 清理静止重复帧，保留不同视角、明暗与宝牌流光变化。
- **可选真实截图框标注**：若遇到特殊桌布主题、特效遮挡或非标准分辨率导致合成棋盘与实机存在域差，可补充少量真实截图的边界框标注用于微调检测器。
