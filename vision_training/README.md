# 视觉识别训练工作区 (`vision_training`)

本目录用于收集与管理雀魂麻将单张牌面图像切片数据集，服务于后续轻量级 **CNN 牌面分类器（Lightweight CNN Tile Classifier）** 的训练、验证与迭代。

---

## 目录结构

```text
vision_training/
├── README.md                     # 本说明文档
├── deduplicate_dataset.py        # 训练切片视觉相似度去重与清洗工具
├── test_deduplicate_dataset.py   # deduplicate_dataset.py 单元与 CLI 测试套件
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
