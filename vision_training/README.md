# 视觉识别训练工作区 (`vision_training`)

本目录用于收集与管理雀魂麻将单张牌面图像切片数据集，服务于后续轻量级 **CNN 牌面分类器（Lightweight CNN Tile Classifier）** 的训练、验证与迭代。

---

## 目录结构

```text
vision_training/
├── README.md                     # 本说明文档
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
