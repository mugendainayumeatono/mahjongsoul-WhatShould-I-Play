---
name: mahjong-test-data-fix-loop
description: >-
  Project-specific closed-loop workflow for recognizing unannotated Mahjong Soul
  screenshots in test_data/ into formatted *_result.txt ground-truth files,
  running test/run_integration_tests.py to diff production output against ground truth,
  and applying generalizable CV fixes to mahjongsoul_advisor.py with regression
  tests. Use when new screenshots are added to test_data/ or when asked to
  benchmark, diff, and fix Mahjong recognition accuracy on test_data/.
---

# 雀魂 `test_data` 视觉标注与集成测试闭环修复流程

适用于本仓库（`mahjongsoul_advisor.py` / `test/run_integration_tests.py` / `test/test_mahjongsoul_advisor.py`）新增或回归验证 `test_data/` 截图时的标准端到端流程。

## 步骤 1：增量筛选待标注图片（只处理缺失 `*_result.txt` 的图）

1. 扫描 `test_data/` 下全部支持扩展名的图片（`.png`、`.jpg`、`.jpeg`、`.bmp`、`.webp`，按文件名排序）。
2. 检查每张图片 `<stem>.<ext>` 是否已存在同目录的 `test_data/<stem>_result.txt`：
   - **已有 `*_result.txt`**：**跳过大模型识别**，直接复用现有真值文件（除非用户明确点名要求重新识别某张图）。
   - **缺失 `*_result.txt`**：加入待识别清单，进入步骤 2。
3. 若全部图片均已有对应 `*_result.txt`，直接跳到步骤 3。

## 步骤 2：无污染多模态视觉识别并生成 `test_data/<stem>_result.txt`

> 仅对步骤 1 筛选出的缺失真值图片执行本步骤。

1. **严格防污染**：
   - 严禁读取 `debug_output/` 下任何文件、严禁读取 `test/test_mahjongsoul_advisor.py` 中的 `EXPECTED_TEST_DATA`、严禁调用 `mahjongsoul_advisor.py` 获取参考答案。
   - 只能基于 `test_data/` 原始图片像素进行独立视觉识别。
2. **局部高清裁切与旋正**（临时图仅保存到会话 `scratch/` 目录，**禁止写入仓库目录**；中文路径统一使用 `np.fromfile` + `cv2.imdecode` 与 `cv2.imencode` + `Path.write_bytes`）：
   - 裁切并 2x–4x（歧义小牌可 6x–8x）放大：整张牌桌、自家手牌+摸牌间距、四家牌河、四家副露区。
   - 牌河旋正方向与出牌时间顺序：
     - `自家(下)`：0°（从上到下各行，行内从左到右）
     - `下家(右)`：顺时针旋转 90°（旋正后按行从左到右）
     - `对家(上)`：旋转 180°（旋正后按行从左到右）
     - `上家(左)`：逆时针旋转 90°（旋正后按行从左到右）
     - 横置立直牌保留在原出牌序号位置，必要时单独旋正放大辨认。
   - 副露需同时核对**原方向图**（区分横置 `鸣X`、叠放 `加杠`、并排 4 张 `明杠`、盖牌 `暗杠`）与**旋正放大图**（辨认牌面与赤五）。鸣牌顺序按最早鸣牌在前（靠角端优先：自家右→左、下家上→下、对家左→右、上家下→上）。
3. **严格按 `debug_output/*_result.txt` 前 15 行格式写入 UTF-8（无 BOM、LF 换行）**：

```text
画面来源: 本地图像文件 (<repo_root>\test_data\<filename>)
--- 手牌识别结果 ---
日麻牌理记法 (MPSZ): <hand_mpsz>
--- 牌河识别结果 ---
自家(下) (<n> 张): <river_mpsz_ordered or (空)>
下家(右) (<n> 张): <river_mpsz_ordered or (空)>
对家(上) (<n> 张): <river_mpsz_ordered or (空)>
上家(左) (<n> 张): <river_mpsz_ordered or (空)>
--- 副露识别结果 ---
自家(下) (<k> 组): <space-separated melds or (无)>
下家(右) (<k> 组): <space-separated melds or (无)>
对家(上) (<k> 组): <space-separated melds or (无)>
上家(左) (<k> 组): <space-separated melds or (无)>
--- 牌河+副露汇总 ---
牌河+副露 (MPSZ): <combined_sorted_mpsz or (空)>
```

   - **格式与排序细则**（不要伪造 `识别耗时` 与 `调试标注图已保存至` 两行）：
     - 字牌编码：`1z`=东 `2z`=南 `3z`=西 `4z`=北 `5z`=白 `6z`=发 `7z`=中；赤五：`0m`/`0p`/`0s`。
     - 排序键：花色 `m -> p -> s -> z`，点数 `1, 2, 3, 4, 0, 5, 6, 7, 8, 9`（赤五 `0` 排在普通 `5` 之前）。
     - 手牌：右侧存在独立摸牌间距时写为 `<sorted_closed> + <drawn>`，否则仅写 `<sorted_hand>`。
     - 牌河：按实际出牌时间顺序拼接（相邻同花色合并数字，**不重排**）。
     - 副露：`吃[mpsz](鸣X)`、`碰[mpsz](鸣X)`、`明杠[mpsz](鸣X)`、`加杠[mpsz](鸣X)`、`暗杠[mpsz]`。
4. **程序化合法性自检 + 二次视觉复核**：
   - 脚本核验：恰好 15 行、`(<n> 张)` 与 `(<k> 组)` 计数精确、`牌河+副露 (MPSZ)` 由四家牌河与副露牌精确合并排序得出。
   - 日麻规则核验：任意牌面总数 ≤ 4（`0x` 与 `5x` 合并计）、每花色赤五 ≤ 1、自家手牌数 + 3×自家副露组数 ∈ {13, 14}，有可见 `余XX` 牌山数字时核对 136 张牌守恒。

## 步骤 3：执行集成测试并与模型真值逐行比对

1. 使用项目虚拟环境运行集成测试：
   ```powershell
   .venv\Scripts\python.exe test/run_integration_tests.py
   ```
2. 脚本逐张对比 `debug_output/<stem>_result.txt`（前 15 行）与 `test_data/<stem>_result.txt`（全部 15 行），列出每一处差异（手牌、摸牌切分、四家牌河张数/顺序、四家副露类型/鸣牌、汇总 MPSZ）。
3. 结合 `debug_output/<stem>_*_debug.png`（具体路径见对应 `debug_output/<stem>_result.txt` 末尾）视觉查看框位、四边形拟合与标签，区分属于哪一类根因：
   - 牌桌/罗盘定位畸变（如立直棒干扰、窗口边界裁切）
   - 手牌/牌河/立直牌/副露切分误差（如宝牌暗带截断、多行牌河偏移、透视 ROI 偏差）
   - 单张牌面分类器误差（如高光/暗带、赤五判定、相似花色/数字混淆）
   - 若同时发现 `test_data/<stem>_result.txt` 疑似存在笔误，须回到高清原图裁切二次核实后再决定改代码还是修正真值。

## 步骤 4：通用 CV 算法修复与同步回归测试

1. **通用性铁律（严禁过拟合）**：
   - 仅在 `mahjongsoul_advisor.py` 中进行基于归一化几何/光度特征的通用算法修复。
   - **禁止**任何按文件名、图片哈希、单图固定像素坐标或查表硬编码的作弊手段。
2. **同步更新 `test/test_mahjongsoul_advisor.py`**：
   - 若 `EXPECTED_TEST_DATA` 中发现历史真值错误，同步修正。
   - 将新增或更新的 `test_data/*_result.txt` 纳入回归测试断言（包括逐行比对与相关专项单测），防止后续回退。

## 步骤 5：全量验收与本地提交

1. 重跑集成测试并验证全部图片前 15 行与 `test_data/*_result.txt` **100% 字符级一致**，同时抽查或逐张目视核对新生成的 `debug_output/*_debug.png`，确认识别框真实对齐牌面且单张识别耗时无异常恶化：
   ```powershell
   .venv\Scripts\python.exe test/run_integration_tests.py
   ```
2. 重跑完整单元测试并确认全量通过：
   ```powershell
   .venv\Scripts\python.exe -m unittest -v test/test_mahjongsoul_advisor.py
   ```
3. 按根目录 `AGENTS.md` 执行本地 Git 提交：
   - 仅暂存代码、测试、配置及 `test_data/` 下的图片与 `*_result.txt`；**严禁提交** `debug_output/`、`__pycache__/`、`.venv/`。
   - 执行 `git add` 与 `git commit`；**严禁执行 `git push`**。
