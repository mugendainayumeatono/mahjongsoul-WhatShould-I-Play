# 项目 Agent 工作规范

## Git 自动提交规则（必守）

- 每次完成代码或配置修改并运行测试验证通过后，**自动执行本地 `git add` 与 `git commit`**（使用清晰、简洁的提交信息概括本次改动）。
- **严禁执行 `git push`**：只做本地提交，不要推送到远程仓库（除非用户明确要求推送）。
- **提交范围控制**：正常暂存并提交代码、测试、配置（含 `.agents/`）以及 `test_data/` 下的测试素材图片和 `*_result.txt` 真值文件；**不要提交** `debug_output/` 下的生成截图与调试标注图、`__pycache__/` 缓存目录以及 `.venv/`。

## 项目结构与开发测试约定

- **主程序模块**：`mahjongsoul_advisor.py`（支持 Windows Graphics Capture (WGC) 零入侵窗口捕获、显示缓冲区 `--screen` 截屏、本地图片 `--image` 分析，涵盖下部手牌、第 14 张动态摸牌、四家牌河、四家副露 MPSZ 识别与向听/何切建议）。
- **自动化与集成测试**：`test/test_mahjongsoul_advisor.py`（单元与回归测试）及 `test/run_integration_tests.py`（遍历 `test_data/` 图片并输出到 `debug_output/`）；`test_data/<stem>_result.txt` 为大模型独立视觉校验生成的基准真值，新增图片时仅对缺少对应 `*_result.txt` 的图片执行大模型识别。
- **严禁过拟合测试集**：修复 `mahjongsoul_advisor.py` 识别误差时必须采用通用几何/光度/分类算法改进，严禁按文件名、图像哈希或单图硬编码凑测试通过。
- **修改后必测**：每次改动代码后使用项目虚拟环境运行以下测试命令确认全部通过再提交：
  ```powershell
  .venv\Scripts\python.exe -m unittest -v test/test_mahjongsoul_advisor.py
  .venv\Scripts\python.exe test/run_integration_tests.py
  ```
- **中文路径图像读写**：读取与写入含中文文件名（如 `test_data/上家副漏.png`、`test_data/自家副露_明杆.png`）时，统一使用 `np.fromfile` + `cv2.imdecode` 与 `cv2.imencode` + `Path.write_bytes`，不要直接使用 `cv2.imread` / `cv2.imwrite`。
