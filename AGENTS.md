# 项目 Agent 工作规范

## Git 自动提交规则（必守）

- 每次完成代码或配置修改并运行测试验证通过后，**自动执行本地 `git add` 与 `git commit`**（使用清晰、简洁的提交信息概括本次改动）。
- **严禁执行 `git push`**：只做本地提交，不要推送到远程仓库（除非用户明确要求推送）。
- **提交范围控制**：正常暂存并提交代码、测试、配置以及 `test_data/` 下的测试素材图片；**不要提交** `debug_output/` 下的生成截图与调试标注图、`__pycache__/` 缓存目录以及 `.venv/`。

## 项目结构与开发测试约定

- **主识别模块**：`recognize_mahjong.py`（支持窗口句柄截图、显示缓冲区 `--screen` 截屏、本地图片 `--image` 分析，涵盖下部手牌、第 14 张动态摸牌与四家牌河 MPSZ 识别）。
- **自动化测试**：`test_recognize_mahjong.py`，从 `test_data/` 目录读取测试素材图片（如 `吃碰.png`、`明杆.png`），截取结果与调试标注图默认保存到 `debug_output/` 目录。
- **修改后必测**：每次改动代码后运行以下测试命令确认全部通过再提交：
  ```powershell
  python -m unittest -v test_recognize_mahjong.py
  ```
- **中文路径图像读写**：读取与写入含中文文件名（如 `test_data/吃碰.png`、`test_data/明杆.png`）时，统一使用 `np.fromfile` + `cv2.imdecode` 与 `cv2.imencode` + `Path.write_bytes`，不要直接使用 `cv2.imread` / `cv2.imwrite`。
