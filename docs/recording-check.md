# 把一段示范交给训练同学

让采集者先发两样东西，录制时的策略名和数据集里的 `meta/info.json`。几 KB 的文件就能看出采集帧率、哪些相机被写入，以及每列记录了哪个关节。

## 打开示例

下载 [RecordingCheck.html](https://github.com/YifanLiu-AI/slai-manipulation/raw/refs/heads/main/RecordingCheck.html) 到电脑，双击用浏览器打开。页面内置以下两份合成示例，各有 2 段、360 帧、1 个任务。里面只有字段定义和计数，没有视频或逐帧动作。

| 采集策略 | 命令行参数 | 关节状态的排列 |
|---|---|---|
| [ur5e_wrist_8dof_collection](../configs/strategies/ur5e_wrist_8dof_collection.yaml) | [wrist](../examples/recordings/wrist/meta/info.json) | 先是 6 个机械臂关节，再是腕部 FE 和 RU |
| [ur5e_wujihand_26dof_collection](../configs/strategies/ur5e_wujihand_26dof_collection.yaml) | [wuji](../examples/recordings/wuji/meta/info.json) | 6 个机械臂关节，20 个手部关节，最后两列约定补零 |

选择「双轴腕部」，点「错位示例」。在「关节与动作」中展开列名。索引从 0 开始，所以 `names[6]` 指第 7 列。把 FE 和 RU 调反后，向量仍然是 8 维，红色的两行会指出具体差异。

切换到 `action` 后，前 6 列是末端的目标线速度和角速度，后面是手腕或手指的目标位置。选择 `observation.tcp_pose` 可以查看末端位置和旋转矩阵的前两列。

## 换成自己的记录

1. 按采集时的策略选择设备，点「选择 info.json」或拖入文件。一次只加载一个 JSON。
2. 在同一份文件上切换设备，可以检查是否选错策略。加载失败时，红色提示下方保留上一次的结果。
3. 点「导出检查结果」保存 JSON。检查器在本机读取文件，导出报告省略文件名，差异里可能包含自定义字段名。分享前先查看内容。
4. 点「清除文件」返回标准示例。切换到任一示例也会清除页面中的本地数据。

遇到不一致，先保留原文件和采集配置，查明数值到底来自哪个通道。单独改列名无法修复已经错位的数据。

| 提示 | 如何定位 |
|---|---|
| `fps` 期望 30，实际 15 | 对照采集设置，确认手上的是原始记录还是训练时降采样的副本 |
| `features.observation.images.d405_rgb` 缺失 | 回查腕部相机映射和录制日志，再到 `videos/` 核对视频 |
| `features.observation.state.names[6]` | 对照设备的第 7 个通道和采集代码，确认 FE、RU 名字及数值的顺序 |
| 缺少 `features` | 选择数据集的 `meta/info.json`。请勿选择 `robot_teleoperation_contract.json`、单段任务记录或导出的报告 |

## 在脚本中使用

在仓库根目录使用 Node.js 22 或更新版本。命令只用 Node 内置模块，可以直接在离线机器上运行。

```bash
node tools/recording-check/cli.mjs wrist examples/recordings/wrist
node tools/recording-check/cli.mjs wuji examples/recordings/wuji/meta/info.json --json
```

输入可以是数据集根目录或单个文件。第二条命令的结果如下。

```json
{
  "profile": "wuji",
  "ok": true,
  "episodes": 2,
  "frames": 360,
  "fps": 30,
  "issues": []
}
```

用 `node tools/recording-check/cli.mjs wrist --demo --json` 复现网页的 4 处差异。每条差异都有字段路径 `field`、期望值 `expected`、实际值 `observed` 和建议 `suggestion`。网页导出另有 `source` 标记，`synthetic` 表示内置示例，`local` 表示手动选择的文件。

| 退出码 | 意义 | 下一步 |
|---:|---|---|
| 0 | 元数据符合所选采集布局 | 验收整套记录 |
| 1 | 有差异，或运行了 `--demo` | 查看标准输出的差异清单 |
| 2 | 路径、参数或 JSON 无效 | 从标准错误读取说明，核对输入后重试 |

## 报告覆盖哪些内容

- 数据版本 `v3.0`、机器人类型和采集帧率须符合所选写入器。
- `total_episodes`、`total_frames` 和 `total_tasks` 须为正整数，帧数至少与段数相同。数量无需等于示例。
- 对照所有 `features` 的键、类型、形状和列名顺序。自定义新增字段也会列为差异。五个标准索引与时间字段允许 `names` 为空或省略。
- 三路相机应声明 RGB 视频、形状 `[480, 640, 3]`，顺序为高、宽、通道，`info.is_depth_map` 应为 `false`。页面的相机到模型输入映射来自仓库配置，实际机位需要看原视频。

真正交给训练前，还要核对任务标签、逐帧数值和视频内容。启动[采集环境](operations.md)，在项目根目录将 `DATASET` 换成完整数据集目录名。

```bash
slai-evaluate dataset data/lerobot/DATASET
```

[评测入口](../src/slai_mi/apps/evaluate.py) 按 `meta/robot_teleoperation_contract.json` 选择验证方式。双轴腕部验证配置、元数据和视频首帧，WujiHand 还会检查 Parquet 表。两者需要 PyAV，后者还需要 PyArrow。合成示例只用于离线字段对照。详见[评测指南](evaluation.md)。

## 复现与维护

使用 Python 3.11+、uv 和 Node.js 22+。在仓库根目录执行，首次同步依赖需要可用的软件源或缓存。下列测试不接入设备。

```bash
uv sync --locked
uv run --locked python tools/recording-check/build.py --check
uv run --locked python -m pytest -q tests/test_configs_schema.py tests/test_lerobot_v3_contract.py tests/test_recording_examples.py tests/test_rotation.py tests/test_shortcut_docs.py
node --test tests/recording-check.test.mjs
```

[构建脚本](../tools/recording-check/build.py) 从 [WujiHand 写入器](../src/slai_mi/datasets/lerobot_v3/schema.py)、[双轴腕部写入器](../src/slai_mi/datasets/lerobot_v3/configured.py) 和[标准字段](../src/slai_mi/datasets/lerobot_v3/contract.py) 读出定义。网页和命令行使用同一份[比较逻辑](../tools/recording-check/compare.mjs)。

修改布局或页面源文件后，运行 `uv run --locked python tools/recording-check/build.py`，会重新生成两个示例、`tools/recording-check/references.json` 和 `RecordingCheck.html`。重新执行上面的检查，确认示例和写入器仍然一致。

[回到首页](../README.md) · [数据交接需求](PRD.md)
