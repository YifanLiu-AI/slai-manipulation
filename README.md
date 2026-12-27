# SLaI Manipulation Intelligence

**用 UR5e 录一段把方块放进盒子的示范，再把这段数据交给训练的同学。** SLaI 把遥操作、LeRobot 数据采集、PI0.5 训练和评测串在一起，支持 WujiHand 灵巧手和双轴腕部两种真机组合，也保留 Isaac 仿真流程。

[![数据检查](https://github.com/YifanLiu-AI/slai-manipulation/actions/workflows/recording-check.yml/badge.svg)](https://github.com/YifanLiu-AI/slai-manipulation/actions/workflows/recording-check.yml) [![LeRobot v3.0](docs/badges/lerobot.svg)](src/slai_mi/datasets/lerobot_v3/contract.py) [![Python 3.11+](docs/badges/python.svg)](pyproject.toml) [![离线 HTML](docs/badges/viewer.svg)](RecordingCheck.html)

**[下载示范数据检查器](https://github.com/YifanLiu-AI/slai-manipulation/raw/refs/heads/main/RecordingCheck.html)** · [两份样例](examples/recordings/) · [配置说明](docs/configuration.md) · [实验室操作手册](docs/operations.md)

## 打开一条示范，先找出四处差异

一份记录有 28 列，手腕真的测到了吗？看文件宽度还不够。要把每一列的名字，对上当时使用的设备。

1. 下载 `RecordingCheck.html`，双击打开。如果浏览器显示源码，请另存为 `.html` 文件。内置示例有 **2 段、360 帧、30 FPS**。不需要 Python、摄像头或机械臂。
2. 点「错位示例」。你会看到采集帧率变成了 15，腕部相机缺失，FE 和 RU 的列名调反。调反涉及两列，所以一共是 **4 处差异**。
3. 选择真实采集时用的组合，再拖入自己的 `meta/info.json`。展开「每一列的名字」查看索引和字段。点「导出检查结果」可以把 JSON 差异清单交给采集者。

页面只在当前浏览器里读取所选文件。内置数字和两个示例文件都来自合成数据，字段由项目的两套写入器生成。

| 录制时的组合 | 观察与动作各占几列 | 手腕数据在哪里 |
|---|---:|---|
| [UR5e + 双轴腕部](configs/strategies/ur5e_wrist_8dof_collection.yaml) | 8 | 第 7、8 列是 FE 与 RU。状态记实测位置，动作记目标位置 |
| [UR5e + WujiHand](configs/strategies/ur5e_wujihand_26dof_collection.yaml) | 28 | 机械臂 6 列，手部 20 列，末两列按约定补零 |
| [仿真布局](configs/dataset.yaml) | 28 | 手腕放在机械臂和手部之间，顺序与真机不同 |

两种真机布局里，`observation.state` 的前 6 列都是机械臂关节位置。`action` 的前 6 列则表示末端目标速度，先是 3 个线速度分量，再是 3 个角速度分量。

检查器支持表中的两种真机布局。它能判断写下来的字段是否一致。要确认占位值是否始终为零、视频是否完整、动作是否到位，还要查看真实帧和任务记录。

## 从命令行检查

[下载源码](https://github.com/YifanLiu-AI/slai-manipulation/archive/refs/heads/main.zip)并解压，或运行 `git clone https://github.com/YifanLiu-AI/slai-manipulation.git`。进入仓库根目录，使用 Node.js 22 或更新版本，无需安装 npm 包。

```bash
node tools/recording-check/cli.mjs wrist examples/recordings/wrist
node tools/recording-check/cli.mjs wuji examples/recordings/wuji/meta/info.json --json
```

第一条显示「字段一致」，第二条返回 `"ok": true`。把示例路径换成数据集根目录或 `info.json` 即可检查自己的文件。策略名需要与采集时一致。

想复现网页上的错误，可以运行 `node tools/recording-check/cli.mjs wrist --demo`。下面是其中一条差异。

```text
features.observation.state.names[6]  期望 wrist.fe.position，实际 wrist.ru.position
```

[全部检查项、返回码和复现命令](docs/recording-check.md) · [数据交接需求](docs/PRD.md)

## 从数据走到训练

完整项目使用 Python 3.11+ 和 [uv](https://docs.astral.sh/uv/)。在仓库根目录执行以下命令，第一次会按 [uv.lock](uv.lock) 安装依赖。先看策略和任务计划。

```bash
uv sync --locked
uv run --locked slai-strategies
uv run --locked slai-collect-real --task configs/tasks/block_into_box.yaml --episodes 1
```

| 你要做的事 | 从哪里开始 |
|---|---|
| 选择设备、任务和姿态 | [方块入盒](configs/tasks/block_into_box.yaml) · [设备与配置](docs/configuration.md) · [遥操作与采集](docs/operations.md) |
| 核对整套数据 | 在采集环境运行 `slai-evaluate dataset data/lerobot/DATASET`，参见[完整验收](docs/evaluation.md) |
| 转换示范、训练 PI0.5 | [PI0.5 指南](docs/pi05.md) · [双轴腕部配置](configs/pi05_wrist_8dof.yaml) |
| 复盘动作、对照仿真 | [评测工具](docs/evaluation.md) · [仿真与真机操作](docs/operations.md) |
| 查看采集监控台、接入 iPhone | [监控台与 Pose Hub](docs/operations.md) · [iPhone 说明](docs/iphone_pose.md) |

真机采集另需 LeRobot v3 环境和已验收的场地配置。快捷命令中有几条会直接让机器人运动，请先看下方标记和[现场操作要求](docs/operations.md)。

## 文件放在哪里

```text
configs/                 设备、任务、姿态、数据和模型配置
src/slai_mi/
├── apps/                采集、评测和部署入口
├── collection/          示范分段、时间同步和写盘
├── datasets/            LeRobot 字段与 PI0.5 转换
├── devices/             相机、机械臂和手部驱动
└── simulation/          Isaac 仿真
examples/recordings/     两套合成元数据
tools/recording-check/   离线网页、命令行与构建脚本
tests/                   配置、数据、驱动和界面测试
```

<details>
<summary>实验室已有用户使用的 30 条 Bash 快捷命令</summary>

## 0. 超短快捷命令（完整清单）

[快捷脚本](shell/slai-shortcuts.sh)沿用原实验室目录。在其他电脑上，请在项目根目录的 Bash 中运行下面两行，让本终端的快捷命令使用当前副本。

```bash
source shell/slai-shortcuts.sh
export SLAI_ROOT="$PWD"
```

已在实验室配置别名的用户，更新后可用 `source ~/.bash_aliases` 重新加载。不是所有快捷命令都走 `uv run`。真机采集使用 `.venv-lerobot-v3/bin/python`，`rec` 和 `wuji-check` 使用项目的 `.venv`。`sm collect` 与 `scc` 的连续采集行为相同。

| 命令 | 准确用途 | 实际执行方式 | 会让真机运动 |
|---|---|---|---|
| `s` | 当前终端进入项目目录 | 无 | 否 |
| `sr` | 显示 UR5 + WujiHand 真机遥操作计划 | `uv run` 项目环境 | 否 |
| `srx` | 启动 UR5 + WujiHand 真机遥操作 | `uv run` 项目环境 | **是** |
| `sim` | 显示仿真遥操作计划 | `uv run` 项目环境 | 否 |
| `simx` | 启动仿真遥操作 | `uv run` 项目环境 | 否 |
| `sc` | 用 LeRobot v3 环境显示真机采集计划 | `.venv-lerobot-v3` | 否 |
| `scx` | 正式连续采集；采多少段由你决定，LOCK 或 `Ctrl-C` 才结束 | `.venv-lerobot-v3` | **是** |
| `scw` | 显示 UR5e + 双轴腕部 8DoF 采集计划 | `.venv-lerobot-v3` | 否 |
| `scwx` | 正式进行 UR5e + 双轴腕部 8DoF 采集 | `.venv-lerobot-v3` | **是** |
| `scc` | `scx` 的兼容连续采集命令 | `.venv-lerobot-v3` | **是** |
| `scs` | 显示仿真采集计划 | `uv run` 项目环境 | 否 |
| `scsx` | 启动仿真采集 | `uv run` 项目环境 | 否 |
| `su` | 启动离线采集监控台 | `uv run` 项目环境 | 否 |
| `sul` | 启动实时采集监控台 | `uv run` 项目环境 | 否 |
| `st` | 运行通用训练入口 | `uv run` 项目环境 | 否 |
| `si` | 运行 PI0.5 推理入口；是否执行由参数决定 | `uv run` 项目环境 | 否 |
| `se` | 运行数据集或策略评估 | `uv run` 项目环境 | 否 |
| `sp` | 运行 PI0.5 转换、统计、配置或训练流水线 | `uv run` 项目环境 | 否 |
| `sd` | 显示真机策略部署计划 | `uv run` 项目环境 | 否 |
| `sdx` | 执行真机策略部署 | `uv run` 项目环境 | **是** |
| `sph` | 显示 Pose Hub 启动计划 | `uv run --extra pose-hub` | 否 |
| `sphx` | 启动 Pose Hub | `uv run --extra pose-hub` | 否 |
| `spb` | 显示 Pose Hub Bridge 启动计划 | `uv run --extra pose-hub` | 否 |
| `spbx` | 启动 Pose Hub Bridge | `uv run --extra pose-hub` | 否 |
| `sv` | 运行 pytest；后面可接测试路径或 pytest 参数 | `uv run` 项目环境 | 否 |
| `sl` | 对项目运行 Ruff 检查 | `uv run` 项目环境 | 否 |
| `rec` | 启动 SpaceMouse 遥操作、Wuji retargeting 和命名姿态记录器 | `.venv` | **是** |
| `wuji-check` | 只开 4K USB 相机画面并检查 21 个手部关键点和 20 DoF retargeting | `.venv` | 否 |
| `wrist-park` | 将手腕移动到安全停放姿态 | `uv run` 项目环境 | **是** |
| `sm collect` | 兼容旧命令，行为与 `scc` 完全相同 | `.venv-lerobot-v3` | **是** |

## 1. 现场操作

[查看完整流程、设备要求和排错方法](docs/operations.md)。单独生成数据检查报告时，无需启用这些命令。

</details>
