# SLaI Manipulation Intelligence

**在真机上示范一个动作，训练 PI0.5，再把策略部署回真机。**

SLaI 是面向 UR5e 的 Real-to-Real 机器人操作流水线。你可以用 SpaceMouse 遥操作机械臂，配合 WujiHand 灵巧手或双轴腕部完成任务。系统同步记录三路视频、机器人状态和控制指令，生成 LeRobot 数据集，供训练、离线推理和真机评测使用。

[![Pipeline checks](https://github.com/YifanLiu-AI/slai-manipulation/actions/workflows/recording-check.yml/badge.svg)](https://github.com/YifanLiu-AI/slai-manipulation/actions/workflows/recording-check.yml)
[![Python 3.11+](docs/badges/python.svg)](pyproject.toml)
[![LeRobot v3.0](docs/badges/lerobot.svg)](docs/evaluation.md)

[实验室操作手册](docs/operations.md) · [设备和任务配置](docs/configuration.md) · [PI0.5 训练与推理](docs/pi05.md) · [评测](docs/evaluation.md) · [iPhone Pose Hub](docs/iphone_pose.md)

## 从示范到部署

以「把方块放进盒子」为例。先选 [`block_into_box`](configs/tasks/block_into_box.yaml)，让遥操作、采集和部署使用同一份任务指令、起始姿态与控制配置。

| 阶段 | 你要做什么 | 接下来用到什么 |
| --- | --- | --- |
| 1 · 准备工位 | 配置机械臂、末端设备和相机，选定任务，记录抓取和张开姿态 | [设备](configs/hardware.yaml)、[姿态](configs/poses/)、[按键与控制参数](configs/controls/) |
| 2 · 真机遥操作 | 用 SpaceMouse 移动机械臂，检查手部重定向或主从腕部跟随 | [遥操作策略](configs/strategies/)与工位标定 |
| 3 · 采集示范 | 逐段录制操作，回看三路视频，核对状态、动作和时间戳 | `data/lerobot/` 下的 LeRobot v3 数据集 |
| 4 · 训练 PI0.5 | 转换数据、计算归一化统计、生成配置并训练 | [训练配置](configs/pi05.yaml)、统计量和模型检查点 |
| 5 · 离线推理 | 让策略读取已录制的观测，核对相机输入、预测动作和关节顺序 | `inference.yaml` 和对应的检查点 |
| 6 · 部署与评测 | 现场验收后让策略接管同一工位，记录任务是否成功、在哪一步失手 | [部署入口](src/slai_mi/apps/deploy_real.py)、[评测报告](docs/evaluation.md)和下一轮示范 |

## 在普通电脑上预览

在仓库根目录使用 Python 3.11+ 和 [uv](https://docs.astral.sh/uv/)。下面的命令打印运行计划，无需机械臂、训练数据或 GPU。

```bash
git clone https://github.com/YifanLiu-AI/slai-manipulation.git
cd slai-manipulation
uv sync --locked

uv run --locked slai-strategies
uv run --locked slai-teleop-real --task configs/tasks/block_into_box.yaml
uv run --locked slai-collect-real --task configs/tasks/block_into_box.yaml --episodes 1
```

看看最后两份计划里的 `strategy` 和 `task`。遥操作时，手部相机把你的手势映射到 WujiHand。正式采集时，操作者通过 SpaceMouse 选择预设手势。两条命令都显式指定方块入盒任务，因为直接运行 `slai-collect-real` 会使用 [`task1`](configs/tasks/task1.yaml)。

再看训练、推理和部署分别需要哪些输入。

```bash
uv run --locked slai-pi05 convert --config configs/pi05.yaml
uv run --locked slai-mi-infer --config configs/inference_pi05_round10.yaml
uv run --locked slai-deploy-real --config configs/inference_pi05_round10.yaml \
  --task configs/tasks/block_into_box.yaml --max-steps 1
```

这里用仓库保留的第 10 轮配置演示路径。新环境显示 `"checkpoint_exists": false` 时，说明这台机器上还没有该轮权重。自己的实验请使用下文训练生成的配置。

## 选择真机组合

| | UR5e + WujiHand | UR5e + 双轴腕部 |
| --- | --- | --- |
| 操作方式 | SpaceMouse 控制机械臂，4K 相机跟踪手部并映射到灵巧手 | SpaceMouse 控制机械臂，ESP32 主腕驱动 OpenRB 从腕 |
| 遥操作 | [手部重定向](configs/strategies/ur5e_wujihand_retargeting.yaml) | [主从腕部跟随](configs/strategies/ur5e_wrist_8dof_teleop.yaml) |
| 正式采集 | [26 个可控自由度](configs/strategies/ur5e_wujihand_26dof_collection.yaml)，用预设手势抓放 | [8 个可控自由度](configs/strategies/ur5e_wrist_8dof_collection.yaml)，记录腕部实测角和目标角 |
| 数据 | [28 列](configs/input_schema.yaml)，机械臂 6、灵巧手 20、末尾 2 列腕部补零 | [8 列](configs/input_schemas/ur5e_wrist_8dof.yaml)，机械臂 6、腕部 FE/RU 各 1 |
| 训练与部署 | [LeRobot / PyTorch](configs/pi05.yaml) · [WujiHand 部署](src/slai_mi/apps/deploy_real.py) | [一步训练](configs/pi05_wrist_8dof.yaml) · [H100 / JAX](configs/pi05_wrist_8dof_h100_jax.yaml) · [腕部部署](src/slai_mi/apps/deploy_real_jax.py) |

两种组合的 `observation.state` 前六列都是机械臂实测关节位置，`action` 前六列都是末端目标速度。WujiHand 采集末尾的两个零值仅用于兼容训练格式。要研究腕部运动，请选用记录真实 FE/RU 数据的 8 维组合。

## 在实验室走完一轮

### 遥操作与采集

先按[工位配置说明](docs/configuration.md)准备驱动、相机、LeRobot v3 环境和任务起始姿态。在现场核实机器人、急停、运动范围与任务零位，再使用[真机操作手册](docs/operations.md)中的执行命令。**真机采集启动时会自动归零。**

对 WujiHand，可先用 `slai-wuji-retarget-check --run` 打开手部相机检查关键点，再按手册用 `slai-record-pose` 记录命名姿态，保存在 `data/pose-recordings/`。正式录制使用 `slai-collect-real`。

| SpaceMouse 操作 | 一段示范怎样开始和结束 |
| --- | --- |
| Menu | 开始一段 |
| Fit | 继续录制归零过程，到达任务零位后保存 |
| Esc | 丢弃当前段，归零后等待下一次 Menu |
| LOCK 或 Ctrl-C | 结束连续采集并封存已提交的数据 |

采集过程中在监控台查看相机、手柄和每段保存状态。想在没有设备的电脑上浏览本地采集历史，可以单独启动监控台，在浏览器打开 [127.0.0.1:8080](http://127.0.0.1:8080/)。

```bash
uv run --locked slai-collection-ui --host 127.0.0.1 --port 8080
```

### 数据验收与训练

以下示例沿用 **WujiHand + 方块入盒**。在已安装项目、LeRobot v3、PyAV 和 PyArrow 的采集环境中，先用实际录制的目录替换 `block_into_box-YYYYMMDDTHHMMSS`。

```bash
DATASET=data/lerobot/block_into_box-YYYYMMDDTHHMMSS
.venv-lerobot-v3/bin/python -m slai_mi.apps.evaluate dataset "$DATASET"
```

核对主视角、腕部和辅助视角的视频、每段起止位置与任务标签。训练机另需 [OpenPI、LeRobot 环境和 PI0.5 基础权重](docs/pi05.md)。把整份数据集放在训练机上，确认 `DATASET` 指向该目录，然后先做一步训练，检查转换、训练和检查点加载能否衔接。

```bash
uv run --locked slai-pi05 all --config configs/pi05.yaml \
  --source "$DATASET" --run-id block_smoke --execute --smoke
uv run --locked slai-mi-infer --config outputs/pi05/block_smoke/inference.yaml --execute
```

核对图像和状态的输入形状、预测动作后，正式训练使用新的运行名。`all` 依次执行 `convert → norm → config → train`，保留原采集目录。

```bash
uv run --locked slai-pi05 all --config configs/pi05.yaml \
  --source "$DATASET" --run-id block_train --execute
```

### 推理与真机部署

使用正式训练生成的 `inference.yaml` 先跑离线推理，再核对部署计划。换机器时同步检查点、训练数据视图和配置中的路径。

```bash
POLICY=outputs/pi05/block_train/inference.yaml
uv run --locked slai-mi-infer --config "$POLICY" --execute
uv run --locked slai-deploy-real --config "$POLICY" \
  --task configs/tasks/block_into_box.yaml --max-steps 1
```

上面的部署命令只打印计划。核对 `task`、`checkpoint` 和 `max_steps`，再按[实验室操作手册](docs/operations.md)进行现场部署。**双轴腕部使用独立的 [JAX 部署入口](src/slai_mi/apps/deploy_real_jax.py)**，配置和末端控制方式见 [PI0.5 指南](docs/pi05.md)。

## 更多入口

- [Isaac Lab 仿真](src/slai_mi/simulation/isaac/)使用 [URDF 与网格](assets/README.md)，支持 `slai-teleop-sim` 和 `slai-collect-sim`。
- [iPhone 位姿采集](clients/ios/IPhonePoseStreamer/README.md)与 [Pose Hub](docs/iphone_pose.md)提供姿态传输、桥接和可视化。
- [评测命令](docs/evaluation.md)可以比较预测动作与示范，检查相机标定和真实、仿真图像之间的差异。只有 `meta/info.json` 时，可以用[辅助检查器](docs/recording-check.md)先核对字段。
- [实验流程与验收标准](docs/PRD.md) · [命令入口](src/slai_mi/apps/) · [运行时与硬件监督](src/slai_mi/runtime/) · [测试](tests/)

<details>
<summary>项目目录</summary>

```text
configs/                 工位、任务、姿态、控制、数据格式和模型配置
assets/robots/           机器人描述与仿真网格
clients/ios/             iPhone 位姿客户端
src/slai_mi/
├── apps/                遥操作、采集、训练和部署命令
├── devices/             机械臂、末端设备、相机和输入设备
├── collection/          示范分段、时间同步、归零与历史记录
├── datasets/            LeRobot 数据写入、校验与 PI0.5 转换
├── training/            训练后端与动作序列
├── policies/            策略推理与动作表示
├── runtime/             设备管理和真机工作流程
├── simulation/          Isaac Lab 仿真
├── ui/                  采集监控台与 Pose Hub
└── evaluation/          动作、相机和图像评测
deploy/                  训练机与现场服务脚本
shell/                   实验室快捷命令
tests/                   单元测试和流程测试
```

</details>

<details>
<summary>实验室 Bash 快捷命令（30 条）</summary>

## 0. 超短快捷命令（完整清单）

[快捷脚本](shell/slai-shortcuts.sh)沿用原实验室目录。在其他电脑上，请在项目根目录的 Bash 中运行下面两行，让本终端的快捷命令使用当前副本。

```bash
source shell/slai-shortcuts.sh
export SLAI_ROOT="$PWD"
```

已在实验室配置别名的用户，更新后可用 `source ~/.bash_aliases` 重新加载。不是所有快捷命令都走 `uv run`。真机采集使用 `.venv-lerobot-v3/bin/python`，`rec` 和 `wuji-check` 使用项目的 `.venv`。`sm collect` 与 `scc` 的连续采集行为相同。

| 命令 | 准确用途 | 实际执行方式 | 默认会让真机运动 |
|---|---|---|---|
| `s` | 当前终端进入项目目录 | 无 | 否 |
| `sr` | 显示 UR5 + WujiHand 真机遥操作计划 | `uv run` 项目环境 | 否 |
| `srx` | 启动 UR5 + WujiHand 真机遥操作 | `uv run` 项目环境 | **是** |
| `sim` | 显示仿真遥操作计划 | `uv run` 项目环境 | 否 |
| `simx` | 启动仿真遥操作 | `uv run` 项目环境 | 否 |
| `sc` | 用 LeRobot v3 环境显示真机采集计划 | `.venv-lerobot-v3` | 否 |
| `scx` | 连续采集到 LOCK 或 `Ctrl-C`，加 `--episodes N` 可限制段数 | `.venv-lerobot-v3` | **是** |
| `scw` | 显示 UR5e + 双轴腕部 8DoF 采集计划 | `.venv-lerobot-v3` | 否 |
| `scwx` | 正式进行 UR5e + 双轴腕部 8DoF 采集 | `.venv-lerobot-v3` | **是** |
| `scc` | `scx` 的兼容连续采集命令 | `.venv-lerobot-v3` | **是** |
| `scs` | 显示仿真采集计划 | `uv run` 项目环境 | 否 |
| `scsx` | 启动仿真采集 | `uv run` 项目环境 | 否 |
| `su` | 启动离线采集监控台 | `uv run` 项目环境 | 否 |
| `sul` | 启动实时采集监控台，额外指定 `--spacemouse-collection-launch` 时可用实体按键启动真机采集 | `uv run` 项目环境 | 默认否 |
| `st` | 运行通用训练入口 | `uv run` 项目环境 | 否 |
| `si` | 运行 PI0.5 推理入口，是否执行由参数决定 | `uv run` 项目环境 | 否 |
| `se` | 运行数据集或策略评估 | `uv run` 项目环境 | 否 |
| `sp` | 运行 PI0.5 转换、统计、配置或训练流水线 | `uv run` 项目环境 | 否 |
| `sd` | 显示真机策略部署计划 | `uv run` 项目环境 | 否 |
| `sdx` | 执行真机策略部署 | `uv run` 项目环境 | **是** |
| `sph` | 显示 Pose Hub 启动计划 | `uv run --extra pose-hub` | 否 |
| `sphx` | 启动 Pose Hub | `uv run --extra pose-hub` | 否 |
| `spb` | 显示 Pose Hub Bridge 启动计划 | `uv run --extra pose-hub` | 否 |
| `spbx` | 启动 Pose Hub Bridge | `uv run --extra pose-hub` | 否 |
| `sv` | 运行 pytest，后面可接测试路径或 pytest 参数 | `uv run` 项目环境 | 否 |
| `sl` | 对项目运行 Ruff 检查 | `uv run` 项目环境 | 否 |
| `rec` | 启动 SpaceMouse 遥操作、Wuji retargeting 和命名姿态记录器 | `.venv` | **是** |
| `wuji-check` | 只开 4K USB 相机画面并检查 21 个手部关键点和 20 DoF retargeting | `.venv` | 否 |
| `wrist-park` | 预览腕部停放，真机执行需另加执行与确认参数 | `uv run` 项目环境 | 默认否 |
| `sm collect` | 兼容旧命令，行为与 `scc` 完全相同 | `.venv-lerobot-v3` | **是** |

## 1. 现场操作

[查看完整流程、设备要求和排错方法](docs/operations.md)。

</details>
