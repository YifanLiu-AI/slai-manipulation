# 实验室操作手册

[首页与快捷命令表](../README.md) · [设备和任务](configuration.md) · [PI0.5](pi05.md) · [评测与回放](evaluation.md)

以方块入盒为例，先在工位检查控制和姿态，录一段完整示范送去训练。拿到检查点后，先用该次录制的数据重放一帧，再看真机部署计划。已完成工位配置时，可直接跳到[采集](#4-数据采集)、[训练](#6-pi05-数据转换训练和推理)或[部署](#7-真机策略部署)。

> [!WARNING]
> 真机采集启动时会自动归零。按现场规程核验急停、工作区、任务零位、SpaceMouse 控制方向和 Shift 旋转后再执行。`srx`、`rec`、`scx`、`scwx`、`scc`、`sm collect` 和 `sdx` 已带运动确认参数。

## 1. 每次开始先做

在项目根目录运行 `uv sync --locked`。普通电脑可预览计划。运行真机和训练命令前，还需按[工位配置](configuration.md)和[训练环境](pi05.md)准备对应解释器、供应商驱动、采集库或模型权重。

在 Bash 中加载快捷脚本时，用当前目录覆盖原实验室路径。以下命令只加载函数和查看计划。

```bash
source shell/slai-shortcuts.sh
export SLAI_ROOT="$PWD"
uv run slai-strategies
uv run slai-strategies ur5e_wujihand_26dof_collection
```

| 策略名称 | 工位怎样工作 |
| --- | --- |
| `ur5e_wujihand_retargeting` | SpaceMouse 控制机械臂，4K 相机将手部动作映射到 WujiHand。遥操作和命名姿态记录默认选它 |
| `ur5e_wujihand_26dof_collection` | 正式采集默认用它。通过按键操作手势，控制 26 个自由度，文件末尾另有两个腕部零值 |
| `ur5e_wrist_8dof_teleop` | SpaceMouse 控制机械臂，ESP32 主腕控制 OpenRB 从腕 |
| `ur5e_wrist_8dof_collection` | 机械臂和双轴腕部同步采集三路视频，记录 8 维状态和 8 维动作 |

用 `--strategy` 选策略，`--task` 选任务，`--hardware-config` 选本地设备文件。本页使用原站点文件名举例。更换工位时将示例中的硬件配置换成本地文件。

## 2. 完整命令总表

| 用途 | 命令 |
|---|---|
| 真机遥操作计划 | `uv run slai-teleop-real` |
| 真机遥操作执行 | `uv run slai-teleop-real --execute-real --confirm I_UNDERSTAND_REAL_ROBOT_MOTION` |
| 仿真遥操作计划 | `uv run slai-teleop-sim` |
| 启动仿真遥操作 | `uv run slai-teleop-sim --run` |
| 真机采集计划 | `uv run slai-collect-real --episodes 1` |
| 真机采集执行 | 见第 4 节，使用 LeRobot v3 采集环境 |
| 仿真采集计划 | `uv run slai-collect-sim --episodes 1` |
| 启动仿真采集 | `uv run slai-collect-sim --episodes 1 --run` |
| 采集监控台 | `uv run slai-collection-ui --host 127.0.0.1 --port 8080` |
| 通用训练计划 | `uv run slai-train --config configs/training.yaml` |
| PI0.5 一键流水线 | `uv run slai-pi05 all --run-id RUN_NAME --execute --smoke` |
| PI0.5 推理计划 | `uv run slai-mi-infer --config configs/inference.yaml` |
| PI0.5 推理执行 | `uv run slai-mi-infer --config outputs/pi05/RUN_NAME/inference.yaml --execute` |
| 真机策略部署计划 | `uv run slai-deploy-real --config outputs/pi05/RUN_NAME/inference.yaml --task configs/tasks/block_into_box.yaml --max-steps 1` |
| 数据集检查 | 在采集环境运行 `slai-evaluate dataset data/lerobot/DATASET` |
| Pose Hub 计划 | `uv run --extra pose-hub slai-pose-hub` |

`slai-infer` 是 `slai-mi-infer` 的兼容旧名称，新命令优先使用 `slai-mi-infer`。

`RUN_NAME` 和 `DATASET` 分别代表已创建的训练运行名和已封存的数据集目录。`configs/inference.yaml` 只用来预览通用接口。执行训练后生成的 `inference.yaml` 才会调用对应模型。

## 3. 遥操作

### 独立检查手部相机

```bash
wuji-check
```

该命令只使用 `wujihand.retarget_camera_device` 指定的 HBVCAM 4K USB 相机，序列号以现场配置为准，不占用三台 RealSense 采集相机。未连接或被占用时命令会直接报错退出，不会自动换相机。

把右手放入画面，窗口会绘制编号 `0-20` 的 21 个红色关键点和绿色骨架。终端出现 `LANDMARKS=21 RETARGET_DOF=20 PASS` 表示关键点与 20 维 Wuji retarget 输出均有效，按 `q` 退出。

### 真机 UR5e + WujiHand

先核对计划中的设备与任务。

```bash
uv run slai-teleop-real \
  --hardware-config configs/hardware.yaml \
  --task configs/tasks/block_into_box.yaml
```

核对现场零位、硬件地址和站点适配器后，执行下面的命令启动真机遥操作。

```bash
uv run slai-teleop-real \
  --hardware-config configs/hardware.yaml \
  --task configs/tasks/block_into_box.yaml \
  --execute-real \
  --confirm I_UNDERSTAND_REAL_ROBOT_MOTION
```

已有自定义站点适配器时，将下例的 `my_adapter.module:factory` 换成实际模块和工厂函数。这条命令会执行真机遥操作。

```bash
uv run slai-teleop-real --execute-real \
  --adapter-plugin my_adapter.module:factory \
  --confirm I_UNDERSTAND_REAL_ROBOT_MOTION
```

### `rec` 命名姿态记录器

先用 `uv run slai-record-pose` 预览。现场确认后，在已加载快捷脚本的终端运行 `rec`。**这会开启真机遥操作和 Wuji 手部重定向。**

在终端输入分组名称并回车，即可开始保存姿态。

- 输入 `箱内` 后，新姿态会存入 `箱内` 分组。
- 输入 `箱外` 可以新建分组或切到已有的 `箱外` 分组。
- 长按 **Menu** 0.8 秒可保存当前关节位置，记录按 `pose_001`、`pose_002` 依次编号。
- 长按 **Fit** 0.8 秒可保存并退出。
- 按 `Ctrl-C` 也会保存已有记录并退出。

第一个输入的分组名同时是 YAML 文件名，例如输入 `箱内` 会保存为 `data/pose-recordings/箱内.yaml`。之后输入的新名字仍作为该文件里的新分组。同名文件已存在时会加载并继续追加，不覆盖旧姿态。

每次捕获和新建分组都会立即写盘。`rec` 会开启 SpaceMouse UR5 遥操作和 Wuji 相机 retargeting，并通过原有 supervisor、watchdog、速度/关节/温度限制控制真机。终端只有在 retarget 相机实际初始化完成后才显示“Wuji retargeting 已启动”。

使用 `rec --hold-seconds 1.2` 可以调整长按时间。`rec --output-root data/pose-recordings` 指定保存位置，`rec --task configs/tasks/block_into_box.yaml` 选择任务。这三种写法都会启动真机。挑选并复核姿态后，在任务文件中引用相应的手势预设。

### 真机 UR5e + 双轴腕部

先预览主从腕部跟随。计划中可能列出已启用的相机。本站点的腕部遥操作只用机械臂、主从腕部和手柄，三路录像在正式采集时启动。供应商目录 `third_party/02_Python_Client_CLI` 只读使用，临时记录写入 `data/wrist-teleop/`。

```bash
uv run slai-teleop-real --strategy ur5e_wrist_8dof_teleop
uv run slai-park-wrist
```

第一条展示遥操作计划。第二条与 `wrist-park` 一样展示停放计划。现场验收后，使用下面的命令启动真机遥操作。

```bash
uv run slai-teleop-real --strategy ur5e_wrist_8dof_teleop \
  --execute-real --confirm I_UNDERSTAND_REAL_ROBOT_MOTION
```

### Isaac 仿真

```bash
uv run slai-teleop-sim --task configs/tasks/block_into_box.yaml
uv run slai-teleop-sim --task configs/tasks/block_into_box.yaml --run
uv run slai-teleop-sim --run --headless
```

`--run` 才会启动仿真。仿真环境需要已安装 Isaac Lab 的 `robot_teaching_isaaclab` 环境。

## 4. 数据采集

### UR5e + WujiHand

`slai-collect-real` 默认使用 [task1](../configs/tasks/task1.yaml)。录制方块入盒时显式选择与遥操作相同的任务。若要录制从盒中取物，使用 [remove_objects_from_box_20mm](../configs/tasks/remove_objects_from_box_20mm.yaml)，并为后续训练与部署保留同一任务。

先预览计划，确认 `task`、`strategy` 和段数。

```bash
uv run slai-collect-real --task configs/tasks/block_into_box.yaml --episodes 1
```

**以下命令会让真机归零并启动采集。** 在已准备好驱动、LeRobot v3 和相机依赖的工位采集一段。这里将监控台限制在本机。

```bash
.venv-lerobot-v3/bin/python -m slai_mi.apps.collect_real \
  --task configs/tasks/block_into_box.yaml \
  --dataset-config configs/dataset.yaml \
  --dashboard-host 127.0.0.1 --episodes 1 \
  --execute-real --confirm I_UNDERSTAND_REAL_ROBOT_MOTION
```

需要连续采集时把 `--episodes 1` 替换为 `--continuous`。也可用 `sc --episodes 3` 查看默认任务的计划，`scx --episodes 3` 执行三段，`scx` 持续采集。兼容命令 `scc` 和 `sm collect` 固定使用连续模式。

| 操作 | 录制时会发生什么 |
| --- | --- |
| Menu | 开始当前段。每次保存或丢弃后都要再次按下才开始下一段 |
| Fit | 保持录制直到归零完成，到达任务零位后才保存 |
| Esc | 丢弃当前段，归零，等待下一次 Menu |
| Button 4 | 请求归零 |
| LOCK 或 Ctrl-C | 结束连续采集并封存已提交的段。归零中止、失败或没有有效帧时，当前段不会保存 |

按[标准控制配置](../configs/controls/spacemouse_standard.yaml)使用按键 1 和 2 微调机械臂末端关节，按键 3 操作手势。使用[扩展控制配置](../configs/controls/spacemouse_extended.yaml)的任务另有辅助抓取和张开手势。

### UR5e + 双轴腕部

`scw` 预览方块入盒计划。**`scwx --episodes 1` 会启动真机、归零并录制一段，`scwx` 持续采集。** 启动和段落收尾的归零包括机械臂与双轴腕部。主腕在启动时以当前位置建立零点，无需另按 ESP32 的 START。

若独立监控服务 `slai-collection-ui.service` 正在运行，`scwx` 会暂停它，采集退出时恢复。三台 RealSense 和监控端口需由当前采集进程独占。

在已启用 `--spacemouse-collection-launch` 的 4090 待机服务上，还可用实体手柄启动腕部连续采集。保持中央帽不动，在 5 秒内同时按下 Menu 和 Fit 并完全松开，共做 3 次。服务释放相机、手柄和 8765 端口后启动采集。重复手势会结束采集，丢弃未保存的当前段，恢复待机网页。

### 回看与交付

WujiHand 的目录名为 `任务名-时间戳`，腕部为 `任务名-wrist8d-时间戳`。在 `data/lerobot/` 中找到该次目录，先核对历史和视频，再按[评测指南](evaluation.md)验收。WujiHand 的状态和动作各有 28 列，末尾两个腕部零值仅供兼容。双轴腕部各有 8 列，末尾 FE/RU 为实测角与目标角，单位为弧度。

采集内置监控台默认监听 `0.0.0.0:8765`，本机可打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。`--no-open-dashboard` 只关闭自动打开浏览器，`--no-dashboard` 关闭监控台。

### 仿真采集

```bash
uv run slai-collect-sim --task configs/tasks/block_into_box.yaml --episodes 10
uv run slai-collect-sim --episodes 10 --seed 42 --max-steps 900 --run
uv run slai-collect-sim --episodes 10 --run --headless
```

## 5. 通用训练入口

`slai-train` 是与具体训练框架解耦的入口。当前 `configs/training.yaml` 的 backend 为 `null`，因此默认只用于检查计划。配置生产 backend 后才执行。

```bash
uv run slai-train --config configs/training.yaml
uv run slai-train --config configs/training.yaml --dataset data/lerobot/DATASET
uv run slai-train --config configs/training.yaml --dataset data/lerobot/DATASET --execute
```

## 6. PI0.5 数据转换、训练和推理

在[训练机](pi05.md)上准备权重与外部环境。逐步运行时先检查四个阶段的计划。

```bash
uv run slai-pi05 convert
uv run slai-pi05 norm
uv run slai-pi05 config --smoke
uv run slai-pi05 train --smoke
```

单独执行某个阶段时加 `--execute`。例如 `uv run slai-pi05 config --execute --smoke` 写入训练配置，`uv run slai-pi05 train --execute --smoke` 执行一步训练。执行子命令时可按需传入 `--config`、`--source`、`--steps` 和 `--batch-size`。`all` 同样接受 `--steps` 和 `--batch-size`，命令行值优先于配置文件。`--smoke` 固定为 1 步、批量 1。`--max-frames` 只限制 `norm` 的统计范围。

### 新数据的完整流程

以方块入盒为例，选择已验收的 WujiHand 数据，并将下面的目录替换为实际路径。两条命令分别执行一步训练和离线推理。

```bash
DATASET=data/lerobot/block_into_box-YYYYMMDDTHHMMSS
uv run slai-pi05 all --config configs/pi05.yaml \
  --source "$DATASET" --run-id block_smoke --execute --smoke
uv run slai-mi-infer --config outputs/pi05/block_smoke/inference.yaml --execute
```

确认检查点能重新加载后，在相同目录和终端用新的运行名进行正式训练。

```bash
uv run slai-pi05 all --config configs/pi05.yaml \
  --source "$DATASET" --run-id block_train --execute
```

换成腕部 8 维数据时，改用腕部训练配置。该配置本身只训练一步。

```bash
uv run slai-pi05 all --config configs/pi05_wrist_8dof.yaml \
  --source data/lerobot/block_into_box-wrist8d-YYYYMMDDTHHMMSS \
  --run-id wrist8d_acceptance --execute --smoke
```

### H100 与 JAX

下列命令分别启动对应训练任务。请先按[训练指南](pi05.md)准备数据视图、基础权重和计算环境。

```bash
uv run slai-pi05 train --config configs/pi05_h100_jax.yaml --execute
```

在 H100 调度节点上，按训练框架选择一条前台启动命令。第一条运行 PyTorch，第二条运行 JAX。两份脚本都使用平台路径，支持环境变量覆盖。

```bash
NUM_GPUS=4 STEPS=30000 BATCH_SIZE=4 bash deploy/h100_train.sh
```

```bash
NUM_GPUS=4 STEPS=30000 BATCH_SIZE=16 bash deploy/h100_train_jax.sh
```

下列脚本会将双轴腕部数据同步到远端 H100，检出独立的 Git 工作树，并在后台依次转换数据、计算归一化统计和训练 JAX PI0.5。

```bash
bash deploy/h100_wrist8d_pipeline.sh
```

可通过 `H100_HOST`、`REMOTE_PROJECT`、`NUM_GPUS`、`STEPS` 和 `BATCH_SIZE` 覆盖默认值。
运行前请核对目标机器、远端目录与未提交的本地改动。

### 离线推理

第 10 轮配置保留了当时的路径。预览可以直接运行，`--execute` 需要与旧配置匹配的训练数据和权重。当前实验请优先使用自己训练生成的配置。

```bash
uv run slai-mi-infer --config configs/inference_pi05_round10.yaml
uv run slai-mi-infer --config outputs/pi05/block_train/inference.yaml --execute
```

用 `--checkpoint PATH` 覆盖检查点可以比较同一次训练的不同进度。模型解释器由 `model_python` 指定，LeRobot 路径通常使用 `.venv-lerobot-v3/bin/python`。

## 7. 真机策略部署

以下示例使用 WujiHand 和方块入盒任务。先看计划，逐项核对检查点、任务文件和步数上限。

```bash
uv run slai-deploy-real --config outputs/pi05/block_train/inference.yaml \
  --task configs/tasks/block_into_box.yaml --max-steps 1
```

> [!WARNING]
> `slai-deploy-real` 的默认任务是从盒中取物。若训练的是方块入盒，保留上面的 `--task`。生成的推理配置中 `max_steps: 0` 表示持续运行。现场首次验收应显式限定步数。即使只执行一步，机械臂或手指也可能运动。

现场核对任务零位、工件、相机和停止机制后，由操作人员监督执行。下面的命令会驱动真机。

```bash
uv run slai-deploy-real \
  --config outputs/pi05/block_train/inference.yaml \
  --hardware-config configs/hardware.yaml \
  --task configs/tasks/block_into_box.yaml \
  --max-steps 1 \
  --execute-real --confirm I_UNDERSTAND_REAL_ROBOT_MOTION
```

部署入口检查任务起始姿态、图像时效与相机同步，动作经过限速和硬件监督。双轴腕部使用[独立的 JAX 部署入口](pi05.md)，按对应检查点、腕部任务与现场配置验收。

## 8. 评估与数据检查

先用[完整数据集和评测输入](evaluation.md)检查录制结果、动作预测、真实与仿真画面差异、相机标定。只有元数据时可以[先核对字段](recording-check.md)。

```bash
.venv-lerobot-v3/bin/python -m slai_mi.apps.evaluate dataset data/lerobot/my_dataset
uv run slai-evaluate actions predictions.npz --output reports/actions.json
uv run slai-evaluate domain-gap real.npz sim.npz --output reports/domain.json
uv run slai-evaluate camera landmarks.json --output reports/camera.json
```

## 9. 监控台与 iPhone Pose Hub

默认模式可浏览本地采集历史。下面的命令会启动服务，在浏览器打开 [127.0.0.1:8080](http://127.0.0.1:8080/)。

```bash
uv run slai-collection-ui --host 127.0.0.1 --port 8080
```

现场需要接入相机和 SpaceMouse 时，单独使用 `uv run slai-collection-ui --live --host 127.0.0.1 --port 8080`。运行前确认设备可用。手柄启动真机采集还需额外的 `--spacemouse-collection-launch` 选项。

[iPhone Pose Hub](iphone_pose.md) 默认只显示计划，`--run` 才监听端口。第二条命令对所有网络接口提供服务，请在受控网络内使用。

```bash
uv run --extra pose-hub slai-pose-hub --host 127.0.0.1 --port 8706
uv run --extra pose-hub slai-pose-hub --host 0.0.0.0 --port 8706 --run
```

4090 本地桥接使用工位上的会话 ID 和令牌。

```bash
# 从本机环境读取 POSE_HUB_BRIDGE_TOKEN
uv run --extra pose-hub slai-pose-hub-bridge --session SESSION_ID
uv run --extra pose-hub slai-pose-hub-bridge --session SESSION_ID --run
```

桥接使用 `5005` 输出姿态，使用 `5006` 接收实测关节状态。

## 10. 配置文件速查

| 文件 | 用途 |
| --- | --- |
| [硬件](../configs/hardware.yaml) | UR5e、WujiHand、腕部、SpaceMouse、相机和站点适配器 |
| [任务](../configs/tasks/) | 任务 ID、指令、控制方案和起始姿态 |
| [任务姿态](../configs/poses/tasks/) | 归零、张开、抓取和辅助手势 |
| [采集数据](../configs/dataset.yaml) | LeRobot v3 数据根目录和关节组 |
| [WujiHand](../configs/input_schema.yaml) 与[腕部](../configs/input_schemas/ur5e_wrist_8dof.yaml) | 相机角色、关节顺序、采样率、动作序列长度和模型填充 |
| [PI0.5](../configs/pi05.yaml) | 转换、统计和训练的参数与目录 |
| [推理示例](../configs/inference_pi05_round10.yaml) | 检查点、后端、数据视图和模型输入 |

## 11. 常用排错

先核对 Python 版本和项目环境。快捷命令 `sv` 支持指定测试路径，`sl` 运行代码检查。

```bash
uv run python --version
uv run pytest
uv run ruff check .
git diff --check
```

查阅各命令帮助，或在 Linux 工位检查端口与正在运行的服务。

```bash
uv run slai-teleop-real --help
uv run slai-collect-real --help
uv run slai-pi05 --help
uv run slai-mi-infer --help
uv run slai-evaluate --help
ss -ltnp | rg ':(5005|5006|8080|8765|8706)'
ps aux | rg 'slai-|pose-hub|uvicorn' | rg -v rg
```

遇到真机问题先保留日志和 `git diff`，不要执行 `git reset --hard`、`git checkout -- .` 或清理未跟踪文件。修改硬件配置后，先 dry-run，再做受控现场验收。

## 12. 项目结构

```text
configs/                 硬件、任务、数据集、模型配置
src/slai_mi/apps/        所有 slai-* CLI
src/slai_mi/devices/     UR5、WujiHand、相机、SpaceMouse、iPhone
src/slai_mi/collection/  episode、同步、写盘和遥操作采集
src/slai_mi/datasets/    LeRobot v3/PI0.5 转换与校验
src/slai_mi/policies/    推理和动作执行
src/slai_mi/simulation/  Isaac 仿真
tests/                   单元和集成测试
```
