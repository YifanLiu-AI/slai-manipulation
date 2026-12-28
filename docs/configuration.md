# 配置工位、任务和示范素材

先选任务，再选末端设备。以[方块入盒](../configs/tasks/block_into_box.yaml)为例，打开任务文件就能找到指令、控制方式、起始姿态和两种手势。遥操作、采集和部署时都显式传入 `--task configs/tasks/block_into_box.yaml`，避免各阶段的默认任务不同。

[回到首页](../README.md) · [现场操作](operations.md) · [训练环境](pi05.md) · [数据验收](evaluation.md)

## 工位要准备什么

在仓库根目录运行 `uv sync --locked` 安装主项目。设备驱动、供应商程序、采集环境和 GPU 训练环境分别准备。原实验室在 Linux 下运行真机。

| 用途 | 设备与依赖 | 在哪里核对 |
| --- | --- | --- |
| 移动机械臂 | UR5e、可用的 RTDE 收发驱动、SpaceMouse 与 `libspnav.so` | `ur5.host`、`ur5.driver_python`、`spacemouse` |
| 控制 WujiHand | 灵巧手、安装 `wujihandpy` 的驱动环境 | `wujihand.driver_python` 及手部速度、温度限制 |
| 将右手动作映射到灵巧手 | 独立的 HBVCAM 4K USB 相机、OpenCV、MediaPipe、Wuji 重定向程序 | `wujihand.retarget_python`、`retarget_camera_device`、`retarget_config` |
| 控制双轴腕部 | ESP32 主腕、OpenRB 从腕、两路串口和现场标定文件 | `wrist_sensor` 下的串口、波特率和 `config` |
| 录制三路 RGB | 两台 D435、腕部 D405、`pyrealsense2` | `cameras` 下主视角、辅助视角、腕部视角的设备序列号 |
| 写入和检查 LeRobot v3 | 可导入 `slai_mi`、LeRobot v3、PyAV、PyArrow 的采集环境 | [快捷脚本](../shell/slai-shortcuts.sh)使用 `.venv-lerobot-v3/bin/python` |

[`hardware.yaml`](../configs/hardware.yaml) 含原工位的配置，部分设备已启用。换工位时单独保存本地副本，通过 `--hardware-config` 指向它。核对机器人身份、驱动解释器、相机序列号、串口、角度零点和控制方向。现场地址、凭据和私有配置留在本地。

两套末端设备按需提供各自的外部文件。Wuji 重定向使用 `third_party/wuji-retargeting/` 下的 Python 包和 `example/config/adaptive_analytical_video.yaml`。腕部配置默认在 `third_party/02_Python_Client_CLI/closed_loop_record/wrist_output_v2.yaml`。这些目录由工位提供。设备由[站点适配器](../src/slai_mi/site_adapter.py)接入，硬件执行受[运行监督模块](../src/slai_mi/runtime/hardware_supervisor.py)管理。

## 任务使用哪套姿态

| 命令 | 默认任务 | 需要核对的内容 |
| --- | --- | --- |
| `slai-teleop-real`、`slai-record-pose` | [方块入盒](../configs/tasks/block_into_box.yaml) | 标准控制、任务零位和手势 |
| `slai-collect-real`、`sc`、`scx` | [task1](../configs/tasks/task1.yaml) | 扩展控制、取物任务的 20 mm 起始姿态和辅助手势 |
| `scw`、`scwx` | [方块入盒](../configs/tasks/block_into_box.yaml) | 双轴腕部采集策略和 FE/RU 零点 |
| `slai-deploy-real` | [从盒中取物](../configs/tasks/remove_objects_from_box_20mm.yaml) | 训练提示词、部署任务和现场物体摆放 |
| `deploy_real_jax` | [腕部低速方块入盒](../configs/tasks/block_into_box_pi05_wrist8d_ultraslow.yaml) | 腕部策略、控制参数和检查点 |

1. 沿着 `control_profile_ref` 看[标准控制](../configs/controls/spacemouse_standard.yaml)或[扩展控制](../configs/controls/spacemouse_extended.yaml)。控制文件给出按键、死区、速度和手部参数。硬件上限另见 `hardware.yaml`。
2. 沿着 `start_pose_ref` 看[对应任务的零位](../configs/poses/tasks/)。通用 `home.yaml` 仍为占位。真机执行要求目标姿态已配置。已写入的 `configured: true` 仅代表文件中有目标值，仍需在当前工位复验。
3. 用 [`rec`](operations.md) 记录命名姿态，按任务或摆放位置分组。复核记录后再将选定手势写入[任务姿态文件](../configs/poses/tasks/)，由 `hand_presets.open`、`grasp` 等引用。记录器保存的原始 YAML 和生效的任务预设分别管理。
4. 预览[策略](../configs/strategies/)并核对已选设备。WujiHand 遥操作使用手部相机，正式采集使用预设手势和三路 RealSense。腕部遥操作只用机械臂、主从腕部和 SpaceMouse，正式采集再加三路相机。

## 复用素材和数据

| 目录 | 内容 | 如何复用 |
| --- | --- | --- |
| `data/pose-recordings/` | 命名姿态原始分组 | 同名文件继续追加，保留原始记录与任务预设的对应关系 |
| `data/wrist-teleop/` | 主从腕部遥操作的临时记录 | 用于核对腕部跟随，正式训练使用联合采集数据 |
| `data/lerobot/` | 原始示范、三路视频、任务标签和数据说明 | 整目录保存，训练转换写入独立目录 |
| `data/training/pi05/`、`data/normalization/pi05/` | 训练数据和归一化统计 | 与运行名和输入配置一起保存 |
| `outputs/pi05/` | 每次实验的配置和检查点 | 按运行名查找 `inference.yaml` 和模型 |
| [`assets/robots/`](../assets/README.md) | 仿真所用机器人描述和网格 | 复现实验时核对模型版本，分发前核实素材许可 |

[`dataset.yaml`](../configs/dataset.yaml) 定义关节组。`real_v1` 的 26 维顺序为机械臂、灵巧手。`task1_v1` 在末尾加两个腕部零值。`simulation_v1` 的 28 维顺序为机械臂、腕部、灵巧手。跨格式使用时按名称和实际含义转换。

正式采集的列、视频键和同步参数以[灵巧手输入配置](../configs/input_schema.yaml)或[双轴腕部输入配置](../configs/input_schemas/ur5e_wrist_8dof.yaml)为准。前者记录 28 列，后者只记录机械臂和腕部的 8 列。对照[评测指南](evaluation.md)检查采集结果，再送去训练。
