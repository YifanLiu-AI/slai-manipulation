# 回看示范，评估策略

录完先确认抓取、移动和放开都拍到了，再检查数据文件。训练后用同一段示范比较模型预测和实际操作。最后回到原工位，在相同条件下统计任务结果。

[采集操作](operations.md) · [数据列和相机](configuration.md) · [离线推理与部署](pi05.md) · [评测命令源码](../src/slai_mi/apps/evaluate.py)

## 1. 录了几段，留下几段

在采集主机上用 `uv run --locked slai-collection-ui --host 127.0.0.1 --port 8080` 启动本地监控台。打开 [127.0.0.1:8080](http://127.0.0.1:8080/)，核对尝试、保存和丢弃的段数。找到对应的 `data/lerobot/` 目录。

回放 `videos/` 中的主视角、腕部、辅助视角视频。选同一次抓取，对齐任务和时间戳，查看手部是否遮挡目标、抓取是否完整、归零是否录到结尾。对照 `data/` 中的状态与动作，注意区分实测位置和目标速度。整份数据集连同 `meta/` 一起保存。

## 2. 文件能否送去训练

把示例中的 `my_dataset` 换成已封存的采集目录。使用装有当前项目、LeRobot v3、PyAV 和 PyArrow 的采集环境。在仓库根目录运行命令，终端和输出文件都会得到 JSON 结果。

```bash
.venv-lerobot-v3/bin/python -m slai_mi.apps.evaluate dataset \
  data/lerobot/my_dataset --output reports/dataset.json
```

命令读取 `meta/robot_teleoperation_contract.json`，按采集方式检查。

| 采集方式 | 程序检查 | 需要回看 |
| --- | --- | --- |
| UR5e + WujiHand | 数据说明、视频、Parquet 列类型、有限数值、时间戳、连续帧索引 | 三路视角、任务标签、手势是否跟上抓放。末尾两列腕部值应为零 |
| UR5e + 双轴腕部 | 策略对应的字段定义、元数据、视频尺寸及首帧解码 | 手腕真实运动时，最后两列 FE/RU 的实测角与目标角是否随动作变化 |

自定义腕部输入可加 `--schema path/to/schema.yaml`。检查失败时先对照本次采集使用的 [WujiHand](../configs/input_schema.yaml) 或[腕部输入配置](../configs/input_schemas/ur5e_wrist_8dof.yaml)，确认目录、相机角色和数据版本正确。

## 3. 策略会发出怎样的动作

[用已录制的一帧做离线推理](pi05.md)可以查看输入形状和预测动作。要比较整段预测，请自行准备已按帧对齐的 `predictions.npz`，包含同形状的 `predicted` 和 `target`，以及给出每个动作分量尺度的一维 `ranges`。数组最后一维为动作维度。评估可控关节时，将兼容占位列和模型填充列从三组输入中同步剔除。

```bash
uv run --locked slai-evaluate actions predictions.npz --output reports/actions.json
```

先看 `finite`，再看平均绝对误差 `mae` 和归一化误差 `normalized_mae`。默认前六列归入 `arm_mae`，其余列归入 `hand_mae`。对双轴腕部，后一项对应 FE/RU 两个分量。比较模型时应使用相同列、相同单位和相同测试示范。

## 4. 相机位置或光照变了吗

**相机标定**　在装有 OpenCV 的环境中准备 `landmarks.json`，包含内参 `intrinsics`（`fx`、`fy`、`cx`、`cy`）、至少四组对应的 `world_points`（N × 3）和 `image_points`（N × 2）。可选 `weights` 必须为正。查看 `pixel_errors` 和加权重投影误差 `weighted_rmse_px`。

```bash
uv run --locked slai-evaluate camera landmarks.json --output reports/camera.json
```

**真实与仿真图像**　两份 NPZ 各提供一个 `images` 数组，格式为 N × H × W × 3 的 RGB `uint8`。先按策略看到的尺寸和方式处理图像。通道与亮度直方图可帮助定位曝光、颜色和场景差异。

```bash
uv run --locked slai-evaluate domain-gap real.npz sim.npz --output reports/domain.json
```

## 5. 真机完成任务了吗

以方块入盒为例，事先约定成功条件，现场逐次记录检查点、起始摆放、是否抓住、是否在盒内放开、人工介入和失败原因。用完成次数除以总试次，连同分子和分母一起报告。把抓空、掉落、放偏对应的帧和任务配置保留下来，下一轮优先补录这些情形。

---

**手里只有一份元数据？** 可以用[离线页面](../RecordingCheck.html)或[命令行辅助检查器](recording-check.md)核对 `meta/info.json` 中的字段、形状、帧率和相机信息。视频解码和时间戳验收需要整份录制数据。
