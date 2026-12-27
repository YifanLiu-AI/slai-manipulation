# Evaluation

The evaluation package keeps offline measurement independent from robot control and model
serving. Reports are JSON, so experiments can archive and compare them without importing a
training framework.

## Check a recording before transferring videos

Download [RecordingCheck.html](../RecordingCheck.html), open it locally, select the recording
strategy and drop the dataset's `meta/info.json` onto the page. The offline viewer and the
[command line](recording-check.md) compare field names, shapes, frame rate and RGB camera metadata.
The full dataset check below also needs the recordings and their contract manifest.

## Action predictions

Create an NPZ file with matching `predicted` and `target` arrays and a one-dimensional `ranges`
array. The last dimension is the action dimension.

```bash
uv run slai-evaluate actions predictions.npz --output reports/actions.json
```

## Visual domain gap

Each NPZ input contains an `images` array with shape `N x H x W x 3`, uint8 RGB. Images should
already be decoded and resized exactly as the policy sees them. The report compares channel and
luminance histograms. Use this comparison to investigate visual differences. Measure task success separately.

```bash
uv run slai-evaluate domain-gap real.npz sim.npz --output reports/domain.json
```

## Camera landmarks

Camera input JSON contains `intrinsics` (`fx`, `fy`, `cx`, `cy`), `world_points` (`N x 3`),
`image_points` (`N x 2`), and optional positive `weights`. At least four correspondences are
required. This command requires OpenCV in the runtime environment.

```bash
uv run slai-evaluate camera landmarks.json --output reports/camera.json
```

## LeRobot v3 validation

From the repository root, use the recording environment with PyAV and, for WujiHand, PyArrow.
Replace `my_dataset` with the directory of a finalized recording.

```bash
slai-evaluate dataset data/lerobot/my_dataset
```

The [evaluation command](../src/slai_mi/apps/evaluate.py) reads
`meta/robot_teleoperation_contract.json`. The wrist strategy checks the configured manifest,
metadata, video dimensions and first decodable frames. For a custom wrist configuration, pass
`--schema path/to/schema.yaml`. The WujiHand strategy also checks Parquet column types, finite
values, timestamps and contiguous frame indices. Inspect task labels and camera placement before
you use a recording for training.
