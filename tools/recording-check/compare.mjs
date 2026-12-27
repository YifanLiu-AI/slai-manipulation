// Pure metadata comparison for both Node and the standalone HTML file.
export const profiles = {
  wuji: {
    title: "UR5e + WujiHand",
    subtitle: "26 个实测通道 · 28 列",
    strategy: "ur5e_wujihand_26dof_collection",
    note: "最后两个腕部通道是零占位。要确认值是否始终为零，还需检查每一帧。",
  },
  wrist: {
    title: "UR5e + 双轴腕部",
    subtitle: "8 个实测通道 · 8 列",
    strategy: "ur5e_wrist_8dof_collection",
    note: "第 7、8 列是腕部 FE 和 RU。状态记录实测位置，动作记录目标位置。",
  },
};

const isMap = value => value !== null && typeof value === "object" && !Array.isArray(value);
const count = value => Number.isSafeInteger(value) && value > 0;
const clean = value => typeof value === "string"
  ? value.slice(0, 128).replace(/[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/g, "�")
  : "类型不符";

function show(value) {
  if (value === undefined) return "缺失";
  if (value === null) return "null";
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) {
    if (!value.length) return "[]";
    return value.slice(0, 6).map(item => typeof item === "number" ? String(item) : clean(item))
      .join(" × ") + (value.length > 6 ? " …" : "");
  }
  return clean(value);
}

function equalShape(got, wanted) {
  return Array.isArray(got) && got.length === wanted.length
    && wanted.every((size, index) => size === got[index]);
}

export function parseInfo(text) {
  let parsed;
  try {
    parsed = JSON.parse(text.replace(/^\uFEFF/, ""));
  } catch {
    throw new Error("JSON 格式有误，请选择未改动的 meta/info.json。");
  }
  if (!isMap(parsed) || !isMap(parsed.features)) {
    throw new Error("没有找到 features 对象。请选数据集的 meta/info.json。");
  }
  return parsed;
}

export function compare(profile, ref, actual) {
  if (!Object.hasOwn(profiles, profile)) throw new Error("请选择 wuji 或 wrist。");
  const issues = [];
  const add = (field, expected, observed, suggestion) => {
    issues.push({ field, expected: show(expected), observed: show(observed), suggestion });
  };
  for (const [key, hint] of [
    ["codebase_version", "先核对导出版本，检查是否选到了转换后的训练目录。"],
    ["robot_type", "向采集者确认当时启用的策略，再切换到对应布局。"],
    ["fps", "这里比较采集帧率，请核对原始录制频率和转换后的训练频率。"],
  ]) {
    if (actual[key] !== ref[key]) add(key, ref[key], actual[key], hint);
  }
  for (const key of ["total_episodes", "total_frames", "total_tasks"]) {
    if (!count(actual[key])) add(key, "正整数", actual[key], "确认写盘已结束，且已保存带有任务标签的示范。");
  }
  if (count(actual.total_frames) && count(actual.total_episodes)
      && actual.total_frames < actual.total_episodes) {
    add("total_frames", "至少与段数相同", actual.total_frames, "核对是否存在空段或中断的写盘。");
  }

  for (const [key, expected] of Object.entries(ref.features)) {
    const value = actual.features[key];
    const camera = expected.dtype === "video";
    const prefix = "features." + key;
    if (!isMap(value)) {
      add(prefix, camera ? "RGB 视频" : key, value, camera
        ? "检查采集时的相机映射，确认这路视频已经保存。"
        : "核对导出字段，不要用零填补未知的列。");
      continue;
    }
    if (value.dtype !== expected.dtype) {
      add(prefix + ".dtype", expected.dtype, value.dtype, "检查写入器的数据类型。");
    }
    if (!equalShape(value.shape, expected.shape)) {
      add(prefix + ".shape", expected.shape, value.shape, camera
        ? "按高、宽、通道核对相机配置。"
        : "核对采集策略和各通道占用的列数。");
    }
    if (camera && value.info?.is_depth_map !== false) {
      add(prefix + ".info.is_depth_map", false, value.info?.is_depth_map, "确认本路保存 RGB 图像并标明类型。");
    }
    if (expected.names === null) {
      if (value.names != null) add(prefix + ".names", null, value.names, "核对标准索引字段。");
      continue;
    }
    if (!Array.isArray(value.names) || value.names.length !== expected.names.length) {
      add(prefix + ".names", expected.names.length + " 个名称",
        Array.isArray(value.names) ? value.names.length + " 个名称" : value.names,
        "检查写入字段名的步骤。只有宽度无法确定列顺序。");
      continue;
    }
    expected.names.forEach((name, index) => {
      if (value.names[index] !== name) {
        add(prefix + ".names[" + index + "]", name, value.names[index], camera
          ? "核对高度、宽度和通道的排列。"
          : "对照采集时的列顺序，核实数值和列名是否一一对应。");
      }
    });
  }
  const extra = Object.keys(actual.features).filter(key => !Object.hasOwn(ref.features, key));
  if (extra.length) {
    add("features", "匹配当前布局", "多出 " + extra.length + " 项，如 " + clean(extra[0]),
      "确认额外通道的来源。自定义布局可直接用对应写入器核对。");
  }
  return {
    profile,
    ok: issues.length === 0,
    episodes: count(actual.total_episodes) ? actual.total_episodes : null,
    frames: count(actual.total_frames) ? actual.total_frames : null,
    fps: count(actual.fps) ? actual.fps : null,
    issues,
  };
}

export function summarize(result) {
  const profile = profiles[result.profile];
  const lines = [
    (result.ok ? "字段一致" : "差异 " + result.issues.length + " 处") + " · " + profile.title,
    (result.episodes ?? "—") + " 段 · " + (result.frames ?? "—")
      + " 帧 · " + (result.fps ?? "—") + " FPS",
    profile.note,
  ];
  for (const issue of result.issues) {
    lines.push(issue.field + "  期望 " + issue.expected + "，实际 " + issue.observed);
    lines.push("  " + issue.suggestion);
  }
  lines.push("只比较元数据。交付前还要检查真实帧、视频和任务标签。");
  return lines.join("\n");
}

export function mismatchExample(ref) {
  const demo = structuredClone(ref);
  demo.fps = 15;
  const columns = demo.features["observation.state"].names;
  [columns[6], columns[7]] = [columns[7], columns[6]];
  delete demo.features["observation.images.d405_rgb"];
  return demo;
}
