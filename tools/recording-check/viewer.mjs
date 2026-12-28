const el = id => document.getElementById(id);
const tabs = document.querySelectorAll("[data-id]");
const cameraNames = { wrist: "腕部", primary: "主视角", secondary: "辅助" };
let selected = "wrist";
let current;
let fileName;
let result;
let mode;
let revision = 0;

function append(parent, tag, text, className) {
  const item = document.createElement(tag);
  if (text !== null) item.textContent = text;
  if (className) item.className = className;
  parent.append(item);
  return item;
}

function showColumns() {
  const key = el("feature").value;
  const expected = references[selected].features[key].names;
  const actual = current.features[key]?.names;
  const rows = el("fields");
  rows.replaceChildren();
  expected.forEach((name, i) => {
    const value = Array.isArray(actual) ? actual[i] : undefined;
    const row = append(rows, "tr", null, name === value ? "" : "warn");
    append(row, "td", i);
    append(row, "td", name);
    append(row, "td", show(value));
  });
}

function showLayout() {
  el("segments").replaceChildren();
  const field = el("feature").value;
  const profile = profiles[selected];
  const arm = field === "action" ? "末端目标速度" : "机械臂关节位置";
  const groups = selected === "wuji"
    ? [[arm, 6], ["WujiHand", 20], ["零占位", 2]]
    : [[arm, 6], ["双轴腕部", 2]];
  el("note").textContent = profile.subtitle + "。" + profile.note;
  if (field === "observation.tcp_pose") {
    groups.splice(0, groups.length, ["位置", 3], ["旋转矩阵第 1 列", 3], ["旋转矩阵第 2 列", 3]);
    el("note").textContent = "末端位姿共 9 列。前三列是基座坐标系中的位置，后六列按列保存旋转信息。";
  }
  let index = 0;
  for (const [label, size] of groups) {
    const item = append(el("segments"), "span", label);
    item.style.flex = Math.max(4, size) + " 1 auto";
    append(item, "small", "索引 " + index + "–" + (index + size - 1));
    index += size;
  }
  showColumns();
}

function showCameras() {
  const box = el("cameras");
  box.replaceChildren();
  let matched = 0;
  for (const camera of cameras[selected]) {
    const row = append(box, "div", null, "camera");
    const field = "features." + camera.key;
    const ok = !result.issues.some(item => item.field === field || item.field.startsWith(field + "."));
    append(row, "b", cameraNames[camera.role] || camera.role);
    append(row, "code", camera.key);
    append(row, "code", "→ " + camera.policy);
    append(row, "span", ok ? "一致" : "有差异", ok ? "" : "warn");
    if (ok) matched++;
  }
  el("cameraCount").textContent = matched + " / " + cameras[selected].length;
}

function render() {
  const profile = profiles[selected];
  result = compare(selected, references[selected], current);
  tabs.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.id === selected)));
  el("strategy").textContent = profile.strategy;
  el("origin").textContent = mode === "file" ? fileName
    : "合成示例 · " + (mode === "good" ? "标准记录" : "四处差异");
  el("reset").hidden = mode !== "file";
  el("title").textContent = result.ok ? "字段与所选布局一致" : "发现 " + result.issues.length + " 处差异";
  el("title").classList.toggle("warn", !result.ok);
  el("episodes").textContent = result.episodes ?? "—";
  el("frames").textContent = result.frames ?? "—";
  el("fps").textContent = result.fps === null ? "—" : result.fps + " FPS";
  const list = el("issues");
  list.hidden = result.ok;
  list.replaceChildren();
  if (!result.ok) {
    append(list, "h2", "需要复核的字段");
    for (const issue of result.issues) {
      const row = append(list, "div", null, "issue");
      append(row, "code", issue.field);
      append(row, "div", "期望 " + issue.expected + "，实际 " + issue.observed);
      append(row, "p", issue.suggestion);
    }
  }
  showLayout();
  showCameras();
}

function clearMessage() {
  el("error").textContent = "";
  el("error").hidden = true;
}

function example(kind) {
  revision++;
  mode = kind;
  current = kind === "good" ? references[selected] : mismatchExample(references[selected]);
  fileName = "";
  el("file").value = "";
  el("feature").value = "observation.state";
  clearMessage();
  render();
}

function error(message) {
  el("error").textContent = message + " 结果未更新，请重新选择文件。";
  el("error").hidden = false;
}

async function read(files) {
  const token = ++revision;
  clearMessage();
  if (files.length !== 1 || !/\.json$/i.test(files[0].name)) {
    error("请一次选择一个 JSON 文件。");
    return;
  }
  const file = files[0];
  try {
    const text = await file.text();
    if (token !== revision) return;
    const data = parseInfo(text);
    mode = "file";
    current = data;
    fileName = clean(file.name);
    el("feature").value = "observation.state";
    render();
  } catch (err) {
    if (token === revision) error(err.name === "Error" ? err.message : "无法读取所选文件。");
  }
}

tabs.forEach(button => button.addEventListener("click", () => {
  selected = button.dataset.id;
  if (mode === "file") render();
  else example(mode);
}));
el("good").addEventListener("click", () => example("good"));
el("bad").addEventListener("click", () => example("bad"));
el("reset").addEventListener("click", () => {
  example("good");
  el("open").focus();
});
el("open").addEventListener("click", () => el("file").click());
el("file").addEventListener("change", event => {
  if (event.target.files.length) read(event.target.files);
  event.target.value = "";
});
el("feature").addEventListener("change", showLayout);
for (const eventName of ["dragover", "drop"]) {
  document.addEventListener(eventName, event => {
    event.preventDefault();
    el("drop").classList.toggle("over", eventName === "dragover");
    if (event.type === "drop") read(event.dataTransfer.files);
  });
}
document.addEventListener("dragleave", event => {
  if (!event.relatedTarget) el("drop").classList.remove("over");
});
el("download").addEventListener("click", () => {
  const report = { ...result, source: mode === "file" ? "local" : "synthetic" };
  const blob = new Blob([JSON.stringify(report, null, 2) + "\n"], { type: "application/json" });
  const link = document.createElement("a");
  link.download = "slai-" + selected + "-check.json";
  link.href = URL.createObjectURL(blob);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
example("good");
