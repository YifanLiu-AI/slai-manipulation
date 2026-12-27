import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { compare, mismatchExample, parseInfo, summarize } from "../tools/recording-check/compare.mjs";

const cli = fileURLToPath(new URL("../tools/recording-check/cli.mjs", import.meta.url));
const sample = id => fileURLToPath(new URL("../examples/recordings/" + id + "/meta/info.json", import.meta.url));
const data = id => parseInfo(readFileSync(sample(id), "utf8"));
const references = JSON.parse(readFileSync(new URL("../tools/recording-check/references.json", import.meta.url)));
const invoke = (...args) => spawnSync(process.execPath, [cli, ...args], { encoding: "utf8" });
const report = (info, id = "wrist") => compare(id, references[id], info);

for (const [id, dof] of [["wrist", 8], ["wuji", 28]]) {
  test(id + " accepts a complete capture with different counts", () => {
    const example = data(id);
    assert.equal(example.features["observation.state"].shape[0], dof);
    assert.equal(example.features.action.shape[0], dof);
    example.total_frames = 7285;
    example.total_episodes = 41;
    example.features["observation.images.d405_rgb"].info["video.codec"] = "h264";
    const result = report(example, id);
    assert.ok(result.ok);
    assert.equal(result.frames, 7285);
  });

  test(id + " identifies each mismatch without changing the source", () => {
    const spec = references[id];
    const original = JSON.stringify(spec);
    const wrong = mismatchExample(spec);
    const before = JSON.stringify(wrong);
    const result = report(wrong, id);
    assert.deepEqual(result.issues.map(row => row.field), [
      "fps", "features.observation.images.d405_rgb",
      "features.observation.state.names[6]", "features.observation.state.names[7]",
    ]);
    assert.equal(result.ok, false);
    assert.match(summarize(result), /差异 4 处/);
    assert.equal(JSON.stringify(wrong), before);
    assert.equal(JSON.stringify(spec), original);
  });
}

test("rejects a different recording strategy", () => {
  const result = report(data("wuji"));
  assert.ok(result.issues.some(item => item.field === "robot_type"));
  assert.ok(result.issues.some(item => item.field === "features.action.shape"));
});

test("same width cannot hide a different 28-column order", () => {
  const info = data("wuji");
  const names = info.features["observation.state"].names;
  names.splice(6, 0, ...names.splice(-2));
  const result = report(info, "wuji");
  assert.equal(result.issues[0].field, "features.observation.state.names[6]");
  assert.equal(result.issues[0].observed, "wrist_pitch_joint.position");
});

test("does not guess the names of an unnamed vector", () => {
  const info = data("wrist");
  info.features.action.names = null;
  assert.equal(report(info).issues[0].field, "features.action.names");
});

test("checks the consecutive rotation columns", () => {
  const info = data("wrist");
  const names = info.features["observation.tcp_pose"].names;
  [names[4], names[6]] = [names[6], names[4]];
  assert.equal(report(info).issues.length, 2);
});

test("RGB shape, depth flags, standard fields and extra features are checked", () => {
  const info = data("wrist");
  const camera = info.features["observation.images.d405_rgb"];
  camera.shape = [640, 480, 3];
  camera.info.is_depth_map = true;
  info.features.timestamp.dtype = "int32";
  info.features.additional = {};
  const keys = report(info).issues.map(issue => issue.field);
  assert.deepEqual(keys, [
    "features.observation.images.d405_rgb.shape",
    "features.observation.images.d405_rgb.info.is_depth_map",
    "features.timestamp.dtype", "features",
  ]);
});

test("empty or inconsistent counts and unsupported versions cannot pass", () => {
  for (const patch of [
    { total_frames: 0 }, { total_frames: 1 }, { total_frames: 8.5 }, { total_tasks: -1 },
    { total_episodes: "4" }, { total_episodes: true }, { codebase_version: "v2.1" },
  ]) {
    assert.equal(report({ ...data("wrist"), ...patch }).ok, false);
  }
});

test("malformed JSON and wrong document types get clear errors", () => {
  for (const input of ["", "{!", "null", "[]", "{}", '{"features":[]}']) {
    assert.throws(() => parseInfo(input), /meta\/info\.json/);
  }
  assert.ok(report(parseInfo("\uFEFF" + JSON.stringify(data("wrist")))).ok);
});

test("CLI accepts a file or directory, and does not modify its input", () => {
  const path = sample("wrist");
  const original = readFileSync(path);
  const result = invoke("wrist", path, "--json");
  assert.equal(result.status, 0);
  assert.deepEqual(JSON.parse(result.stdout), report(data("wrist")));
  const dir = fileURLToPath(new URL("../examples/recordings/wrist", import.meta.url));
  assert.equal(invoke("wrist", dir).status, 0);
  assert.deepEqual(readFileSync(path), original);
});

test("CLI separates field mismatches from usage errors", () => {
  const demo = invoke("wrist", "--demo", "--json");
  assert.equal(demo.status, 1);
  assert.equal(JSON.parse(demo.stdout).issues.length, 4);
  assert.equal(invoke("wuji", sample("wrist")).status, 1);
  assert.equal(invoke("wrist", sample("wrist"), "--demo").status, 2);
  assert.equal(invoke("toString", "--demo").status, 2);
  assert.equal(invoke("wrist", sample("wrist") + ".missing").status, 2);
  assert.equal(invoke("--help").status, 0);
});

test("the standalone page contains self-contained, syntactically valid code", () => {
  const page = readFileSync(new URL("../RecordingCheck.html", import.meta.url), "utf8");
  const code = page.match(/<script type="module">([\s\S]+?)<\/script>/)?.[1];
  assert.ok(code);
  assert.match(page, /default-src 'none'/);
  assert.doesNotMatch(page, /<script[^>]* src=|<link[^>]* href=|\.innerHTML\s*=/);
  const parsed = spawnSync(process.execPath, ["--input-type=module", "--check"], {
    encoding: "utf8", input: code,
  });
  assert.equal(parsed.status, 0, parsed.stderr);
});
