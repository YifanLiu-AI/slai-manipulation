import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { test } from "node:test";
import { runInNewContext } from "node:vm";

const read = name => readFileSync(new URL("../src/slai_mi/ui/" + name, import.meta.url), "utf8");
const dashboard = read("static/index.html");
const script = read("static/app.js");
const viewer = read("pose_hub/static/viewer.html");
const moduleScript = viewer.match(/<script type="module">([\s\S]+?)<\/script>/)[1];

test("dashboard and Pose Hub scripts parse without fetching devices or modules", () => {
  for (const source of [script, moduleScript]) {
    const check = spawnSync(process.execPath, ["--check", "--input-type=module"], {
      input: source, encoding: "utf8",
    });
    assert.equal(check.status, 0, check.stderr);
  }
  for (const page of [dashboard, viewer]) {
    assert.doesNotMatch(page, /<svg|\.svg\b/);
    assert.match(page, /name="color-scheme" content="light dark"/);
    const ids = [...page.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
    assert.equal(new Set(ids).size, ids.length);
  }
});

test("all six axes and fifteen physical keys handle aliases and invalid input", () => {
  const axes = [...dashboard.matchAll(/data-axis="(\d)"/g)].map(([,axis]) => {
    const node = {dataset: {axis}, value: ""};
    node.querySelector = () => node;
    return node;
  });
  const buttons = [...dashboard.matchAll(/data-button="(\w+)"/g)].map(([,button]) => {
    const node = {dataset: {button}};
    node.querySelector = () => node;
    return node;
  });
  const nodes = {};
  const document = {
    querySelectorAll: sel => sel === "[data-axis]" ? axes : buttons,
    getElementById: id => nodes[id] ??= {classList: {toggle() {}}},
    querySelector: () => ({dataset: {}}),
  };
  const context = {document};
  const bindings = script.slice(script.indexOf("const mouseAliases"), script.indexOf("function showPanel"));
  runInNewContext(script.slice(0, script.indexOf("function sortedCameras")) + bindings, context);
  const state = {connected: true, valid: true, motion: [1,-1,0,.25,-.1,.75],
    buttons: {top: true, r: true, f: true, roll: true, lock: true, menu: false}};
  context.renderMouse(state);
  assert.deepEqual(axes.map(axis => axis.value), ["1.00","-1.00","0.00","0.25","-0.10","0.75"]);
  assert.equal(buttons.length, 15);
  assert.deepEqual(buttons.filter(b => b.dataset.pressed === "true").map(b => b.dataset.button).sort(),
    ["front", "rear", "roll_cw", "rotation_lock", "t"]);
  context.renderMouse({...state, valid: false});
  assert.ok(axes.every(axis => axis.value === "—"));
  assert.ok(buttons.every(button => button.dataset.pressed === "unknown"));
});

test("incoming phone frames skip robot-only calibration without a phone origin", () => {
  const source = moduleScript.slice(moduleScript.indexOf("function processCalibration("),
    moduleScript.indexOf("function eulerXYZDegrees("));
  const context = {calibration: {mode: "robot", phase: "robot", origin: null}};
  runInNewContext(source, context);
  assert.doesNotThrow(() => context.processCalibration({}));
});
