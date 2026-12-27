#!/usr/bin/env node
import { readFile, stat } from "node:fs/promises";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { compare, mismatchExample, parseInfo, profiles, summarize } from "./compare.mjs";

const help = `用法
  node tools/recording-check/cli.mjs <wuji|wrist> <数据集目录或 info.json> [--json]
  node tools/recording-check/cli.mjs <wuji|wrist> --demo [--json]

wuji   UR5e + WujiHand，文件包含两个腕部零占位
wrist  UR5e + 双轴腕部，文件包含 FE 和 RU 实测位置
--demo 演示两列错位、缺少腕部视频和采集帧率不符

退出码 0 字段一致，1 发现差异，2 输入或读取错误。`;

try {
  const { values, positionals } = parseArgs({ allowPositionals: true, options: {
    json: { type: "boolean" },
    demo: { type: "boolean" },
    help: { type: "boolean", short: "h" },
  } });
  if (values.help) {
    console.log(help);
  } else {
    const [profile, source] = positionals;
    if (positionals.length !== (values.demo ? 1 : 2)
        || !Object.hasOwn(profiles, profile) || (!values.demo && !source)) {
      throw new Error(help);
    }

    const url = new URL("./references.json", import.meta.url);
    const ref = JSON.parse(await readFile(url, "utf8"))[profile];
    let info;
    if (values.demo) {
      info = mismatchExample(ref);
    } else {
      const file = (await stat(source)).isDirectory() ? join(source, "meta", "info.json") : source;
      if (!(await stat(file)).isFile()) throw new Error("请选择普通 JSON 文件。");
      info = parseInfo(await readFile(file, "utf8"));
    }
    const result = compare(profile, ref, info);
    console.log(values.json ? JSON.stringify(result, null, 2) : summarize(result));
    process.exitCode = result.ok ? 0 : 1;
  }
} catch (error) {
  console.error("读取失败 · " + (error.code === "ENOENT"
    ? "找不到元数据或内置示例，请检查数据集根目录、meta/info.json 和项目示例。"
    : error.message));
  process.exitCode = 2;
}
