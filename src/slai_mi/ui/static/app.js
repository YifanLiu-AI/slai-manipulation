const CAMERA_ORDER = ["secondary", "primary", "wrist"];
const CAMERA_LABELS = {
  secondary: "CAM 01 - LEFT",
  primary: "CAM 00 - CENTER MAIN",
  wrist: "CAM 02 - RIGHT",
};
const cameraFigures = new Map();
const cameraPreviews = new Map();

function text(node, value) {
  if (node.textContent !== value) node.textContent = value;
}

function hasNumber(value) {
  return value != null && value !== "" && Number.isFinite(Number(value));
}

function sortedCameras(cameras) {
  return [...cameras].sort((left, right) => {
    const leftIndex = CAMERA_ORDER.indexOf(left.key);
    const rightIndex = CAMERA_ORDER.indexOf(right.key);
    return (leftIndex < 0 ? 99 : leftIndex) - (rightIndex < 0 ? 99 : rightIndex);
  });
}

function ensureCameras(cameras) {
  const grid = document.getElementById("camera-grid");
  const template = document.getElementById("camera-template");
  const notice = document.getElementById("camera-notice");
  grid.hidden = !cameras.length;
  notice.hidden = Boolean(cameras.length);
  if (!cameras.length) text(notice, "未配置相机");
  for (const camera of sortedCameras(cameras)) {
    let figure = cameraFigures.get(camera.key);
    if (!figure) {
      figure = template.content.firstElementChild.cloneNode(true);
      figure.dataset.camera = camera.key;
      const image = figure.querySelector("img");
      image.dataset.camera = camera.key;
      image.alt = `${CAMERA_LABELS[camera.key] || camera.label || camera.key} live RGB feed`;
      figure.querySelector("video").setAttribute("aria-label", image.alt);
      grid.appendChild(figure);
      cameraFigures.set(camera.key, figure);
      cameraPreviews.set(camera.key, createCameraPreview(figure));
    }
    text(figure.querySelector(".camera-label"),
      CAMERA_LABELS[camera.key] || camera.label || camera.role || camera.key);
  }
  for (const [key, figure] of cameraFigures) {
    if (!cameras.some((camera) => camera.key === key)) {
      cameraPreviews.get(key)?.stop();
      cameraPreviews.delete(key);
      figure.remove();
      cameraFigures.delete(key);
    }
  }
  const orderedFigures = sortedCameras(cameras)
    .map((camera) => cameraFigures.get(camera.key))
    .filter(Boolean);
  const currentFigures = [...grid.children];
  if (orderedFigures.some((figure, index) => currentFigures[index] !== figure)) {
    grid.replaceChildren(...orderedFigures);
  }
}

function whepUrl(role) {
  const encoded = encodeURIComponent(role);
  if (window.location.hostname === "record.leai.me") {
    return `/${encoded}/whep`;
  }
  const host = window.location.hostname.includes(":") && !window.location.hostname.startsWith("[")
    ? `[${window.location.hostname}]`
    : window.location.hostname;
  return `${window.location.protocol}//${host}:8889/${encoded}/whep`;
}

function isLanPage() {
  const host = window.location.hostname;
  if (host === "localhost" || host === "::1" || host === "[::1]" || host.startsWith("127.")) return true;
  if (host.startsWith("10.") || host.startsWith("192.168.")) return true;
  const match = host.match(/^172\.(\d+)\./);
  return Boolean(match && Number(match[1]) >= 16 && Number(match[1]) <= 31);
}

function createCameraPreview(figure) {
  const image = figure.querySelector("img");
  const video = figure.querySelector("video");
  const role = image.dataset.camera;
  let peer = null;
  let request = null;
  let retryTimer = null;
  let snapshotTimer = null;
  let snapshotProbe = null;
  let retryDelay = 250;
  let stopped = true;
  let generation = 0;

  const setFrame = (visible, webrtc) => {
    figure.dataset.frame = String(visible);
    figure.dataset.webrtc = String(webrtc);
    text(figure.querySelector(".camera-source"), !visible ? "" : webrtc ? "WebRTC" : "JPEG 快照");
  };
  const showFallback = () => {
    setFrame(Boolean(image.complete && image.naturalWidth > 0), false);
  };
  const loadSnapshot = () => {
    if (stopped || document.hidden || snapshotProbe != null || figure.dataset.webrtc === "true") return;
    const probe = new Image();
    snapshotProbe = probe;
    probe.addEventListener("load", () => {
      if (snapshotProbe !== probe) return;
      snapshotProbe = null;
      image.src = probe.src;
    });
    probe.addEventListener("error", () => {
      if (snapshotProbe !== probe) return;
      snapshotProbe = null;
      showFallback();
      scheduleSnapshot();
    });
    probe.src = `/api/cameras/${encodeURIComponent(role)}/frame.jpg?t=${Date.now()}`;
  };
  const scheduleRetry = () => {
    if (stopped || document.hidden || retryTimer != null) return;
    const delay = retryDelay;
    retryDelay = Math.min(retryDelay * 2, 2000);
    retryTimer = window.setTimeout(() => {
      retryTimer = null;
      connectWebRTC();
    }, delay);
  };
  const scheduleSnapshot = () => {
    if (stopped || document.hidden || snapshotTimer != null || figure.dataset.webrtc === "true") return;
    snapshotTimer = window.setTimeout(() => {
      snapshotTimer = null;
      loadSnapshot();
    }, 250);
  };
  const closePeer = () => {
    generation += 1;
    request?.abort();
    request = null;
    if (peer) {
      peer.onconnectionstatechange = null;
      peer.close();
      peer = null;
    }
    video.onloadedmetadata = null;
    video.onplaying = null;
    video.srcObject = null;
  };
  const connectWebRTC = async () => {
    if (stopped || document.hidden) return;
    closePeer();
    const currentGeneration = generation;
    if (!("RTCPeerConnection" in window)) {
      loadSnapshot();
      return;
    }
    try {
      const connection = new RTCPeerConnection({
        iceServers: isLanPage() ? [] : [{urls: "stun:stun.l.google.com:19302"}],
      });
      peer = connection;
      const showDecodedFrame = () => {
        const showVideo = () => {
          if (stopped || currentGeneration !== generation) return;
          retryDelay = 250;
          setFrame(true, true);
        };
        if ("requestVideoFrameCallback" in video) {
          video.requestVideoFrameCallback(showVideo);
        } else {
          showVideo();
        }
      };
      const startPlayback = () => {
        video.play().then(showDecodedFrame).catch(() => {});
      };
      video.onloadedmetadata = startPlayback;
      video.onplaying = showDecodedFrame;
      connection.addTransceiver("video", {direction: "recvonly"});
      connection.ontrack = (event) => {
        if (currentGeneration === generation && event.streams[0]) video.srcObject = event.streams[0];
      };
      connection.onconnectionstatechange = () => {
        if (peer === connection && ["failed", "disconnected", "closed"].includes(connection.connectionState)) {
          showFallback();
          loadSnapshot();
          scheduleRetry();
        }
      };
      const offer = await connection.createOffer();
      await connection.setLocalDescription(offer);
      await new Promise((resolve) => {
        if (connection.iceGatheringState === "complete") return resolve();
        const done = () => {
          if (connection.iceGatheringState === "complete") {
            connection.removeEventListener("icegatheringstatechange", done);
            resolve();
          }
        };
        connection.addEventListener("icegatheringstatechange", done);
        window.setTimeout(resolve, isLanPage() ? 350 : 1500);
      });
      if (currentGeneration !== generation) return;
      const controller = new AbortController();
      request = controller;
      const response = await fetch(whepUrl(role), {
        method: "POST",
        headers: {"Content-Type": "application/sdp"},
        body: connection.localDescription.sdp,
        signal: controller.signal,
      });
      if (request === controller) request = null;
      if (currentGeneration !== generation) return;
      if (!response.ok) throw new Error(`WHEP HTTP ${response.status}`);
      await connection.setRemoteDescription({type: "answer", sdp: await response.text()});
      if (video.readyState >= 1) startPlayback();
    } catch (_) {
      if (stopped || document.hidden || currentGeneration !== generation) return;
      closePeer();
      showFallback();
      loadSnapshot();
      scheduleRetry();
    }
  };
  image.addEventListener("load", () => {
    if (snapshotTimer != null) {
      window.clearTimeout(snapshotTimer);
      snapshotTimer = null;
    }
    if (!stopped && figure.dataset.webrtc !== "true") {
      setFrame(true, false);
      scheduleSnapshot();
    }
  });
  image.addEventListener("error", () => {
    if (stopped || figure.dataset.webrtc === "true") return;
    setFrame(false, false);
    scheduleSnapshot();
  });
  video.addEventListener("error", () => {
    if (stopped) return;
    showFallback();
    loadSnapshot();
    scheduleRetry();
  });

  return {
    start() {
      if (!stopped || document.hidden || figure.dataset.connected !== "true") return;
      stopped = false;
      retryDelay = 250;
      loadSnapshot();
      connectWebRTC();
    },
    stop() {
      if (stopped) return;
      stopped = true;
      if (retryTimer != null) window.clearTimeout(retryTimer);
      if (snapshotTimer != null) window.clearTimeout(snapshotTimer);
      retryTimer = null;
      snapshotTimer = null;
      snapshotProbe = null;
      closePeer();
      setFrame(false, false);
    },
  };
}

function renderCameraStatus(cameras) {
  ensureCameras(cameras);
  let onlineCount = 0;
  for (const camera of cameras) {
    const figure = cameraFigures.get(camera.key);
    const connected = Boolean(camera.connected);
    const online = Boolean(connected && camera.valid && hasNumber(camera.age_ms));
    if (online) onlineCount++;
    figure.dataset.connected = String(connected);
    figure.dataset.online = String(online);
    figure.dataset.slow = String(online && Number(camera.age_ms) >= 100);
    const preview = cameraPreviews.get(camera.key);
    if (connected) preview.start();
    else preview.stop();
    text(figure.querySelector(".camera-latency"), online
      ? `延迟 ${Number(camera.age_ms).toFixed(0)} ms`
      : connected ? "数据无效" : "离线");
    const resolution = Array.isArray(camera.resolution) ? camera.resolution.join(" × ") : "—";
    const fps = hasNumber(camera.fps) ? Number(camera.fps).toFixed(0) + " fps" : "—";
    text(figure.querySelector(".camera-format"), `${resolution} · ${fps}`);
    text(figure.querySelector(".camera-empty"), camera.error || (connected ? "等待画面" : "未连接"));
  }
  const system = document.getElementById("system-label");
  system.dataset.offline = "false";
  text(system, cameras.length ? `相机 ${onlineCount} / ${cameras.length} 在线` : "监控已连接");
}

function eventTime(value) {
  const text = String(value || "--:--:--");
  if (text.includes("T")) return text.split("T")[1].slice(0, 12);
  return text.slice(-12);
}

function renderEvents(events) {
  const list = document.querySelector(".event-list");
  const shouldFollow = list.scrollHeight - list.scrollTop - list.clientHeight < 24;
  if (!events.length) {
    const empty = document.createElement("div");
    empty.className = "event empty";
    empty.textContent = "暂无采集事件";
    list.replaceChildren(empty);
    return;
  }
  list.replaceChildren(...events.map((event) => {
    const row = document.createElement("div");
    row.className = "event";
    row.dataset.level = event.level || "info";
    const timestamp = document.createElement("span");
    timestamp.className = "event-time";
    timestamp.textContent = eventTime(event.time);
    const level = document.createElement("span");
    level.className = "event-level";
    level.textContent = [...new Set([event.level || "info", event.code].filter(Boolean))].join(" · ");
    const message = document.createElement("span");
    message.className = "event-message";
    message.textContent = event.message || "";
    row.append(timestamp, level, message);
    return row;
  }));
  if (shouldFollow) list.scrollTop = list.scrollHeight;
}

function metricValue(value) {
  return hasNumber(value) ? String(Number(value)) : "—";
}

function historyTime(value) {
  if (value == null) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value || "—");
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date);
}

function renderCollectionHistory(history) {
  const retrying = document.activeElement === document.getElementById("retry-history");
  document.getElementById("history-error").hidden = true;
  if (retrying) document.querySelector(".history-list").focus({preventScroll: true});
  const summary = history.summary || {};
  const taskId = String(summary.task_id || summary.task || "DATASET");
  document.getElementById("collection-task").textContent = taskId.toUpperCase();
  document.getElementById("collection-task").title = String(summary.task || taskId);
  document.getElementById("collection-dataset").textContent = summary.dataset || "data/lerobot";
  document.getElementById("metric-saved").textContent = metricValue(summary.saved);
  document.getElementById("metric-attempts").textContent = metricValue(summary.attempts);
  document.getElementById("metric-discarded").textContent = metricValue(summary.discarded);
  document.getElementById("metric-history-saved").textContent = metricValue(summary.history_saved);

  const list = document.querySelector(".history-list");
  const sessions = Array.isArray(history.sessions) ? history.sessions : [];
  if (!sessions.length) {
    const empty = document.createElement("div");
    empty.className = "history-row empty";
    empty.textContent = "data/lerobot 中还没有可显示的数据集";
    list.replaceChildren(empty);
    return;
  }
  list.replaceChildren(...sessions.map((session) => {
    const row = document.createElement("div");
    row.className = "history-row";
    row.title = session.dataset_path || session.dataset || "";
    const values = [
      historyTime(session.time),
      session.task || "—",
      metricValue(session.attempts),
      metricValue(session.saved),
      metricValue(session.discarded),
      session.dataset || "—",
    ];
    const labels = ["时间", "Task", "尝试", "保存", "丢弃", "数据集"];
    for (const [index, value] of values.entries()) {
      const cell = document.createElement("span");
      cell.dataset.label = labels[index];
      cell.textContent = value;
      row.appendChild(cell);
    }
    return row;
  }));
}

let historyRequest = null;
let hasHistory = false;
let historyRetryTimer = null;

async function refreshCollectionHistory() {
  if (historyRequest) return historyRequest;
  if (historyRetryTimer != null) {
    window.clearTimeout(historyRetryTimer);
    historyRetryTimer = null;
  }
  historyRequest = fetch("/api/collection-history", {cache: "no-store"})
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((history) => {
      renderCollectionHistory(history);
      hasHistory = true;
    })
    .catch((error) => {
      if (!hasHistory) {
        text(document.getElementById("collection-dataset"), "data/lerobot 读取失败");
        document.querySelector(".history-list").replaceChildren();
      }
      const reason = error.message.startsWith("HTTP ") ? error.message : "无法读取数据";
      const stale = hasHistory ? "，保留上次结果" : "";
      text(document.getElementById("history-failure"), `历史记录暂不可用（${reason}）${stale}，正在重试`);
      document.getElementById("history-error").hidden = false;
      historyRetryTimer = window.setTimeout(refreshCollectionHistory, 2000);
    })
    .finally(() => { historyRequest = null; });
  return historyRequest;
}

let lastEventSignature = "";
let previousCollectionActive = null;

function renderRecordingStatus(status) {
  const indicator = document.querySelector(".record-indicator");
  indicator.dataset.state = status.phase || "starting";
  const episode = status.episode || {};
  const detail = status.recording
    ? `${episode.valid_frames || 0} 帧 · ${Number(episode.elapsed_s || 0).toFixed(1)} 秒`
    : (status.can_record ? "等待 MENU" : "");
  document.getElementById("record-label").textContent = detail
    ? `${status.phase_label || "准备中"} · ${detail}`
    : (status.phase_label || "准备中");
  renderTemperature(status.temperature || {});
  const events = Array.isArray(status.events) ? [...status.events].reverse() : [];
  const signature = JSON.stringify(events);
  if (lastEventSignature !== signature) {
    renderEvents(events);
    lastEventSignature = signature;
  }
}

function renderTemperature(temperature) {
  const box = document.querySelector(".temperature-status");
  const maximum = Number(temperature.max_c);
  const available = Boolean(temperature.available && hasNumber(temperature.max_c));
  const level = available ? String(temperature.level || "normal") : "unknown";
  box.dataset.available = String(available);
  box.dataset.level = level;
  box.querySelector("strong").textContent = available ? `${maximum.toFixed(1)}°C` : "--";

  const values = Array.isArray(temperature.values)
    ? temperature.values.filter(hasNumber).map(Number)
    : [];
  if (!available) {
    text(document.getElementById("temperature-label"), "");
    text(document.getElementById("temperature-detail"), "");
    return;
  }
  const minimum = values.length ? Math.min(...values) : maximum;
  const levelName = {warning: "警告", critical: "临界", limit: "超限", error: "异常"};
  text(document.getElementById("temperature-label"), levelName[level] || "");
  const warning = hasNumber(temperature.warning_c) ? Number(temperature.warning_c) : NaN;
  const threshold = Number.isFinite(warning) ? ` · warning ${warning.toFixed(0)}°C` : "";
  document.getElementById("temperature-detail").textContent = `${values.length || "—"} joints · ${minimum.toFixed(1)}–${maximum.toFixed(1)}°C${threshold}`;
}

function renderDevices(devices) {
  const names = {ur5: "UR5", wuji: "WujiHand", wrist: "Wrist"};
  const labels = {active: "ON", inactive: "OFF", starting: "STARTING", error: "ERROR"};
  document.getElementById("device-summary").textContent = ["ur5", "wuji", "wrist"]
    .map((name) => `${names[name]} ${labels[devices?.[name]?.state] || "--"}`)
    .join(" · ");
}

const mouseAliases = {
  t: ["top"],
  rear: ["r"],
  front: ["f"],
  rotation_lock: ["lock"],
  roll_cw: ["roll"],
};
const mouseButtons = [...document.querySelectorAll("#spacemouse-container [data-button]")]
  .map((button) => ({
    button,
    label: button.querySelector("span"),
    names: [button.dataset.button, ...(mouseAliases[button.dataset.button] || [])],
  }));
const axes = [...document.querySelectorAll("[data-axis]")].map((axis) => ({
  index: Number(axis.dataset.axis),
  output: axis.querySelector("output"),
}));

function setSpaceMouseButtons(buttons) {
  let pressed = 0;
  let available = 0;
  for (const {button, label, names} of mouseButtons) {
    const known = names.some((name) => buttons?.[name] != null);
    const down = known && names.some((name) => Boolean(buttons[name]));
    if (known) available++;
    if (down) pressed++;
    const value = known ? String(down) : "unknown";
    if (button.dataset.pressed !== value) {
      button.dataset.pressed = value;
      text(label, known ? (down ? "按下" : "松开") : "—");
    }
  }
  text(document.getElementById("pressed-count"), available ? `按下 ${pressed} / ${available}` : "—");
}

function setMotion(motion, active) {
  let moving = false;
  let received = 0;
  for (const {index, output} of axes) {
    const value = motion?.[index];
    const valid = hasNumber(value);
    if (valid) received++;
    if (valid && Math.abs(Number(value)) > 0.01) moving = true;
    const reading = valid ? Number(value).toFixed(2) : "—";
    if (output.value !== reading) output.value = reading;
  }
  const label = document.getElementById("spacemouse-puck");
  const inMotion = received > 0 && (active ?? moving);
  label.classList.toggle("active", Boolean(inMotion));
  text(label, received !== 6 ? (received ? "部分数据缺失" : "等待数据") : inMotion ? "活动" : "静止");
}

function renderMouse(state) {
  const online = Boolean(state.connected && state.valid);
  const stateBox = document.querySelector(".spacemouse-state");
  if (stateBox.dataset.connected !== String(online)) stateBox.dataset.connected = String(online);
  const reason = document.getElementById("mouse-error");
  if (reason.hidden !== !state.error) reason.hidden = !state.error;
  text(reason, state.error || "");
  const device = state.device || "SpaceMouse Pro";
  text(document.getElementById("spacemouse-connection-state"),
    `${device} · ${online ? "在线" : state.connected ? "数据无效" : "未连接"}`);
  text(document.getElementById("spacemouse-age"), hasNumber(state.age_ms)
    ? `${Number(state.age_ms).toFixed(0)} ms` : "--");
  setMotion(online ? state.motion : null, state.active);
  setSpaceMouseButtons(online ? state.buttons : null);
}

function showPanel(events) {
  text(document.getElementById("event-panel-title"), events ? "System Events Log" : "Dataset Overview");
  document.getElementById("history-view").hidden = events;
  document.querySelector(".event-table").hidden = !events;
  document.getElementById("show-history").setAttribute("aria-pressed", String(!events));
  document.getElementById("show-events").setAttribute("aria-pressed", String(events));
  if (!events) refreshCollectionHistory();
}

let mouseFrameAt = -Infinity;
function renderStatus(status) {
  const collectionActive = Boolean(status.dataset_path);
  const eventPanel = document.querySelector(".event-panel");
  eventPanel.dataset.collectionActive = String(collectionActive);
  if (collectionActive !== previousCollectionActive) {
    previousCollectionActive = collectionActive;
    showPanel(collectionActive);
  }
  renderCameraStatus(Array.isArray(status.cameras) ? status.cameras : []);
  renderRecordingStatus(status);
  renderDevices(status.devices || {});
  // Prefer the high-rate stream. Browsers without SSE still get all six axes from /api/status.
  if (performance.now() - mouseFrameAt > 500) renderMouse(status.spacemouse || {});
}

function disconnected(message) {
  const label = document.getElementById("system-label");
  label.dataset.offline = "true";
  text(label, message);
  document.querySelector(".record-indicator").dataset.state = "unknown";
  text(document.getElementById("record-label"), "采集状态未知");
  renderTemperature({});
  renderDevices({});
  if (performance.now() - mouseFrameAt > 500) renderMouse({});
  for (const figure of cameraFigures.values()) {
    figure.dataset.online = "false";
    figure.dataset.slow = "false";
    text(figure.querySelector(".camera-latency"), "状态中断");
  }
  if (!cameraFigures.size) text(document.getElementById("camera-notice"), "等待监控服务恢复");
}

document.getElementById("show-history").addEventListener("click", () => showPanel(false));
document.getElementById("show-events").addEventListener("click", () => showPanel(true));
document.getElementById("retry-history").addEventListener("click", refreshCollectionHistory);

document.addEventListener("visibilitychange", () => {
  for (const preview of cameraPreviews.values()) {
    if (document.hidden) preview.stop();
    else preview.start();
  }
});
window.addEventListener("pagehide", () => {
  for (const preview of cameraPreviews.values()) preview.stop();
});
window.addEventListener("pageshow", () => {
  for (const preview of cameraPreviews.values()) preview.start();
});

let pollingStarted = false;
function startStatusPolling() {
  if (pollingStarted) return;
  pollingStarted = true;
  const poll = async () => {
    try {
      const response = await fetch("/api/status", {cache: "no-store"});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      renderStatus(await response.json());
    } catch (_) {
      disconnected("监控服务离线，正在重试");
    } finally {
      window.setTimeout(poll, 250);
    }
  };
  poll();
}

function connectStatusStream() {
  if (!("EventSource" in window)) {
    startStatusPolling();
    return;
  }
  const stream = new EventSource("/api/events");
  let fallbackTimer = null;
  const armFallback = () => {
    if (fallbackTimer != null) return;
    fallbackTimer = window.setTimeout(() => {
      stream.close();
      startStatusPolling();
    }, 4000);
  };
  armFallback();
  stream.onmessage = (event) => {
    try {
      renderStatus(JSON.parse(event.data));
      window.clearTimeout(fallbackTimer);
      fallbackTimer = null;
    } catch (_) {
      disconnected("监控数据无效，正在重试");
      armFallback();
    }
  };
  stream.onerror = () => {
    disconnected("监控连接中断，正在重连");
    armFallback();
  };
}

function connectSpaceMouseStream() {
  if (!("EventSource" in window)) return;
  const stream = new EventSource("/api/spacemouse/events");
  stream.onmessage = (event) => {
    try {
      renderMouse(JSON.parse(event.data));
      mouseFrameAt = performance.now();
    } catch (_) {
      mouseFrameAt = -Infinity;
      renderMouse({error: "输入数据无效，等待下一帧"});
    }
  };
  stream.onerror = () => {
    mouseFrameAt = -Infinity;
    renderMouse({error: "输入连接中断，正在重连"});
  };
}

refreshCollectionHistory();
connectStatusStream();
connectSpaceMouseStream();
window.setInterval(() => {
  if (!document.getElementById("history-view").hidden) refreshCollectionHistory();
}, 5000);
