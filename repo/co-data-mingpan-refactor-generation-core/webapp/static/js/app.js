/* LotteryGPT Console · v9.0 interactions
   - Toast with icon + auto-stack
   - Inline modal confirmation (replaces native confirm)
   - Ticket clipboard with feedback
   - Glossary search
   - Cmd+K / Cmd+/ shortcuts
   - Model page task polling
   - Collapsible page-guide cards
*/

const DANGEROUS_TASKS = new Set(["retrain_verifier", "derivative_refresh", "refresh_mainline_derivatives", "init_registry"]);
const TASK_POLL_MS = 15000;
const WORKER_STATUS_POLL_MS = 4000;
const TOAST_DURATION_MS = 3200;

document.addEventListener("DOMContentLoaded", () => {
  highlightActiveNav();
  bindTaskConfirmation();
  bindTicketCopy();
  bindGlossarySearch();
  bindKeyboardShortcuts();
  bindCollapsibleGuides();
  bindManualOffsetCoverage();
  pollModelTasks();
  pollWorkerStatus();
});

/* ---------- Nav active state ---------- */
function highlightActiveNav() {
  const path = location.pathname;
  document.querySelectorAll(".nav-lane, .nav-shell a[data-utility]").forEach((a) => {
    const href = a.getAttribute("href");
    if (!href) return;
    const active = href === "/" ? path === "/" : path.startsWith(href);
    if (active) a.classList.add("is-active");
  });
}

/* ---------- Task confirmation (modal, not native confirm) ---------- */
function bindTaskConfirmation() {
  document.addEventListener("submit", (event) => {
    const form = event.target;
    if (!(form instanceof HTMLFormElement)) return;
    if (form.action.indexOf("/tasks/enqueue") === -1) return;
    const kindInput = form.querySelector('[name="kind"]');
    const kind = (kindInput && kindInput.value) || "";
    if (!DANGEROUS_TASKS.has(kind)) {
      // E 防连点：普通任务提交即禁用按钮，防止连点入队两次（后端 dedupe 兜底，
      // 这里只是即时反馈）。导航离开后按钮状态自然重置。
      disableSubmitButtons(form);
      return;
    }
    event.preventDefault();
    showConfirmation({
      title: "确认任务",
      message: `即将入队 <code>${escapeHtml(kind)}</code> 任务。<br><br>该任务不可中途撤销，约耗时数分钟。`,
      okLabel: "继续",
      cancelLabel: "取消",
      tone: kind.includes("backbone") ? "danger" : "warn",
      onOk: () => { disableSubmitButtons(form); form.submit(); },
    });
  });
}

function disableSubmitButtons(form) {
  const busyText = form.getAttribute("data-busy-text") || "";
  form.querySelectorAll('button[type="submit"], button:not([type])').forEach((b) => {
    b.disabled = true;
    b.classList.add("is-busy");
    if (!busyText) return;
    const target = b.querySelector("[data-busy-target]") || b.querySelector("span");
    if (target) target.textContent = busyText;
  });
}

/* ---------- Ticket clipboard ---------- */
function bindTicketCopy() {
  document.querySelectorAll("[data-copy-ticket]").forEach((button) => {
    button.addEventListener("click", async () => {
      const ticket = (button.getAttribute("data-copy-ticket") || "").trim();
      if (!ticket) {
        showToast("当前没有可复制号码", { tone: "warn" });
        return;
      }
      try {
        await navigator.clipboard.writeText(ticket);
        showToast(`已复制：${ticket}`, { tone: "pos", icon: "ph-check-circle" });
      } catch (err) {
        showToast("复制失败：浏览器拒绝剪贴板", { tone: "neg" });
      }
    });
  });
}

/* ---------- Collapsible page guides ---------- */
function bindCollapsibleGuides() {
  document.querySelectorAll("[data-collapsible]").forEach((card) => {
    const trigger = card.querySelector("[data-collapsible-trigger]");
    if (!trigger) return;
    const storageKey = `lg.guide.${card.dataset.collapsible}`;
    if (localStorage.getItem(storageKey) === "1") card.classList.add("is-collapsed");
    trigger.addEventListener("click", () => {
      card.classList.toggle("is-collapsed");
      localStorage.setItem(storageKey, card.classList.contains("is-collapsed") ? "1" : "0");
    });
  });
}

/* ---------- Glossary search ---------- */
function bindGlossarySearch() {
  const search = document.querySelector("#glossary-search");
  if (!(search instanceof HTMLInputElement)) return;
  search.addEventListener("input", () => {
    const q = search.value.trim().toLowerCase();
    document.querySelectorAll("[data-glossary-item]").forEach((item) => {
      const text = item.textContent.toLowerCase();
      const matches = q === "" || text.includes(q);
      item.hidden = !matches;
      item.style.display = matches ? "" : "none";
    });
  });
}

/* ---------- Keyboard shortcuts (Cmd+K / Cmd+/ / Esc) ---------- */
function bindKeyboardShortcuts() {
  document.addEventListener("keydown", (event) => {
    const meta = event.metaKey || event.ctrlKey;
    if (event.key === "Escape") {
      closeModal();
      return;
    }
    if (meta && event.key.toLowerCase() === "k") {
      event.preventDefault();
      const search = document.querySelector("#glossary-search");
      if (search instanceof HTMLInputElement) { search.focus(); }
      else { location.href = "/help"; }
    }
    if (meta && event.key === "/") {
      event.preventDefault();
      location.href = "/help";
    }
  });
}

/* ---------- Model page task polling ---------- */
function pollModelTasks() {
  if (location.pathname !== "/model") return;
  let inflight = false;
  setInterval(async () => {
    if (inflight) return;
    inflight = true;
    try {
      const res = await fetch("/tasks?limit=20");
      if (!res.ok) return;
      const tasks = await res.json();
      const active = tasks.some((t) => t.state === "running" || t.state === "pending");
      if (active) location.reload();
    } catch (_) { /* swallow */ }
    finally { inflight = false; }
  }, TASK_POLL_MS);
}

/* ---------- Worker status strip (改造计划 A2) ----------
   Live worker liveness + current-task progress. Polls /api/worker_status and
   patches only the value nodes — the markup lives once in _worker_status.html, so
   there is no duplicated rendering logic. A transient fetch error keeps the last
   rendered state (no toast spam); honest states (offline / no-progress) come straight
   from the server, never fabricated here. */
function pollWorkerStatus() {
  const strip = document.querySelector("#worker-status-strip");
  if (!strip) return;
  const url = strip.getAttribute("data-ws-url") || "/api/worker_status";
  let inflight = false;
  const tick = async () => {
    if (inflight) return;
    inflight = true;
    try {
      const res = await fetch(url);
      if (res.ok) renderWorkerStatus(strip, await res.json());
    } catch (_) { /* network blip — keep last rendered state */ }
    finally { inflight = false; }
  };
  tick();
  setInterval(tick, WORKER_STATUS_POLL_MS);
}

function renderWorkerStatus(strip, status) {
  strip.className = `worker-strip ${status.state || "offline"}`;
  setText(strip, "[data-ws-label]", status.label || "");
  setText(strip, "[data-ws-detail]", status.detail || "");
  const progress = strip.querySelector("[data-ws-progress]");
  const bar = strip.querySelector("[data-ws-bar]");
  const hasPct = typeof status.pct === "number";
  // bug④: only this page's own task drives the bar. If a task triggered on another
  // page is running, show status text but NOT the progress bar here.
  const pageKinds = (strip.getAttribute("data-ws-kinds") || "").split(",").filter(Boolean);
  const runningKind = status.running && status.running.kind;
  const ownsRunning = !runningKind || pageKinds.length === 0 || pageKinds.includes(runningKind);
  if (progress) progress.classList.toggle("is-hidden", !(status.show_bar && ownsRunning));
  if (bar && hasPct && ownsRunning) bar.style.width = `${status.pct}%`;
  setText(strip, "[data-ws-pct]", hasPct && ownsRunning ? `${status.pct}%` : "");
}

function setText(root, selector, text) {
  const node = root.querySelector(selector);
  if (node) node.textContent = text;
}

/* ---------- Manual offset coverage calculator ---------- */
function bindManualOffsetCoverage() {
  document.querySelectorAll("[data-manual-offset-card]").forEach((card) => {
    card.querySelectorAll("[data-offset-pick]").forEach((input) => {
      input.addEventListener("change", () => updateManualOffsetCoverage(card));
    });
    const reset = card.querySelector("[data-offset-reset]");
    if (reset) {
      reset.addEventListener("click", () => {
        card.querySelectorAll("[data-offset-pick]").forEach((input) => {
          input.checked = true;
        });
        updateManualOffsetCoverage(card);
        showToast("已恢复全选并重算金额", { tone: "pos", icon: "ph-check-circle" });
      });
    }
    const copy = card.querySelector("[data-offset-copy]");
    if (copy) {
      copy.addEventListener("click", async () => copyManualOffsetPool(card));
    }
    updateManualOffsetCoverage(card);
  });
}

function updateManualOffsetCoverage(card) {
  const kind = card.getAttribute("data-kind") || "";
  const stats = kind === "digit3" ? digitCoverageStats(card) : setCoverageStats(card, kind);
  setText(card, "[data-offset-selected]", stats.selected);
  setText(card, "[data-offset-tickets]", String(stats.tickets));
  setText(card, "[data-offset-cost]", `¥${Math.round(stats.tickets * 2)}`);
}

function checkedCount(card, zone) {
  return card.querySelectorAll(`[data-offset-pick][data-zone="${zone}"]:checked`).length;
}

function digitCoverageStats(card) {
  const h = checkedCount(card, "hundreds");
  const t = checkedCount(card, "tens");
  const o = checkedCount(card, "ones");
  const tickets = h > 0 && t > 0 && o > 0 ? h * t * o : 0;
  return { selected: `百${h} / 十${t} / 个${o}`, tickets };
}

function setCoverageStats(card, kind) {
  const main = checkedCount(card, "main");
  const blue = checkedCount(card, "blue");
  const mainPick = kind === "dual_set" ? 6 : 5;
  const blueFactor = kind === "dual_set" ? blue : 1;
  const tickets = main >= mainPick && blueFactor > 0 ? combinations(main, mainPick) * blueFactor : 0;
  const selected = kind === "dual_set" ? `红${main} / 蓝${blue}` : `池${main}`;
  return { selected, tickets };
}

function combinations(n, k) {
  if (k < 0 || n < k) return 0;
  let result = 1;
  for (let i = 1; i <= k; i += 1) {
    result = (result * (n - k + i)) / i;
  }
  return Math.round(result);
}

async function copyManualOffsetPool(card) {
  const text = manualOffsetCopyText(card);
  if (!text) {
    showToast("当前没有可复制池", { tone: "warn" });
    return;
  }
  if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
    showToast("复制失败：浏览器未开放剪贴板", { tone: "neg" });
    return;
  }
  try {
    await navigator.clipboard.writeText(text);
    showToast("已复制当前手调池", { tone: "pos", icon: "ph-check-circle" });
  } catch (err) {
    showToast("复制失败：浏览器拒绝剪贴板", { tone: "neg" });
  }
}

function manualOffsetCopyText(card) {
  const name = card.getAttribute("data-lottery-name") || "手调池";
  const target = card.getAttribute("data-target-period") || "";
  const rule = card.getAttribute("data-rule-label") || "";
  const kind = card.getAttribute("data-kind") || "";
  const lines = [`${name} ${target} ${rule}`.trim()];
  if (kind === "digit3") {
    lines.push(`百: ${formatSelectedNumbers(card, "hundreds")}`);
    lines.push(`十: ${formatSelectedNumbers(card, "tens")}`);
    lines.push(`个: ${formatSelectedNumbers(card, "ones")}`);
  } else {
    lines.push(`主区: ${formatSelectedNumbers(card, "main")}`);
    const blue = formatSelectedNumbers(card, "blue");
    if (blue) lines.push(`蓝区: ${blue}`);
  }
  const tickets = textOf(card, "[data-offset-tickets]") || "0";
  const cost = textOf(card, "[data-offset-cost]") || "¥0";
  lines.push(`注数: ${tickets} 金额: ${cost}`);
  return lines.join("\n");
}

function formatSelectedNumbers(card, zone) {
  return selectedValues(card, zone)
    .map((value) => String(Number(value)).padStart(2, "0"))
    .join(" ");
}

function selectedValues(card, zone) {
  return Array.from(card.querySelectorAll(`[data-offset-pick][data-zone="${zone}"]:checked`))
    .map((input) => input.value)
    .filter(Boolean);
}

function textOf(root, selector) {
  const node = root.querySelector(selector);
  return node ? node.textContent.trim() : "";
}

/* ---------- Toast ---------- */
function showToast(message, { tone = "info", icon = null, duration = TOAST_DURATION_MS } = {}) {
  const stack = document.querySelector("#toast-stack");
  if (!stack) return;
  const iconMap = { info: "ph-info", pos: "ph-check-circle", warn: "ph-warning", neg: "ph-x-circle" };
  const iconName = icon || iconMap[tone] || "ph-info";
  const node = document.createElement("div");
  node.className = `toast is-${tone}`;
  node.innerHTML = `<i class="ph ${iconName}"></i><span>${escapeHtml(message)}</span>`;
  stack.appendChild(node);
  setTimeout(() => {
    node.style.transition = "opacity 240ms ease, transform 240ms ease";
    node.style.opacity = "0";
    node.style.transform = "translateY(6px)";
    setTimeout(() => node.remove(), 280);
  }, duration);
}

/* ---------- Modal confirmation ---------- */
let activeModal = null;
function showConfirmation({ title, message, okLabel = "OK", cancelLabel = "取消", tone = "warn", onOk, onCancel }) {
  closeModal();
  const backdrop = document.createElement("div");
  backdrop.className = "modal-backdrop";
  backdrop.setAttribute("role", "presentation");
  backdrop.innerHTML = `
    <div class="modal-card material-floating" role="dialog" aria-modal="true" aria-labelledby="modal-title">
      <h3 id="modal-title">${escapeHtml(title)}</h3>
      <div class="modal-body">${message}</div>
      <div class="modal-actions">
        <span class="action-with-help">
          <button type="button" class="btn-plain" data-modal-cancel>${escapeHtml(cancelLabel)}</button>
          <span class="help-tip" tabindex="0" data-tooltip="关闭确认框，不会提交这个后台任务。" aria-label="关闭确认框，不会提交这个后台任务。">?</span>
        </span>
        <span class="action-with-help">
          <button type="button" class="${tone === "danger" ? "btn-danger" : "btn-warn"}" data-modal-ok>${escapeHtml(okLabel)}</button>
          <span class="help-tip" tabindex="0" data-tooltip="确认后任务会进入队列，由 worker 后台执行；执行状态可在模型页任务历史查看。" aria-label="确认后任务会进入队列，由 worker 后台执行；执行状态可在模型页任务历史查看。">?</span>
        </span>
      </div>
    </div>
  `;
  document.body.appendChild(backdrop);
  activeModal = backdrop;
  setTimeout(() => backdrop.classList.add("is-open"), 10);
  backdrop.querySelector("[data-modal-cancel]").addEventListener("click", () => {
    closeModal();
    if (onCancel) onCancel();
  });
  backdrop.querySelector("[data-modal-ok]").addEventListener("click", () => {
    closeModal();
    if (onOk) onOk();
  });
  backdrop.addEventListener("click", (e) => { if (e.target === backdrop) closeModal(); });
}

function closeModal() {
  if (!activeModal) return;
  const m = activeModal;
  activeModal = null;
  m.classList.remove("is-open");
  setTimeout(() => m.remove(), 220);
}

/* ---------- utils ---------- */
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
  );
}
