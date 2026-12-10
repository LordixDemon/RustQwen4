(() => {
  "use strict";

  const state = {
    status: null,
    benchmarks: null,
    benchFilter: "2x",
    benchFilterUserSet: false,
    chatHistory: [],
    pendingImages: [],
    abortCtrl: null,
    generating: false,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    const t = $("toast");
    if (!t) return;
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => t.classList.remove("show"), 1800);
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        showToast("Скопировано в буфер");
        return;
      }
    } catch (_) {
      // Fallback for plain HTTP LAN origins
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      showToast("Скопировано в буфер");
    } catch (_) {
      showToast("Не удалось скопировать");
    }
    document.body.removeChild(ta);
  }

  function formatUptime(secs) {
    const s = Math.max(0, Math.floor(secs || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) return `${h}ч ${m}м`;
    if (m > 0) return `${m}м ${rem}с`;
    return `${rem}с`;
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "—";
    const gib = bytes / (1024 ** 3);
    if (gib >= 1) return `${gib.toFixed(gib >= 10 ? 1 : 2)} GiB`;
    const mib = bytes / (1024 ** 2);
    return `${mib.toFixed(0)} MiB`;
  }

  function renderRichText(raw) {
    const text = String(raw || "");
    const parts = [];
    const fenceRe = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
    let last = 0;
    let m;
    while ((m = fenceRe.exec(text)) !== null) {
      if (m.index > last) {
        parts.push(renderInline(text.slice(last, m.index)));
      }
      const lang = escapeHtml(m[1] || "code");
      const code = escapeHtml(m[2].replace(/\n$/, ""));
      parts.push(
        `<div class="code-box" style="margin:8px 0;"><button type="button" class="btn btn-sm copy-btn" data-copy-code="1">${lang} · Копировать</button><pre><code>${code}</code></pre></div>`
      );
      last = fenceRe.lastIndex;
    }
    if (last < text.length) {
      parts.push(renderInline(text.slice(last)));
    }
    return parts.join("");
  }

  function renderInline(chunk) {
    let html = escapeHtml(chunk);
    html = html.replace(/^###\s+(.+)$/gm, '<div style="font-weight:700;font-size:0.96rem;margin:8px 0 4px;color:var(--cyan);">$1</div>');
    html = html.replace(/^##\s+(.+)$/gm, '<div style="font-weight:700;font-size:1.05rem;margin:10px 0 5px;color:var(--emerald);">$1</div>');
    html = html.replace(/^#\s+(.+)$/gm, '<div style="font-weight:700;font-size:1.12rem;margin:10px 0 6px;color:var(--ink);">$1</div>');
    html = html.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
    html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    return html;
  }

  function switchTab(tabName) {
    document.querySelectorAll("#mainTabs .tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.dataset.panel === tabName);
    });
  }

  function bindTabs() {
    document.querySelectorAll("#mainTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("[data-jump-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.jumpTab));
    });
  }

  function renderBenchmarks() {
    const data = state.benchmarks;
    if (!data) return;

    const barsEl = $("benchBars");
    const filter = state.benchFilter;
    const rows = (data.benchmarks || []).filter((r) => {
      if (filter === "all") return true;
      return r.gpus_key === filter;
    });

    const maxTps = Math.max(...rows.map((r) => Math.max(r.decode_tps, r.before_tps || 0)), 550);

    barsEl.innerHTML = rows
      .map((r) => {
        const afterPct = Math.min(100, (r.decode_tps / maxTps) * 100).toFixed(1);
        const beforePct = r.before_tps ? Math.min(100, (r.before_tps / maxTps) * 100).toFixed(1) : null;
        const deltaStr = r.before_tps
          ? `+${(((r.decode_tps - r.before_tps) / r.before_tps) * 100).toFixed(1)}%`
          : "";
        return `
          <div class="bench-row ${r.highlight ? "highlight" : ""}">
            <div class="bench-row-top">
              <div class="bench-name">
                <span>${escapeHtml(r.label)}</span>
                <span class="tag ${r.gpus_key === "2x" ? "emerald" : "cyan"}">${escapeHtml(r.gpu_badge)}</span>
                ${r.mtp_accept ? `<span class="tag amber">MTP ${escapeHtml(r.mtp_accept)}</span>` : ""}
              </div>
              <div class="bench-metrics">
                <span class="bench-speed">${r.decode_tps.toFixed(1)} tok/s</span>
                <span style="color:var(--ink-dim);">${r.ms_per_tok.toFixed(2)} ms/tok</span>
                ${deltaStr ? `<span class="bench-delta">${deltaStr}</span>` : ""}
              </div>
            </div>
            <div class="bench-bar-stack">
              <div class="bench-track" title="Текущая сборка: ${r.decode_tps.toFixed(1)} tok/s">
                <div class="bench-fill-after ${r.mtp_accept ? "mtp" : ""}" style="width:${afterPct}%"></div>
              </div>
              ${
                beforePct
                  ? `<div class="bench-track" style="height:5px;" title="До оптимизации: ${r.before_tps.toFixed(1)} tok/s">
                       <div class="bench-fill-before" style="width:${beforePct}%"></div>
                     </div>`
                  : ""
              }
            </div>
            <div class="bench-subline">
              <span>${escapeHtml(r.notes)}</span>
              <span>VRAM: ${escapeHtml(r.vram_per_gpu)}${r.before_tps ? ` · было ${r.before_tps.toFixed(1)} tok/s` : ""}</span>
            </div>
          </div>
        `;
      })
      .join("");

    const tbody = $("benchTableBody");
    if (tbody) {
      tbody.innerHTML = (data.benchmarks || [])
        .map((r) => {
          const delta = r.before_tps
            ? `+${(((r.decode_tps - r.before_tps) / r.before_tps) * 100).toFixed(1)}%`
            : "—";
          return `
            <tr>
              <td><strong>${escapeHtml(r.label)}</strong></td>
              <td class="num">${escapeHtml(r.gpu_badge)}</td>
              <td class="num">${r.prefill_tps ? `${r.prefill_tps.toFixed(1)}` : "—"}</td>
              <td class="num good">${r.decode_tps.toFixed(1)}</td>
              <td class="num">${r.ms_per_tok.toFixed(2)} ms</td>
              <td class="num">${r.mtp_accept ? escapeHtml(r.mtp_accept) : "—"}</td>
              <td class="num">${escapeHtml(r.vram_per_gpu)}</td>
              <td class="num" style="color:var(--amber);">${delta}</td>
            </tr>
          `;
        })
        .join("");
    }

    const stackEl = $("kernelStackBar");
    const legEl = $("kernelLegend");
    if (stackEl && legEl && data.kernel_breakdown) {
      const totalUs = data.kernel_breakdown.reduce((acc, k) => acc + k.us, 0);
      stackEl.innerHTML = data.kernel_breakdown
        .map((k) => {
          const pct = ((k.us / totalUs) * 100).toFixed(1);
          return `<div class="kernel-seg" style="width:${pct}%;background:${k.color};" title="${escapeHtml(k.name)}: ${k.us} µs (${pct}%)"></div>`;
        })
        .join("");
      legEl.innerHTML = data.kernel_breakdown
        .map((k) => {
          const pct = ((k.us / totalUs) * 100).toFixed(0);
          return `<span><i class="legend-dot" style="background:${k.color};"></i>${escapeHtml(k.name)}: <strong>${k.us} µs</strong> (${pct}%)</span>`;
        })
        .join("");
    }

    const fidBody = $("fidelityTableBody");
    if (fidBody && data.fidelity) {
      fidBody.innerHTML = data.fidelity
        .map(
          (f) => `
          <tr>
            <td><strong>${escapeHtml(f.pair)}</strong></td>
            <td class="num">${escapeHtml(f.kl)}</td>
            <td class="num good">${escapeHtml(f.cos_sim)}</td>
            <td class="num">${escapeHtml(f.parity)}</td>
            <td style="color:var(--ink-dim);white-space:normal;">${escapeHtml(f.note)}</td>
          </tr>
        `
        )
        .join("");
    }
  }

  function updateTelemetryUI(st) {
    state.status = st;
    const pill = $("engineStatusPill");
    const pillText = $("engineStatusText");
    if (pill && pillText) {
      pill.classList.remove("online", "busy", "offline");
      if (st.busy) {
        pill.classList.add("busy");
        pillText.textContent = `Генерация на ${st.engine.num_gpus}× 4090…`;
      } else {
        pill.classList.add("online");
        pillText.textContent = `${st.engine.num_gpus}× 4090 Online${st.engine.mtp_enabled ? " · MTP" : ""}${st.engine.vision_enabled ? " · VL" : ""}`;
      }
    }

    const origin = window.location.origin;
    const primaryLan = (st.network && st.network.primary_url) || origin;
    const secondaryLan = (st.network && st.network.secondary_url) || origin;

    $("lanUrlLabel").textContent = primaryLan.replace(/^https?:\/\//, "");
    $("lanCopyBtn").dataset.copyVal = primaryLan;

    $("activeModelName").textContent = st.engine.model_label || "—";
    $("activeMtpName").textContent = st.engine.mtp_enabled
      ? `${st.engine.mtp_label} (draft=${st.engine.mtp_draft_steps})`
      : "Отключён";
    if ($("activeVisionName")) {
      $("activeVisionName").textContent = st.engine.vision_enabled
        ? `ON · ${st.engine.vision_label} (447M ViT)`
        : "Отключено";
    }
    $("engineModeTag").textContent = `${st.engine.num_gpus}× GPU${st.engine.num_gpus === 1 ? " · GPU 1 свободна" : ""}${st.engine.mtp_enabled ? " · MTP" : ""}${st.engine.vision_enabled ? " · VL" : ""}`;
    if (!state.benchFilterUserSet) {
      const targetFilter = st.engine.num_gpus === 1 ? "1x" : "2x";
      if (state.benchFilter !== targetFilter) {
        state.benchFilter = targetFilter;
        document.querySelectorAll("#benchFilterPills .pill-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.filter === targetFilter);
        });
        renderBenchmarks();
      }
    }
    const heroHeading = document.querySelector(".hero-heading");
    if (heroHeading) {
      heroHeading.textContent = st.engine.num_gpus === 1
        ? "Qwen4-35B-A3B на 1× RTX 4090 (GPU 1 свободна)"
        : "Qwen4-35B-A3B на Dual RTX 4090";
    }
    $("cudaGraphsState").textContent = st.engine.cuda_graphs ? "ON" : "OFF";
    $("maxSeqState").textContent = `${st.engine.max_seq} tok`;
    $("engineUptime").textContent = `up ${formatUptime(st.uptime_s)}`;
    $("statReqs").textContent = String(st.stats.requests_served || 0);
    $("statTokens").textContent = String(st.stats.total_tokens_generated || 0);
    $("statLastTps").textContent =
      st.stats.last_decode_tps > 0 ? `${st.stats.last_decode_tps.toFixed(1)} t/s` : "—";
    if (st.cache && $("prefixCacheState")) {
      const c = st.cache;
      const savedK = c.total_saved_tokens >= 1000 ? `${(c.total_saved_tokens / 1000).toFixed(1)}K` : String(c.total_saved_tokens || 0);
      $("prefixCacheState").textContent =
        `ON · ${c.active_tokens} tok VRAM · ${c.archived_sessions} RAM · hits ${c.cache_hits} (сэкономлено ${savedK} tok)`;
    }

    const mtpBadge = $("chatMtpBadge");
    if (mtpBadge) {
      mtpBadge.textContent = st.engine.mtp_enabled
        ? `MTP Draft ${st.engine.mtp_draft_steps}`
        : "Standard Decode";
    }
    const visBadge = $("chatVisionBadge");
    if (visBadge) {
      visBadge.textContent = st.engine.vision_enabled ? "👁 Vision ON" : "Text Only";
      visBadge.classList.toggle("violet", !!st.engine.vision_enabled);
    }

    (st.gpus || []).forEach((g, idx) => {
      if (idx > 1) return;
      const p = `gpu${idx}`;
      const vramPct = g.mem_total_mib > 0 ? Math.min(100, (g.mem_used_mib / g.mem_total_mib) * 100) : 0;
      $(`${p}Name`).textContent = g.name.replace("NVIDIA GeForce ", "");
      $(`${p}Temp`).textContent = `${g.temp_c} °C`;
      $(`${p}VramText`).textContent = `${(g.mem_used_mib / 1024).toFixed(2)} / ${(g.mem_total_mib / 1024).toFixed(1)} GiB`;
      $(`${p}VramBar`).style.width = `${vramPct.toFixed(1)}%`;
      $(`${p}UtilText`).textContent = `${g.util_pct} %`;
      $(`${p}UtilBar`).style.width = `${Math.min(100, g.util_pct)}%`;
      $(`${p}Power`).textContent = `${Math.round(g.power_w)} / ${Math.round(g.power_limit_w)} W`;
      $(`${p}Sm`).textContent = `${g.sm_clock_mhz} MHz`;
      $(`${p}Mem`).textContent = `${g.mem_clock_mhz} MHz`;
    });

    const baseApi = `${primaryLan.replace(/\/$/, "")}/v1`;
    $("lanPrimaryLink").textContent = `${primaryLan.replace(/\/$/, "")}/`;
    $("lanPrimaryLink").href = `${primaryLan.replace(/\/$/, "")}/`;
    $("lanSecondaryLink").textContent = `${secondaryLan.replace(/\/$/, "")}/`;
    $("lanSecondaryLink").href = `${secondaryLan.replace(/\/$/, "")}/`;
    $("openaiBaseUrl").textContent = baseApi;
    $("apiModelId").textContent = st.engine.model_label;

    const curlText = `curl -s ${baseApi}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${st.engine.model_label}",
    "temperature": 0.6,
    "reasoning_effort": "ultra",
    "max_tokens": 16384,
    "messages": [
      {"role": "user", "content": "Напиши быстрый lock-free ring buffer на Rust"}
    ]
  }' | jq .`;
    $("curlExample").textContent = curlText;

    const pyText = `from openai import OpenAI

client = OpenAI(base_url="${baseApi}", api_key="local-lan")
stream = client.chat.completions.create(
    model="${st.engine.model_label}",
    temperature=0.0,  # Greedy включает 3-шаговый MTP до 535 tok/s
    max_tokens=512,
    stream=True,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
            {"type": "text", "text": "Опиши, что изображено на картинке."},
        ],
    }],
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)`;
    $("pythonExample").textContent = pyText;

    const files = st.model_files || [];
    $("modelsCountTag").textContent = `${files.length} файлов`;
    const mBody = $("modelsTableBody");
    if (mBody) {
      mBody.innerHTML = files
        .map(
          (f) => `
          <tr>
            <td class="num" style="max-width:300px;overflow:hidden;text-overflow:ellipsis;" title="${escapeHtml(f.name)}">${escapeHtml(f.name)}</td>
            <td><span class="tag ${f.category === "nvfp4" || f.category === "q4_k" ? "emerald" : f.category === "vision" ? "violet" : f.category === "q8_0" ? "cyan" : "amber"}">${escapeHtml(f.category)}</span></td>
            <td class="num">${formatBytes(f.size_bytes)}</td>
            <td>${f.active ? '<span class="tag emerald">● Активна</span>' : '<span class="tag">На диске</span>'}</td>
          </tr>
        `
        )
        .join("");
    }
  }

  async function pollStatus() {
    try {
      const resp = await fetch("/api/status", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      updateTelemetryUI(data);
    } catch (_) {
      const pill = $("engineStatusPill");
      const txt = $("engineStatusText");
      if (pill && txt) {
        pill.classList.remove("online", "busy");
        pill.classList.add("offline");
        txt.textContent = "Нет связи с сервером";
      }
    }
  }

  async function loadBenchmarks() {
    try {
      const resp = await fetch("/api/benchmarks", { cache: "no-store" });
      if (!resp.ok) return;
      state.benchmarks = await resp.json();
      renderBenchmarks();
    } catch (_) {}
  }

  function syncModeControls() {
    const mode = $("chatModeSelect").value;
    const tempRange = $("chatTempRange");
    const effortSel = $("chatEffortSelect");
    const thinkToggle = $("chatThinkingToggle");
    if (mode === "mtp_turbo") {
      tempRange.value = "0";
    } else if (mode === "creative") {
      tempRange.value = "0.7";
    } else if (mode === "qwen_think") {
      tempRange.value = "1.0";
      if (effortSel && effortSel.value === "off") effortSel.value = "high";
      if (thinkToggle) thinkToggle.checked = true;
    }
    updateTempLabel();
  }

  function syncEffortControls() {
    const effortSel = $("chatEffortSelect");
    const thinkToggle = $("chatThinkingToggle");
    const maxTokSel = $("chatMaxTokens");
    if (!effortSel) return;
    const eff = effortSel.value;
    if (thinkToggle) thinkToggle.checked = eff !== "off";
    if (maxTokSel) {
      const cur = parseInt(maxTokSel.value || "2048", 10);
      if (eff === "ultra" && cur < 32768) maxTokSel.value = "32768";
      else if (eff === "max" && cur < 16384) maxTokSel.value = "16384";
      else if (eff === "xhigh" && cur < 8192) maxTokSel.value = "8192";
    }
  }

  function updateTempLabel() {
    const v = parseFloat($("chatTempRange").value || "0");
    $("tempValLabel").textContent = v <= 0 ? "0.00 (MTP Turbo)" : v.toFixed(2);
  }

  function renderPendingImages() {
    const strip = $("pendingImagesStrip");
    if (!strip) return;
    if (state.pendingImages.length === 0) {
      strip.classList.remove("has-items");
      strip.innerHTML = "";
      return;
    }
    strip.classList.add("has-items");
    strip.innerHTML = state.pendingImages
      .map(
        (img, idx) => `
        <div class="pending-thumb">
          <img src="${img.dataUrl}" alt="${escapeHtml(img.name)}" />
          <div class="pending-meta">
            <strong title="${escapeHtml(img.name)}">${escapeHtml(img.name)}</strong>
            <span>${img.width && img.height ? `${img.width}×${img.height}` : "image"}</span>
          </div>
          <button type="button" class="pending-remove" data-remove-img="${idx}" title="Удалить">×</button>
        </div>
      `
      )
      .join("");
  }

  function addImageFile(file) {
    if (!file || !file.type || !file.type.startsWith("image/")) {
      showToast("Поддерживаются только изображения (PNG, JPEG, WebP, GIF)");
      return;
    }
    if (state.pendingImages.length >= 4) {
      showToast("Максимум 4 изображения на сообщение");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || "");
      const probe = new Image();
      probe.onload = () => {
        state.pendingImages.push({
          name: file.name || `image-${state.pendingImages.length + 1}.png`,
          dataUrl,
          width: probe.naturalWidth || 0,
          height: probe.naturalHeight || 0,
        });
        renderPendingImages();
      };
      probe.onerror = () => {
        state.pendingImages.push({
          name: file.name || "image",
          dataUrl,
          width: 0,
          height: 0,
        });
        renderPendingImages();
      };
      probe.src = dataUrl;
    };
    reader.readAsDataURL(file);
  }

  function appendUserBubble(text, images) {
    const feed = $("chatFeed");
    const div = document.createElement("div");
    div.className = "msg user";
    const imgsHtml =
      images && images.length > 0
        ? `<div class="msg-images">${images
            .map((im) => `<img src="${im.dataUrl}" alt="${escapeHtml(im.name || "image")}" />`)
            .join("")}</div>`
        : "";
    div.innerHTML = `<div class="msg-role"><span>Вы${images && images.length > 0 ? ` · 🖼 ${images.length}` : ""}</span></div>${imgsHtml}<div class="msg-body">${escapeHtml(text)}</div>`;
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
  }

  function createAssistantBubble() {
    const feed = $("chatFeed");
    const div = document.createElement("div");
    div.className = "msg assistant";
    div.innerHTML = `
      <div class="msg-role">
        <span>Qwen4-35B-A3B</span>
        <span class="mono" data-live-state="1" style="color:var(--cyan);">Prefill…</span>
      </div>
      <details class="think-box" style="display:none;">
        <summary>💭 Ход размышлений (&lt;think&gt;)</summary>
        <div class="think-content"></div>
      </details>
      <div class="msg-body"></div>
      <div class="msg-timings" style="display:none;"></div>
    `;
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
    return {
      root: div,
      liveState: div.querySelector("[data-live-state]"),
      thinkBox: div.querySelector(".think-box"),
      thinkContent: div.querySelector(".think-content"),
      body: div.querySelector(".msg-body"),
      timings: div.querySelector(".msg-timings"),
    };
  }

  function splitThinkStream(raw, thinkingEnabled) {
    if (!thinkingEnabled) {
      return { think: "", answer: raw, closed: true };
    }
    const endIdx = raw.indexOf("</think>");
    if (endIdx !== -1) {
      return {
        think: raw.slice(0, endIdx).trim(),
        answer: raw.slice(endIdx + 8).trimStart(),
        closed: true,
      };
    }
    return { think: raw, answer: "", closed: false };
  }

  function renderTimingsBar(el, timings, usage) {
    if (!timings) return;
    const msPerTok = timings.decode_tok_per_s > 0 ? 1000 / timings.decode_tok_per_s : 0;
    const mtpPart =
      timings.mtp_drafted > 0
        ? `<span class="tag amber">MTP ${timings.mtp_accept_pct.toFixed(1)}% (${timings.mtp_accepted}/${timings.mtp_drafted})</span>`
        : `<span class="tag">Без MTP</span>`;
    const effortTag = timings.reasoning_effort
      ? `<span class="tag ${["ultra", "max", "xhigh"].includes(timings.reasoning_effort) ? "violet" : ""}">${
          timings.reasoning_effort === "ultra"
            ? `🚀 ULTRA${timings.think_extensions > 0 ? ` ×${timings.think_extensions}` : ""}`
            : timings.reasoning_effort === "max"
              ? `💎 MAX${timings.think_extensions > 0 ? ` ×${timings.think_extensions}` : ""}`
              : timings.reasoning_effort.toUpperCase()
        }${timings.thinking_tokens > 0 ? ` (${timings.thinking_tokens} think)` : ""}</span>`
      : "";
    el.style.display = "flex";
    el.innerHTML = `
      <span class="tag emerald">Decode: ${timings.decode_tok_per_s.toFixed(1)} tok/s (${msPerTok.toFixed(2)} ms/tok)</span>
      <span class="tag cyan">Prefill: ${timings.prefill_tok_per_s.toFixed(0)} tok/s (${timings.prefill_ms.toFixed(1)} ms)</span>
      ${effortTag}
      ${timings.vision_tokens > 0 ? `<span class="tag violet">Vision: ${timings.vision_encode_ms > 0 ? `${timings.vision_encode_ms.toFixed(1)} ms` : "cache"} (${timings.vision_tokens} tok)</span>` : ""}
      ${timings.cached_tokens > 0 ? `<span class="tag emerald">Cache: ${timings.cache_hit_pct.toFixed(0)}% (${timings.cached_tokens} tok)</span>` : ""}
      ${mtpPart}
      ${usage ? `<span class="tag">Токены: ${usage.prompt_tokens} + ${usage.completion_tokens}</span>` : ""}
    `;

    $("hudDecode").textContent = `${timings.decode_tok_per_s.toFixed(1)} tok/s`;
    $("hudPrefill").textContent = `${timings.prefill_tok_per_s.toFixed(0)} tok/s`;
    $("hudMtp").textContent =
      timings.mtp_drafted > 0
        ? `${timings.mtp_accept_pct.toFixed(1)}%`
        : "—";
    if (usage) {
      $("hudTokens").textContent = `${usage.completion_tokens} tok · ${(timings.decode_ms / 1000).toFixed(2)}с`;
    }
  }

  async function sendChat(overridePrompt) {
    if (state.generating) return;
    const input = $("chatInput");
    const rawText = (overridePrompt !== undefined ? overridePrompt : input.value).trim();
    const attached = overridePrompt === undefined ? state.pendingImages.slice() : [];
    if (!rawText && attached.length === 0) return;
    const text = rawText || "Опиши это изображение подробно на русском языке.";
    if (overridePrompt === undefined) {
      input.value = "";
      state.pendingImages = [];
      renderPendingImages();
    }

    const reasoningEffort = ($("chatEffortSelect") && $("chatEffortSelect").value) || ($("chatThinkingToggle").checked ? "high" : "off");
    const thinking = reasoningEffort !== "off";
    const useStream = $("chatStreamToggle").checked;
    const temperature = parseFloat($("chatTempRange").value || "0");
    const maxTokens = parseInt($("chatMaxTokens").value || "2048", 10);
    const sysPrompt = ($("chatSystemPrompt").value || "").trim();

    appendUserBubble(text, attached);
    if (attached.length > 0) {
      const parts = attached.map((im) => ({
        type: "image_url",
        image_url: { url: im.dataUrl },
      }));
      parts.push({ type: "text", text });
      state.chatHistory.push({ role: "user", content: parts });
    } else {
      state.chatHistory.push({ role: "user", content: text });
    }

    const messages = [];
    if (sysPrompt) messages.push({ role: "system", content: sysPrompt });
    state.chatHistory.forEach((m) => messages.push(m));

    const bubble = createAssistantBubble();
    const feed = $("chatFeed");

    state.generating = true;
    state.abortCtrl = new AbortController();
    $("sendChatBtn").disabled = true;
    $("stopChatBtn").style.display = "inline-flex";

    const payload = {
      model: (state.status && state.status.engine.model_label) || "qwen4-35b-a3b",
      messages,
      max_tokens: maxTokens,
      temperature,
      reasoning_effort: reasoningEffort,
      thinking,
      stream: useStream,
    };

    try {
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.abortCtrl.signal,
      });
      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${errText}`);
      }

      if (useStream) {
        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buf = "";
        let rawAccum = "";
        let thinkAccum = "";
        let contentAccum = "";
        let gotSeparateReasoning = false;
        let finalTimings = null;
        let finalUsage = null;
        let tokenCount = 0;
        let tFirst = null;

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";
          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed.startsWith("data:")) continue;
            const dataStr = trimmed.slice(5).trim();
            if (!dataStr || dataStr === "[DONE]") continue;
            let obj;
            try {
              obj = JSON.parse(dataStr);
            } catch (_) {
              continue;
            }
            if (obj.error) throw new Error(obj.error);
            if (obj.timings) finalTimings = obj.timings;
            if (obj.usage) finalUsage = obj.usage;

            const choice = obj.choices && obj.choices[0];
            const delta = choice && choice.delta;
            const rPart = delta && typeof delta.reasoning_content === "string" ? delta.reasoning_content : "";
            const cPart = delta && typeof delta.content === "string" ? delta.content : "";
            if (rPart.length > 0 || cPart.length > 0) {
              if (tFirst === null) tFirst = performance.now();
              tokenCount += 1;
              if (rPart.length > 0) {
                gotSeparateReasoning = true;
                thinkAccum += rPart;
                bubble.thinkBox.style.display = "block";
                bubble.thinkBox.open = true;
                bubble.thinkContent.textContent = thinkAccum;
              }
              if (cPart.length > 0) {
                if (gotSeparateReasoning) {
                  contentAccum += cPart;
                  bubble.thinkBox.open = false;
                  bubble.body.textContent = contentAccum;
                } else {
                  rawAccum += cPart;
                  const split = splitThinkStream(rawAccum, thinking);
                  if (split.think) {
                    bubble.thinkBox.style.display = "block";
                    bubble.thinkBox.open = !split.closed;
                    bubble.thinkContent.textContent = split.think;
                  }
                  if (split.answer) {
                    bubble.body.textContent = split.answer;
                  }
                }
              }
              const elapsedS = Math.max(0.001, (performance.now() - tFirst) / 1000);
              const liveTps = tokenCount / elapsedS;
              bubble.liveState.textContent = `Streaming · ~${liveTps.toFixed(0)} tok/s`;
              $("hudDecode").textContent = `${liveTps.toFixed(0)} tok/s`;
              feed.scrollTop = feed.scrollHeight;
            }
          }
        }

        let finalAnswer = "";
        if (gotSeparateReasoning) {
          if (thinkAccum) {
            bubble.thinkBox.style.display = "block";
            bubble.thinkBox.open = false;
            bubble.thinkContent.textContent = thinkAccum;
          }
          finalAnswer = contentAccum;
        } else {
          const split = splitThinkStream(rawAccum, thinking);
          if (split.think) {
            bubble.thinkBox.style.display = "block";
            bubble.thinkBox.open = false;
            bubble.thinkContent.textContent = split.think;
          }
          finalAnswer = split.answer || (split.closed ? "" : rawAccum);
        }
        bubble.body.innerHTML = renderRichText(finalAnswer);
        bubble.liveState.textContent = "Готово";
        bubble.liveState.style.color = "var(--emerald)";
        if (finalTimings) renderTimingsBar(bubble.timings, finalTimings, finalUsage);
        state.chatHistory.push({ role: "assistant", content: finalAnswer });
      } else {
        const data = await resp.json();
        const msg = data.choices && data.choices[0] && data.choices[0].message;
        const reasoning = msg && msg.reasoning_content;
        const content = (msg && msg.content) || "";
        if (reasoning) {
          bubble.thinkBox.style.display = "block";
          bubble.thinkBox.open = false;
          bubble.thinkContent.textContent = reasoning;
        }
        bubble.body.innerHTML = renderRichText(content);
        bubble.liveState.textContent = "Готово";
        bubble.liveState.style.color = "var(--emerald)";
        renderTimingsBar(bubble.timings, data.timings, data.usage);
        state.chatHistory.push({ role: "assistant", content });
      }
      feed.scrollTop = feed.scrollHeight;
    } catch (err) {
      if (err.name === "AbortError") {
        bubble.liveState.textContent = "Остановлено";
        bubble.liveState.style.color = "var(--amber)";
      } else {
        bubble.liveState.textContent = "Ошибка";
        bubble.liveState.style.color = "var(--coral)";
        bubble.body.innerHTML = `<span style="color:var(--coral);">${escapeHtml(err.message)}</span>`;
      }
    } finally {
      state.generating = false;
      state.abortCtrl = null;
      $("sendChatBtn").disabled = false;
      $("stopChatBtn").style.display = "none";
      pollStatus();
    }
  }

  function init() {
    bindTabs();

    document.querySelectorAll("#benchFilterPills .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#benchFilterPills .pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.benchFilter = btn.dataset.filter;
        renderBenchmarks();
      });
    });

    $("lanCopyBtn").addEventListener("click", () => {
      copyText($("lanCopyBtn").dataset.copyVal || window.location.origin);
    });

    document.addEventListener("click", (e) => {
      const targetBtn = e.target.closest("[data-copy-target]");
      if (targetBtn) {
        const el = $(targetBtn.dataset.copyTarget);
        if (el) copyText(el.textContent.trim());
        return;
      }
      const codeBtn = e.target.closest("[data-copy-code]");
      if (codeBtn) {
        const pre = codeBtn.parentElement && codeBtn.parentElement.querySelector("pre");
        if (pre) copyText(pre.textContent);
      }
      const rmImgBtn = e.target.closest("[data-remove-img]");
      if (rmImgBtn) {
        const idx = parseInt(rmImgBtn.dataset.removeImg, 10);
        if (Number.isInteger(idx) && idx >= 0 && idx < state.pendingImages.length) {
          state.pendingImages.splice(idx, 1);
          renderPendingImages();
        }
      }
    });

    document.querySelectorAll("[data-inspect]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const url = btn.dataset.inspect;
        const out = $("inspectorOut");
        out.textContent = `Запрос ${url}…`;
        try {
          const r = await fetch(url, { cache: "no-store" });
          const j = await r.json();
          out.textContent = JSON.stringify(j, null, 2);
        } catch (err) {
          out.textContent = `Ошибка: ${err.message}`;
        }
      });
    });

    $("chatModeSelect").addEventListener("change", syncModeControls);
    if ($("chatEffortSelect")) {
      $("chatEffortSelect").addEventListener("change", syncEffortControls);
      syncEffortControls();
    }
    $("chatTempRange").addEventListener("input", () => {
      $("chatModeSelect").value = "custom";
      updateTempLabel();
    });
    updateTempLabel();

    $("sendChatBtn").addEventListener("click", () => sendChat());
    $("stopChatBtn").addEventListener("click", () => {
      if (state.abortCtrl) state.abortCtrl.abort();
    });

    $("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChat();
      }
    });

    document.querySelectorAll("#presetChips .chip-btn").forEach((chip) => {
      chip.addEventListener("click", () => {
        sendChat(chip.dataset.prompt);
      });
    });

    if ($("attachImageBtn") && $("chatImageInput")) {
      $("attachImageBtn").addEventListener("click", () => $("chatImageInput").click());
      $("chatImageInput").addEventListener("change", (e) => {
        const files = Array.from(e.target.files || []);
        files.forEach(addImageFile);
        e.target.value = "";
      });
    }

    $("chatInput").addEventListener("paste", (e) => {
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      let added = false;
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const f = item.getAsFile();
          if (f) {
            addImageFile(f);
            added = true;
          }
        }
      }
      if (added) {
        e.preventDefault();
        showToast("Изображение вставлено из буфера");
      }
    });

    const stage = $("chatStage");
    if (stage) {
      let dragDepth = 0;
      stage.addEventListener("dragenter", (e) => {
        e.preventDefault();
        dragDepth += 1;
        stage.classList.add("drag-over");
      });
      stage.addEventListener("dragover", (e) => {
        e.preventDefault();
      });
      stage.addEventListener("dragleave", () => {
        dragDepth = Math.max(0, dragDepth - 1);
        if (dragDepth === 0) stage.classList.remove("drag-over");
      });
      stage.addEventListener("drop", (e) => {
        e.preventDefault();
        dragDepth = 0;
        stage.classList.remove("drag-over");
        const files = Array.from((e.dataTransfer && e.dataTransfer.files) || []);
        files.forEach(addImageFile);
      });
    }

    $("clearChatBtn").addEventListener("click", () => {
      state.chatHistory = [];
      state.pendingImages = [];
      renderPendingImages();
      $("chatFeed").innerHTML = `
        <div class="msg assistant">
          <div class="msg-role"><span>Qwen4-35B-A3B · ${state.status && state.status.engine ? state.status.engine.num_gpus : 1}× RTX 4090</span><span>Контекст очищен</span></div>
          <div class="msg-body">Диалог очищен. Введи новый запрос или нажми на пресет слева.</div>
        </div>
      `;
    });

    loadBenchmarks();
    pollStatus();
    setInterval(pollStatus, 1500);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
