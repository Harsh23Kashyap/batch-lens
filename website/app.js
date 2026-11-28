(() => {
  "use strict";
  const methods = ["released", "masked-last", "unmasked-real", "stable"];
  const names = {
    released: "Released call shape",
    "masked-last": "Mask + last position",
    "unmasked-real": "No mask + real token",
    stable: "Mask + real token",
  };
  const probeNames = {
    gsm8k: "GSM8K",
    math: "MATH",
    aime: "AIME",
    knowlogic: "KnowLogic",
  };
  const state = {
    probe: "gsm8k",
    side: "right",
    schedule: "hash",
    index: 0,
    query: "",
    flips: false,
    toySide: "right",
    toyLength: 7,
    toyWidth: 12,
  };
  let data, anchors, records, boundContent, playTimer;
  const $ = (id) => document.getElementById(id);
  const number = (value) => value.toFixed(6);
  const key = (id, method) =>
    [id, state.side, state.schedule, method].join("|");

  function matching() {
    return data.sample.selected.filter((row) => {
      if (!String(row.id).includes(state.query.trim())) return false;
      if (!state.flips) return true;
      const anchor = anchors.get(row.id).scores[state.probe];
      return methods.some(
        (method) =>
          records.get(key(row.id, method)).scores[state.probe] > 0.5 !==
          anchor > 0.5,
      );
    });
  }

  function ribbon(row, width, current, interactive = true) {
    const fraction = (100 * row.length) / width;
    const start = state.side === "left" ? 100 - fraction : 0;
    const cursor = state.side === "left" ? 100 : fraction;
    const inner = `<span>Row ${row.id}</span><span class="ribbon-track"><span class="ribbon-fill" style="width:${fraction}%;margin-left:${start}%"></span><span class="ribbon-cursor" style="left:${cursor}%"></span></span><span class="token-count">${row.length}</span>`;
    return interactive
      ? `<button class="ribbon-row batch-ribbon${current ? " current" : ""}" data-case="${row.id}" aria-pressed="${current}" aria-label="Inspect source row ${row.id}, ${row.length} real tokens">${inner}</button>`
      : `<div class="ribbon-row">${inner}</div>`;
  }

  function announce(message) {
    $("selection-status").textContent = message;
  }

  function scatter(selectedId) {
    const x = (v) => 88 + v * 536;
    const y = (v) => 292 - v * 240;
    const ticks = [0, 0.5, 1]
      .map(
        (value) =>
          `<line x1="88" x2="624" y1="${y(value)}" y2="${y(value)}" class="plot-grid"/><text x="72" y="${y(value) + 5}" text-anchor="end">${value}</text><text x="${x(value)}" y="318" text-anchor="middle">${value}</text>`,
      )
      .join("");
    const points = data.records.filter(
      (row) =>
        row.side === state.side && ["released", "stable"].includes(row.method),
    );
    const circles = points
      .map((row) => {
        const cx = x(anchors.get(row.id).scores[state.probe]);
        const cy = y(row.scores[state.probe]);
        const radius = row.id === selectedId ? 5 : 3;
        const classes = `plot-dot ${row.method}${row.id === selectedId ? " selected" : ""}`;
        return row.method === "stable"
          ? `<rect x="${cx - radius}" y="${cy - radius}" width="${2 * radius}" height="${2 * radius}" class="${classes}"/>`
          : `<circle cx="${cx}" cy="${cy}" r="${radius}" class="${classes}"/>`;
      })
      .join("");
    $("scatter").innerHTML =
      `<svg viewBox="0 0 680 365" role="img" aria-label="${probeNames[state.probe]} probe, ${state.side} padding: all 128 scheduled scores per adapter against singleton anchors; exact selected values are in the table above"><text x="88" y="24">Batched score</text>${ticks}<line x1="88" y1="292" x2="624" y2="52" class="plot-reference"/>${circles}<text x="624" y="350" text-anchor="end">Singleton score</text></svg>`;
  }

  function render(shouldAnnounce = false) {
    if (!data) return;
    const available = matching();
    state.index = Math.max(0, Math.min(state.index, available.length - 1));
    $("filter-count").textContent =
      `${available.length} of 64 source rows match. Order is fixed before scores.`;
    $("empty").hidden = available.length !== 0;
    $("case-view").hidden = available.length === 0;
    document
      .querySelectorAll("[data-probe]")
      .forEach((node) =>
        node.setAttribute(
          "aria-pressed",
          String(node.dataset.probe === state.probe),
        ),
      );
    document
      .querySelectorAll("[data-side]")
      .forEach((node) =>
        node.setAttribute(
          "aria-pressed",
          String(node.dataset.side === state.side),
        ),
      );
    document
      .querySelectorAll("[data-schedule]")
      .forEach((node) =>
        node.setAttribute(
          "aria-pressed",
          String(node.dataset.schedule === state.schedule),
        ),
      );
    const groups = data.summary.groups.filter(
      (row) => row.side === state.side && row.probe === state.probe,
    );
    $("comparison-label").textContent =
      `${probeNames[state.probe]} · ${state.side} padding · full 0–1 drift axis`;
    $("group-chart").innerHTML = methods
      .map((method) => {
        const row = groups.find((item) => item.method === method);
        return `<div class="group-row ${method}"><div class="group-label">${names[method]}<br><span class="quiet">${row.flips}/128 flips</span></div><div class="group-track" aria-hidden="true"><div class="group-fill" style="--drift:${100 * row.mean}%"></div></div><div class="group-value">${number(row.mean)}<br><span class="quiet">mean drift</span></div></div>`;
      })
      .join("");
    if (!available.length) {
      scatter(null);
      if (shouldAnnounce)
        announce(
          "No saved cases match these filters. Use Show all cases to reset.",
        );
      return;
    }
    const row = available[state.index];
    scatter(row.id);
    const anchor = anchors.get(row.id).scores[state.probe];
    const chosen = methods.map((method) => records.get(key(row.id, method)));
    const selected = chosen[0];
    const order = data.sample.schedules[state.schedule];
    const batchIds = order.slice(selected.batch * 8, selected.batch * 8 + 8);
    $("case-position").textContent =
      `Case ${state.index + 1} of ${available.length} · ${probeNames[state.probe]} probe`;
    $("case-title").textContent = `Source row ${row.id}`;
    $("case-meta").textContent =
      `${row.length} real tokens · ${state.side} padding · ${state.schedule === "hash" ? "hash-ordered" : "length-sorted"} batch ${selected.batch + 1} of 8`;
    $("case-index").max = String(available.length - 1);
    $("case-index").value = String(state.index);
    $("case-range-value").textContent =
      `${state.index + 1} / ${available.length}`;
    $("previous").disabled = state.index === 0;
    $("next").disabled = state.index === available.length - 1;
    $("batch-width").textContent = `${selected.padded_length} positions`;
    $("batch-ribbons").innerHTML = batchIds
      .map((id) =>
        ribbon(
          data.sample.selected.find((item) => item.id === id),
          selected.padded_length,
          id === row.id,
        ),
      )
      .join("");
    $("anchor-score").textContent = number(anchor);
    $("adapter-scores").innerHTML = chosen
      .map((item) => {
        const score = item.scores[state.probe];
        const flip = score > 0.5 !== anchor > 0.5;
        return `<div class="score-row ${item.method}"><div class="score-top"><span>${names[item.method]}</span><strong>${number(score)}</strong></div><div class="score-track" aria-hidden="true" style="--score:${100 * score}%;--anchor:${100 * anchor}%"><span class="score-fill"></span><span class="anchor-tick"></span></div><p class="score-note">Drift ${number(Math.abs(score - anchor))} · index ${item.pooled_index}${flip ? " · 0.5 flip" : ""}</p></div>`;
      })
      .join("");
    $("case-table").innerHTML = chosen
      .map((item) => {
        const score = item.scores[state.probe];
        return `<tr><th scope="row">${names[item.method]}</th><td>${number(score)}</td><td>${number(Math.abs(score - anchor))}</td><td>${item.pooled_index}</td><td>${score > 0.5 !== anchor > 0.5 ? "Yes" : "No"}</td></tr>`;
      })
      .join("");
    $("case-hash").textContent =
      `Tokenized input SHA-256: ${row.prompt_sha256}. Original question SHA-256: ${row.question_sha256}. Source text is not published.`;
    if (shouldAnnounce)
      announce(
        `Source row ${row.id}, ${row.length} real tokens. ${probeNames[state.probe]} probe, ${state.side} padding, ${state.schedule} order. Singleton score ${number(anchor)}.`,
      );
  }

  function toy() {
    const length = state.toyLength;
    state.toyWidth = Math.max(length, state.toyWidth);
    const width = state.toyWidth;
    const start = state.toySide === "right" ? 0 : width - length;
    const lastReal = start + length - 1;
    const mask = Array.from({ length: width }, (_, i) =>
      Number(i >= start && i < start + length),
    );
    $("toy-length").value = String(length);
    $("toy-width").min = String(length);
    $("toy-width").value = String(width);
    $("toy-length-out").textContent = String(length);
    $("toy-width-out").textContent = String(width);
    document
      .querySelectorAll("[data-toy-side]")
      .forEach((node) =>
        node.setAttribute(
          "aria-pressed",
          String(node.dataset.toySide === state.toySide),
        ),
      );
    const rows = [
      ["Token", (i) => (mask[i] ? `t${i - start}` : "pad")],
      ["Index", (i) => i],
      ["Mask", (i) => mask[i]],
      [
        "Valid pos.",
        (i) => Math.max(0, mask.slice(0, i + 1).reduce((a, b) => a + b, 0) - 1),
      ],
    ];
    $("toy-grid").innerHTML = rows
      .map(
        ([label, value], rowIndex) =>
          `<div class="toy-row" style="--width:${width}"><span class="toy-label">${label}</span>${mask.map((real, i) => `<span class="toy-cell ${rowIndex === 0 ? (real ? "real" : "pad") : ""}${i === lastReal ? " pooled" : ""}">${value(i)}</span>`).join("")}</div>`,
      )
      .join("");
    $("toy-explanation").innerHTML =
      `<p>Last sequence position<strong>index ${width - 1}</strong>${mask[width - 1] ? "Reads a real token." : "Reads padding."}</p><p>Last real token<strong>index ${lastReal}</strong>Valid-token position ${length - 1}. ${state.toySide === "left" && start ? "The mask also excludes leading padding from attention." : "Trailing padding follows the real input in a causal decoder."}</p>`;
  }

  function resetFilters() {
    state.query = "";
    state.flips = false;
    state.index = 0;
    $("case-search").value = "";
    $("flips-only").checked = false;
    render(true);
  }

  function exportCase() {
    const row = matching()[state.index];
    if (!row) return;
    const output = {
      study: "Batch Lens",
      source: row,
      probe: state.probe,
      padding: state.side,
      schedule: state.schedule,
      singleton: anchors.get(row.id),
      adapters: methods.map((method) => records.get(key(row.id, method))),
      interpretation:
        "Saved sigmoid scores. Batch invariance does not establish correctness or calibrated probabilities.",
    };
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(output, null, 2) + "\n"], {
        type: "application/json",
      }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = `batch-lens-row-${row.id}-${state.probe}-${state.side}-${state.schedule}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    announce(`Saved the recorded results for source row ${row.id}.`);
  }

  function preference(name, fallback) {
    try {
      return localStorage.getItem("batch-lens-" + name) || fallback;
    } catch {
      return fallback;
    }
  }

  function savePreference(name, value) {
    try {
      localStorage.setItem("batch-lens-" + name, value);
    } catch {
      /* Preferences are optional in restricted browsers. */
    }
  }

  function setMotion(on) {
    document.documentElement.dataset.motion = on ? "on" : "off";
    $("motion").textContent = on ? "Motion on" : "Motion off";
    $("motion").setAttribute("aria-pressed", String(on));
    if (!on) document.body.classList.remove("playing");
  }

  function bind() {
    if (!$("replay-app") || boundContent === $("replay-app")) return;
    boundContent = $("replay-app");
    document
      .querySelectorAll("[data-probe],[data-side],[data-schedule]")
      .forEach((node) =>
        node.addEventListener("click", () => {
          const field = ["probe", "side", "schedule"].find(
            (name) => node.dataset[name],
          );
          state[field] = node.dataset[field];
          render(true);
        }),
      );
    $("case-search").addEventListener("input", (event) => {
      state.query = event.target.value;
      state.index = 0;
      render(true);
    });
    $("flips-only").addEventListener("change", (event) => {
      state.flips = event.target.checked;
      state.index = 0;
      render(true);
    });
    $("case-index").addEventListener("input", (event) => {
      state.index = Number(event.target.value);
      render(true);
    });
    $("previous").addEventListener("click", () => {
      state.index -= 1;
      render(true);
    });
    $("next").addEventListener("click", () => {
      state.index += 1;
      render(true);
    });
    $("batch-ribbons").addEventListener("click", (event) => {
      const node = event.target.closest("[data-case]");
      if (!node) return;
      const index = matching().findIndex(
        (row) => row.id === Number(node.dataset.case),
      );
      if (index >= 0) {
        state.index = index;
        render(true);
      } else {
        announce(
          "That companion is outside the current filter. Clear the filters to inspect it.",
        );
      }
    });
    $("clear-filter").addEventListener("click", resetFilters);
    $("reset").addEventListener("click", () => {
      Object.assign(state, { probe: "gsm8k", side: "right", schedule: "hash" });
      resetFilters();
    });
    $("export-case").addEventListener("click", exportCase);
    $("retry").addEventListener("click", load);
    $("toy-length").addEventListener("input", (event) => {
      state.toyLength = Number(event.target.value);
      toy();
    });
    $("toy-width").addEventListener("input", (event) => {
      state.toyWidth = Number(event.target.value);
      toy();
    });
    document.querySelectorAll("[data-toy-side]").forEach((node) =>
      node.addEventListener("click", () => {
        state.toySide = node.dataset.toySide;
        toy();
      }),
    );
    $("toy-reset").addEventListener("click", () => {
      Object.assign(state, { toySide: "right", toyLength: 7, toyWidth: 12 });
      toy();
    });
    $("animate").addEventListener("click", () => {
      if (
        document.documentElement.dataset.motion === "off" ||
        matchMedia("(prefers-reduced-motion: reduce)").matches
      ) {
        announce(
          "Motion is disabled. Rust notches mark the last real token in each sequence.",
        );
        return;
      }
      clearTimeout(playTimer);
      document.body.classList.remove("playing");
      const cursors = Array.from(
        document.querySelectorAll("#hero-ribbons .ribbon-cursor"),
      );
      const distances = cursors.map((cursor) => {
        const track = cursor.parentElement;
        const fraction =
          parseFloat(
            track.closest(".ribbon-row").style.getPropertyValue("--length"),
          ) / 100;
        return track.clientWidth * (1 - fraction) - 3;
      });
      cursors.forEach((cursor, index) =>
        cursor.style.setProperty("--travel", distances[index] + "px"),
      );
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          document.body.classList.add("playing");
          playTimer = setTimeout(
            () => document.body.classList.remove("playing"),
            1500,
          );
        }),
      );
    });
    $("motion").addEventListener("click", () => {
      const on = document.documentElement.dataset.motion !== "on";
      setMotion(on);
      savePreference("motion", on ? "on" : "off");
    });
    $("theme").addEventListener("click", () => {
      const dark = document.documentElement.dataset.theme !== "dark";
      document.documentElement.dataset.theme = dark ? "dark" : "light";
      $("theme").textContent = dark ? "Light view" : "Dark view";
      $("theme").setAttribute("aria-pressed", String(dark));
      savePreference("theme", dark ? "dark" : "light");
    });
    const dark = preference("theme", "light") === "dark";
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    $("theme").textContent = dark ? "Light view" : "Dark view";
    $("theme").setAttribute("aria-pressed", String(dark));
    setMotion(
      preference(
        "motion",
        matchMedia("(prefers-reduced-motion: reduce)").matches ? "off" : "on",
      ) === "on",
    );
    toy();
    if (data) {
      $("loading").hidden = true;
      $("replay-app").hidden = false;
      render();
    }
  }

  async function load() {
    $("loading").hidden = false;
    $("load-error").hidden = true;
    $("replay-app").hidden = true;
    try {
      const response = await fetch("data.json?v=DATA_VERSION");
      if (!response.ok) throw new Error("HTTP " + response.status);
      const candidate = await response.json();
      if (
        candidate.sample.selected.length !== 64 ||
        candidate.records.length !== 1088 ||
        candidate.summary.score_count !== 4352
      )
        throw new Error("Incomplete run");
      data = candidate;
      anchors = new Map(
        data.records
          .filter((row) => row.method === "singleton")
          .map((row) => [row.id, row]),
      );
      records = new Map(
        data.records
          .filter((row) => row.method !== "singleton")
          .map((row) => [
            [row.id, row.side, row.schedule, row.method].join("|"),
            row,
          ]),
      );
      $("replay-app").hidden = false;
      render();
    } catch {
      $("load-error").hidden = false;
      announce(
        "Measured data could not be loaded. Retry results is available.",
      );
    } finally {
      $("loading").hidden = true;
    }
  }

  document.addEventListener("ui-content-restored", () => {
    boundContent = null;
    bind();
  });
  bind();
  load();
})();
