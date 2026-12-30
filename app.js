/* =========================================================
   Learning Machine — Minimalist Reading Web App
   Reads local Markdown curriculum files directly.
   Supports deep section navigation (#module/section).
   ========================================================= */

const MODULES = [
  {
    id: "overview",
    file: "./README.md",
    group: "Bắt đầu",
    shortTitle: "Tổng quan & Cây kiến thức",
    sub: "Lộ trình 20/80 & Bản đồ 17 câu hỏi"
  },
  {
    id: "00-foundations",
    file: "./00-foundations/README.md",
    group: "Thân cây (Bắt buộc trước)",
    shortTitle: "00. Foundations (Toán, ML & DL)",
    sub: "Level 0 – 1 • Nền tảng cốt lõi"
  },
  {
    id: "01-nlp-and-llm",
    file: "./01-nlp-and-llm/README.md",
    group: "4 Nhánh chuyên sâu",
    shortTitle: "01. NLP & Large Language Models",
    sub: "Level 2 – 4 • RNN, Transformer, LoRA"
  },
  {
    id: "02-rl-and-alignment",
    file: "./02-rl-and-alignment/README.md",
    group: "4 Nhánh chuyên sâu",
    shortTitle: "02. RL & LLM Alignment",
    sub: "Level 2 – 4 • MDP, PPO, DPO, GRPO"
  },
  {
    id: "03-computer-vision",
    file: "./03-computer-vision/README.md",
    group: "4 Nhánh chuyên sâu",
    shortTitle: "03. Computer Vision & 3D",
    sub: "Level 2 – 4 • Pixel, Geometry, CNN, ViT"
  },
  {
    id: "04-generative-ai-diffusion",
    file: "./04-generative-ai-diffusion/README.md",
    group: "4 Nhánh chuyên sâu",
    shortTitle: "04. Generative AI & Diffusion",
    sub: "Level 2 – 4 • GAN, FID, Diffusion, DiT"
  }
];

const STORAGE_KEYS = {
  theme: "lm_theme",
  fontSize: "lm_font_size",
  doneLessons: "lm_done_lessons",
  quizMode: "lm_quiz_mode",
  lessonCounts: "lm_lesson_counts"
};

let state = {
  currentId: "overview",
  currentSection: null,
  theme: localStorage.getItem(STORAGE_KEYS.theme) || "light",
  fontSize: parseFloat(localStorage.getItem(STORAGE_KEYS.fontSize)) || 16.5,
  quizMode: localStorage.getItem(STORAGE_KEYS.quizMode) === "true",
  doneLessons: JSON.parse(localStorage.getItem(STORAGE_KEYS.doneLessons) || "{}"),
  lessonCounts: JSON.parse(localStorage.getItem(STORAGE_KEYS.lessonCounts) || "{}"),
  moduleLessons: {} // { modId: [{ code, id, title }] }
};

const els = {
  layout: document.getElementById("layout"),
  sidebarToggle: document.getElementById("sidebarToggle"),
  backdrop: document.getElementById("backdrop"),
  navList: document.getElementById("navList"),
  article: document.getElementById("article"),
  pager: document.getElementById("pager"),
  tocList: document.getElementById("tocList"),
  currentModuleTitle: document.getElementById("currentModuleTitle"),
  progressText: document.getElementById("progressText"),
  progressFill: document.getElementById("progressFill"),
  quizModeBtn: document.getElementById("quizModeBtn"),
  quizModeState: document.getElementById("quizModeState"),
  glossaryBtn: document.getElementById("glossaryBtn"),
  symBackdrop: document.getElementById("symBackdrop"),
  symDrawer: document.getElementById("symDrawer"),
  symDrawerHeading: document.getElementById("symDrawerHeading"),
  symDrawerBody: document.getElementById("symDrawerBody"),
  symDrawerClose: document.getElementById("symDrawerClose"),
  symTooltip: document.getElementById("symTooltip"),
  fontDec: document.getElementById("fontDec"),
  fontInc: document.getElementById("fontInc"),
  themeBtns: document.querySelectorAll(".theme-btn")
};

/* ---------- Slug & Route Helpers ---------- */
function lessonCodeToId(code) {
  return code.toLowerCase().replace(/[^a-z0-9]+/g, "-"); // "L2a.1" -> "l2a-1"
}

function headingToId(rawText, index) {
  const lessonMatch = rawText.match(/^(L\d+[a-z]?\.\d+)\b/i);
  if (lessonMatch) return lessonCodeToId(lessonMatch[1]);

  const levelMatch = rawText.match(/\bLEVEL\s+(\d+[a-z]?)\b/i);
  if (levelMatch) return `level-${levelMatch[1].toLowerCase()}`;

  return `sec-${index}-${rawText
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 40)}`;
}

function parseRouteFromHash() {
  const raw = window.location.hash.replace(/^#/, "").trim();
  if (!raw || raw === "agy-iframe") {
    return { modId: "overview", sectionId: null };
  }
  const [modPart, ...secParts] = raw.split("/");
  const sectionId = secParts.length ? secParts.join("/") : null;
  if (MODULES.some((m) => m.id === modPart)) {
    return { modId: modPart, sectionId };
  }
  return { modId: "overview", sectionId: null };
}

function navigateTo(modId, sectionId = null) {
  const targetHash = sectionId ? `#${modId}/${sectionId}` : `#${modId}`;
  els.layout.classList.remove("sidebar-open-mobile");

  if (modId === state.currentId) {
    if (window.location.hash !== targetHash) {
      history.replaceState(null, "", targetHash);
    }
    if (sectionId) {
      scrollToSection(sectionId);
    } else {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
    return;
  }

  window.location.hash = targetHash;
}

function scrollToSection(sectionId) {
  if (!sectionId) return;
  const target =
    document.getElementById(sectionId) ||
    document.getElementById(lessonCodeToId(sectionId));
  if (target) {
    state.currentSection = target.id;
    target.scrollIntoView({ behavior: "smooth", block: "start" });
    highlightActiveSection(target.id);
  }
}

function highlightActiveSection(activeId) {
  els.tocList.querySelectorAll(".toc-link").forEach((l) => {
    l.classList.toggle("active", l.dataset.secId === activeId);
  });
  els.navList.querySelectorAll(".nav-subitem").forEach((l) => {
    l.classList.toggle("active", l.dataset.secId === activeId);
  });
}

/* ---------- Theme & Preferences ---------- */
function applyTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(STORAGE_KEYS.theme, theme);

  els.themeBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.themeVal === theme);
  });

  if (window.mermaid) {
    window.mermaid.initialize({
      startOnLoad: false,
      theme: theme === "dark" ? "dark" : "neutral",
      fontFamily: "Be Vietnam Pro, sans-serif",
      flowchart: {
        htmlLabels: true,
        padding: 16,
        nodeSpacing: 32,
        rankSpacing: 46
      }
    });
  }
}

function applyFontSize(size) {
  state.fontSize = Math.min(21, Math.max(14, size));
  document.documentElement.style.setProperty("--font-size", `${state.fontSize}px`);
  localStorage.setItem(STORAGE_KEYS.fontSize, String(state.fontSize));
}

function applyQuizMode(enabled) {
  state.quizMode = enabled;
  localStorage.setItem(STORAGE_KEYS.quizMode, String(enabled));
  els.quizModeBtn.classList.toggle("active", enabled);
  els.quizModeState.textContent = enabled ? "Bật" : "Tắt";
  updateCheckpointBlur();
}

/* ---------- Navigation & Progress ---------- */
function renderSidebar() {
  els.navList.innerHTML = "";
  let lastGroup = null;

  MODULES.forEach((mod) => {
    if (mod.group !== lastGroup) {
      const label = document.createElement("div");
      label.className = "nav-group-label";
      label.textContent = mod.group;
      els.navList.appendChild(label);
      lastGroup = mod.group;
    }

    const isActive = mod.id === state.currentId;
    const a = document.createElement("a");
    a.href = `#${mod.id}`;
    a.className = "nav-item" + (isActive ? " active" : "");

    const doneInMod = Object.keys(state.doneLessons).filter(
      (k) => k.startsWith(`${mod.id}::`) && state.doneLessons[k]
    ).length;
    const totalInMod = state.lessonCounts[mod.id] || 0;
    const badgeHtml =
      totalInMod > 0 ? `<span class="nav-badge">${doneInMod}/${totalInMod}</span>` : "";

    a.innerHTML = `
      <div class="nav-item-row">
        <span>${mod.shortTitle}</span>
        ${badgeHtml}
      </div>
      <span class="nav-item-sub">${mod.sub}</span>
    `;

    a.addEventListener("click", (e) => {
      e.preventDefault();
      navigateTo(mod.id, null);
    });

    els.navList.appendChild(a);

    // Show clickable sub-lessons tree directly under the active module
    const lessons = state.moduleLessons[mod.id];
    if (isActive && lessons && lessons.length > 0) {
      const sublist = document.createElement("div");
      sublist.className = "nav-sublist";
      lessons.forEach((item) => {
        const key = `${mod.id}::${item.code}`;
        const isDone = Boolean(state.doneLessons[key]);
        const subA = document.createElement("a");
        subA.href = `#${mod.id}/${item.id}`;
        subA.dataset.secId = item.id;
        subA.className =
          "nav-subitem" +
          (isDone ? " done" : "") +
          (state.currentSection === item.id ? " active" : "");
        subA.innerHTML = `
          <span class="nav-sub-dot">${isDone ? "✓" : "•"}</span>
          <span>${item.shortLabel}</span>
        `;
        subA.addEventListener("click", (e) => {
          e.preventDefault();
          navigateTo(mod.id, item.id);
        });
        sublist.appendChild(subA);
      });
      els.navList.appendChild(sublist);
    }
  });

  updateOverallProgress();
}

function updateOverallProgress() {
  const totalLessons = Object.values(state.lessonCounts).reduce((a, b) => a + b, 0);
  const doneCount = Object.values(state.doneLessons).filter(Boolean).length;
  const pct = totalLessons > 0 ? Math.round((doneCount / totalLessons) * 100) : 0;

  els.progressText.textContent =
    totalLessons > 0 ? `${doneCount}/${totalLessons} (${pct}%)` : "0%";
  els.progressFill.style.width = `${pct}%`;
}

function renderPager(modIndex) {
  const prev = MODULES[modIndex - 1];
  const next = MODULES[modIndex + 1];
  let html = "";

  if (prev) {
    html += `
      <a class="pager-btn prev" href="#${prev.id}">
        <span class="pager-label">← Bài trước</span>
        <span class="pager-title">${prev.shortTitle}</span>
      </a>
    `;
  }
  if (next) {
    html += `
      <a class="pager-btn next" href="#${next.id}">
        <span class="pager-label">Bài tiếp theo →</span>
        <span class="pager-title">${next.shortTitle}</span>
      </a>
    `;
  }
  els.pager.innerHTML = html;
}

/* ---------- Safe Math + Markdown Rendering ---------- */
function renderMarkdownWithMath(mdText) {
  const mathTokens = [];
  const codeTokens = [];

  // 1. Protect fenced code blocks & inline code from math regex
  let text = mdText.replace(/```[\s\S]*?```/g, (m) => {
    const idx = codeTokens.push(m) - 1;
    return `@@CODEBLOCK_${idx}@@`;
  });
  text = text.replace(/`[^`\n]+`/g, (m) => {
    const idx = codeTokens.push(m) - 1;
    return `@@CODEINLINE_${idx}@@`;
  });

  // 2. Extract display math $$...$$
  text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr) => {
    const idx = mathTokens.push({ expr: expr.trim(), display: true }) - 1;
    return `@@MATH_${idx}@@`;
  });

  // 3. Extract inline math $...$ (avoid matching currency like $100)
  text = text.replace(/(?<!\\)\$([^\n$]+?)(?<!\\)\$/g, (full, expr) => {
    if (/^\d/.test(expr.trim()) && !/[a-zA-Z\\^_{}]/.test(expr)) {
      return full;
    }
    const idx = mathTokens.push({ expr: expr.trim(), display: false }) - 1;
    return `@@MATH_${idx}@@`;
  });

  // 4. Restore code before marked parses
  text = text.replace(/@@CODEINLINE_(\d+)@@/g, (_, i) => codeTokens[Number(i)]);
  text = text.replace(/@@CODEBLOCK_(\d+)@@/g, (_, i) => codeTokens[Number(i)]);

  // 5. Parse Markdown
  let html = window.marked.parse(text, { gfm: true, breaks: false });

  // 6. Restore & render math via KaTeX
  html = html.replace(/@@MATH_(\d+)@@/g, (_, i) => {
    const { expr, display } = mathTokens[Number(i)];
    if (!window.katex) return expr;
    try {
      const rendered = window.katex.renderToString(expr, {
        displayMode: display,
        throwOnError: false
      });
      return display ? `<div class="math-display">${rendered}</div>` : rendered;
    } catch {
      return `<code>${expr}</code>`;
    }
  });

  return html;
}

/* ---------- Make ASCII Trees & Inline Lesson Refs Clickable ---------- */
function linkifyAsciiTrees(modId, headingIdSet) {
  els.article.querySelectorAll("pre code").forEach((codeEl) => {
    if (codeEl.classList.contains("language-mermaid")) return;
    const text = codeEl.textContent || "";
    // Detect module tree blocks containing tree-drawing characters & LEVEL / Lx.y items
    if (!/[├└]──/.test(text) || !/LEVEL\s+\d|L\d+[a-z]?\.\d+/.test(text)) return;

    const lines = text.split("\n");
    const htmlLines = lines.map((line) => {
      const escaped = line
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");

      const lessonMatch = escaped.match(/(.*?(?:├──|└──)\s*)(L\d+[a-z]?\.\d+.*)/);
      if (lessonMatch) {
        const prefix = lessonMatch[1];
        const label = lessonMatch[2];
        const code = label.match(/^(L\d+[a-z]?\.\d+)/i)[1];
        const targetId = lessonCodeToId(code);
        if (headingIdSet.has(targetId)) {
          return `${prefix}<a class="tree-link" href="#${modId}/${targetId}" data-jump-mod="${modId}" data-jump-sec="${targetId}">${label}</a>`;
        }
      }

      const levelMatch = escaped.match(/(.*?(?:├──|└──)\s*)(LEVEL\s+(\d+[a-z]?).*)/i);
      if (levelMatch) {
        const prefix = levelMatch[1];
        const label = levelMatch[2];
        const targetId = `level-${levelMatch[3].toLowerCase()}`;
        if (headingIdSet.has(targetId)) {
          return `${prefix}<a class="tree-link" href="#${modId}/${targetId}" data-jump-mod="${modId}" data-jump-sec="${targetId}">${label}</a>`;
        }
      }

      return escaped;
    });

    codeEl.innerHTML = htmlLines.join("\n");
    codeEl.querySelectorAll("a.tree-link").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        navigateTo(a.dataset.jumpMod, a.dataset.jumpSec);
      });
    });
  });
}

function linkifyInlineLessonRefs(modId, headingIdSet) {
  els.article.querySelectorAll("code").forEach((codeEl) => {
    if (codeEl.closest("pre, a, h1, h2, h3")) return;
    const txt = codeEl.textContent.trim();
    const m = txt.match(/^(L\d+[a-z]?\.\d+)$/i);
    if (!m) return;

    const targetId = lessonCodeToId(m[1]);
    let targetMod = null;
    if (headingIdSet.has(targetId)) {
      targetMod = modId;
    } else if (/^L[01]\.\d+$/i.test(m[1])) {
      targetMod = "00-foundations";
    }
    if (!targetMod) return;

    const a = document.createElement("a");
    a.className = "ref-code-link";
    a.href = `#${targetMod}/${targetId}`;
    a.title = `Nhảy tới mục ${m[1]}`;
    a.addEventListener("click", (e) => {
      e.preventDefault();
      navigateTo(targetMod, targetId);
    });
    codeEl.parentNode.insertBefore(a, codeEl);
    a.appendChild(codeEl);
  });
}

/* ---------- Post-processing DOM ---------- */
function enhanceArticle(modId) {
  // Wrap tables for horizontal scrolling on narrow viewports
  els.article.querySelectorAll("table").forEach((table) => {
    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    table.parentNode.insertBefore(wrap, table);
    wrap.appendChild(table);
  });

  // Intercept internal .md links to stay inside SPA (and jump to section if mentioned!)
  els.article.querySelectorAll("a[href]").forEach((a) => {
    const href = a.getAttribute("href");
    if (!href) return;
    if (href.startsWith("http://") || href.startsWith("https://")) {
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      return;
    }
    if (href.includes("README.md")) {
      const matched = MODULES.find(
        (m) => href.includes(m.id) || (href === "./README.md" && m.id === "overview")
      );
      if (matched) {
        // Check if link text mentions a specific lesson code like (L2.1) or (L3.1)
        const secMatch = a.textContent.match(/\b(L\d+[a-z]?\.\d+)\b/i);
        const secId = secMatch ? lessonCodeToId(secMatch[1]) : null;
        a.setAttribute("href", secId ? `#${matched.id}/${secId}` : `#${matched.id}`);
        a.addEventListener("click", (e) => {
          e.preventDefault();
          navigateTo(matched.id, secId);
        });
      }
    }
  });

  // Render Mermaid diagrams
  const mermaidBlocks = els.article.querySelectorAll("pre code.language-mermaid");
  mermaidBlocks.forEach((codeEl, idx) => {
    const pre = codeEl.parentElement;
    const wrap = document.createElement("div");
    wrap.className = "mermaid-wrap";
    const div = document.createElement("div");
    div.className = "mermaid";
    div.id = `mermaid-${modId}-${idx}`;
    div.textContent = codeEl.textContent;
    wrap.appendChild(div);
    pre.replaceWith(wrap);
  });
  if (mermaidBlocks.length > 0 && window.mermaid) {
    window.mermaid.run({ nodes: els.article.querySelectorAll(".mermaid") }).catch(() => {});
  }

  // Build Right Table of Contents & Add Lesson Checkboxes on H3 (L0.1, L1.2, ...)
  const headings = els.article.querySelectorAll("h2, h3");
  els.tocList.innerHTML = "";
  const headingIdSet = new Set();
  const currentModLessons = [];
  let lessonCount = 0;

  headings.forEach((h, index) => {
    const rawText = h.textContent.trim();
    const slug = headingToId(rawText, index);
    h.id = slug;
    headingIdSet.add(slug);

    // Add checkbox for actual curriculum lessons (L0.x, L1.x, L2.x, L3.x, L4.x)
    const lessonMatch = h.tagName === "H3" && rawText.match(/^(L\d+[a-z]?\.\d+)\b/i);
    if (lessonMatch) {
      lessonCount++;
      const code = lessonMatch[1];
      const key = `${modId}::${code}`;
      const shortLabel = rawText.length > 42 ? rawText.slice(0, 42) + "…" : rawText;
      currentModLessons.push({ code, id: slug, shortLabel });

      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.className = "lesson-check";
      cb.title = "Đánh dấu đã học xong mục này";
      cb.checked = Boolean(state.doneLessons[key]);
      if (cb.checked) h.classList.add("lesson-done");

      cb.addEventListener("change", () => {
        state.doneLessons[key] = cb.checked;
        localStorage.setItem(STORAGE_KEYS.doneLessons, JSON.stringify(state.doneLessons));
        h.classList.toggle("lesson-done", cb.checked);
        renderSidebar();
      });

      const textSpan = document.createElement("span");
      textSpan.innerHTML = h.innerHTML;
      h.innerHTML = "";
      h.appendChild(cb);
      h.appendChild(textSpan);
    }

    const link = document.createElement("a");
    link.href = `#${modId}/${slug}`;
    link.dataset.secId = slug;
    link.className = `toc-link depth-${h.tagName === "H3" ? "3" : "2"}`;
    link.textContent = rawText;
    link.addEventListener("click", (e) => {
      e.preventDefault();
      navigateTo(modId, slug);
    });
    els.tocList.appendChild(link);
  });

  if (modId !== "overview") {
    state.lessonCounts[modId] = lessonCount;
    state.moduleLessons[modId] = currentModLessons;
    localStorage.setItem(STORAGE_KEYS.lessonCounts, JSON.stringify(state.lessonCounts));
  }

  // Make ASCII trees & inline `L0.3` badges clickable!
  linkifyAsciiTrees(modId, headingIdSet);
  linkifyInlineLessonRefs(modId, headingIdSet);

  // In Overview Checkpoint Map table, make `01-nlp-and-llm` (`L4.1`) cells clickable!
  if (modId === "overview") {
    els.article.querySelectorAll("td").forEach((td) => {
      if (td.querySelector("a")) return;
      const html = td.innerHTML;
      const modMatch = html.match(/<code>(0\d-[a-z-]+)<\/code>\s*\((L\d+[a-z]?\.\d+)/i);
      if (modMatch) {
        const targetMod = modMatch[1];
        const targetSec = lessonCodeToId(modMatch[2]);
        const btn = document.createElement("a");
        btn.href = `#${targetMod}/${targetSec}`;
        btn.style.marginLeft = "6px";
        btn.style.fontSize = "12px";
        btn.textContent = "→ Mở bài";
        btn.addEventListener("click", (e) => {
          e.preventDefault();
          navigateTo(targetMod, targetSec);
        });
        td.appendChild(btn);
      }
    });
  }

  setupScrollSpy(headings);
  updateCheckpointBlur();
  enhanceSymbolLegends(modId);
}

/* ---------- Interactive Symbol Deep-Dive Drawer & Tooltips ---------- */
function findSymbolEntry(rawKey, currentModId) {
  const glossary = window.SYMBOL_GLOSSARY || [];
  if (!rawKey) return null;
  const cleaned = rawKey.trim().replace(/\s+/g, " ");

  const matches = glossary.filter((item) =>
    item.matchKeys.some((k) => k === cleaned || cleaned === k.replace(/\s+/g, ""))
  );
  if (!matches.length) return null;

  // Prefer the definition belonging to the current module (e.g. w in Diffusion vs Weight in Foundations)
  return matches.find((m) => m.module === currentModId) || matches[0];
}

function renderInlineLatex(tex) {
  if (!window.katex) return tex;
  try {
    return window.katex.renderToString(tex, { displayMode: false, throwOnError: false });
  } catch {
    return tex;
  }
}

function showSymbolTooltip(targetEl, entry) {
  const tip = els.symTooltip;
  if (!tip) return;
  tip.innerHTML = `
    <div class="sym-tooltip-title">${entry.name}</div>
    <div>${entry.hoverSummary}</div>
    <div class="sym-tooltip-cta">Bấm để xem giải thích sâu & ví dụ →</div>
  `;
  tip.classList.add("visible");
  tip.setAttribute("aria-hidden", "false");

  const rect = targetEl.getBoundingClientRect();
  const tipRect = tip.getBoundingClientRect();
  let top = rect.top - tipRect.height - 8;
  if (top < 64) top = rect.bottom + 8;
  let left = Math.min(Math.max(12, rect.left), window.innerWidth - tipRect.width - 12);

  tip.style.top = `${top}px`;
  tip.style.left = `${left}px`;
}

function hideSymbolTooltip() {
  if (!els.symTooltip) return;
  els.symTooltip.classList.remove("visible");
  els.symTooltip.setAttribute("aria-hidden", "true");
}

function openSymbolDrawer(entry) {
  hideSymbolTooltip();
  els.symDrawer.classList.add("open");
  els.symBackdrop.classList.add("open");
  els.symDrawer.setAttribute("aria-hidden", "false");

  if (entry) {
    renderSymbolDetail(entry);
  } else {
    renderSymbolGlossaryList("");
  }
}

function closeSymbolDrawer() {
  els.symDrawer.classList.remove("open");
  els.symBackdrop.classList.remove("open");
  els.symDrawer.setAttribute("aria-hidden", "true");
}

function renderSymbolDetail(entry) {
  els.symDrawerHeading.textContent = "Giải phẫu ký hiệu";
  els.symDrawerBody.innerHTML = `
    <div class="sym-detail-hero">
      <div class="sym-detail-math">${renderInlineLatex(entry.symbol)}</div>
      <div class="sym-detail-name">${entry.name}</div>
      <div class="sym-detail-mod">Xuất hiện tại: ${entry.moduleLabel}</div>
    </div>

    <div class="sym-section">
      <div class="sym-section-title">1. Trong bộ nhớ thực tế là gì?</div>
      ${renderMarkdownWithMath(entry.whatIsIt)}
    </div>

    <div class="sym-section">
      <div class="sym-section-title">2. Tính toán từng bước thế nào?</div>
      ${renderMarkdownWithMath(entry.howCalculated)}
    </div>

    <div class="sym-section">
      <div class="sym-section-title">3. Dùng để làm gì tiếp theo?</div>
      ${renderMarkdownWithMath(entry.howUsed)}
    </div>

    <div class="sym-detail-actions">
      <button type="button" class="pill-btn" id="symBackToList">← Tất cả ký hiệu</button>
      <button type="button" class="pill-btn active" id="symJumpLesson">Mở bài ${entry.moduleLabel.split("•").pop().trim()} →</button>
    </div>
  `;

  document.getElementById("symBackToList").addEventListener("click", () => {
    renderSymbolGlossaryList("");
  });
  document.getElementById("symJumpLesson").addEventListener("click", () => {
    closeSymbolDrawer();
    navigateTo(entry.module, entry.section);
  });
}

function renderSymbolGlossaryList(query) {
  const glossary = window.SYMBOL_GLOSSARY || [];
  els.symDrawerHeading.textContent = `Từ điển ký hiệu (${glossary.length})`;

  const q = query.trim().toLowerCase();
  const filtered = q
    ? glossary.filter(
        (g) =>
          g.name.toLowerCase().includes(q) ||
          g.symbol.toLowerCase().includes(q) ||
          g.hoverSummary.toLowerCase().includes(q) ||
          g.moduleLabel.toLowerCase().includes(q)
      )
    : glossary;

  els.symDrawerBody.innerHTML = `
    <input
      type="search"
      id="symSearchInput"
      class="sym-search"
      placeholder="Tìm ký hiệu (vd: h_t, LoRA, PPO, Q, K, V, CFG...)"
      value="${query.replace(/"/g, "&quot;")}"
    />
    <div class="sym-list" id="symListWrap"></div>
  `;

  const listWrap = document.getElementById("symListWrap");
  if (!filtered.length) {
    listWrap.innerHTML = `<div style="color:var(--text-muted);font-size:13.5px;padding:12px 0;">Không tìm thấy ký hiệu phù hợp.</div>`;
  } else {
    filtered.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sym-card";
      btn.innerHTML = `
        <div class="sym-card-top">
          <span class="sym-card-math">${renderInlineLatex(item.symbol)}</span>
          <span class="sym-card-mod">${item.moduleLabel}</span>
        </div>
        <div class="sym-card-name">${item.name}</div>
        <div class="sym-card-summary">${item.hoverSummary}</div>
      `;
      btn.addEventListener("click", () => renderSymbolDetail(item));
      listWrap.appendChild(btn);
    });
  }

  const input = document.getElementById("symSearchInput");
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
  input.addEventListener("input", (e) => renderSymbolGlossaryList(e.target.value));
}

function enhanceSymbolLegends(modId) {
  els.article.querySelectorAll("blockquote.legend-box li").forEach((li) => {
    const strong = li.querySelector("strong");
    if (!strong || strong.dataset.symBound) return;

    // Extract original LaTeX from KaTeX annotation if present, else plain text
    const ann = strong.querySelector('annotation[encoding="application/x-tex"]');
    const rawKey = ann ? ann.textContent.trim() : strong.textContent.trim();
    const entry = findSymbolEntry(rawKey, modId);
    if (!entry) return;

    strong.dataset.symBound = "true";
    strong.classList.add("sym-trigger");
    strong.setAttribute("tabindex", "0");
    strong.setAttribute("role", "button");
    strong.setAttribute("aria-label", `Xem giải thích sâu về ${entry.name}`);

    const hint = document.createElement("span");
    hint.className = "sym-trigger-hint";
    hint.textContent = "↗";
    strong.appendChild(hint);

    strong.addEventListener("mouseenter", () => showSymbolTooltip(strong, entry));
    strong.addEventListener("mouseleave", hideSymbolTooltip);
    strong.addEventListener("focus", () => showSymbolTooltip(strong, entry));
    strong.addEventListener("blur", hideSymbolTooltip);
    strong.addEventListener("click", (e) => {
      e.preventDefault();
      openSymbolDrawer(entry);
    });
    strong.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openSymbolDrawer(entry);
      }
    });
  });
}

function updateCheckpointBlur() {
  els.article.querySelectorAll("blockquote").forEach((bq) => {
    const firstP = bq.querySelector("p");
    if (firstP && /chú thích ký hiệu/i.test(firstP.textContent.trim())) {
      bq.classList.add("legend-box");
      return;
    }

    const html = bq.innerHTML;
    if (!html.includes("Đáp án")) return;

    if (!bq.dataset.quizProcessed) {
      bq.dataset.quizProcessed = "true";
      const paragraphs = Array.from(bq.querySelectorAll("p"));
      paragraphs.forEach((p) => {
        if (p.innerHTML.includes("Đáp án")) {
          const parts = p.innerHTML.split(/<br\s*\/?>/i);
          if (parts.length > 1) {
            const qPart = parts[0];
            const ansPart = parts.slice(1).join("<br>");
            p.innerHTML = `${qPart}<br><span class="checkpoint-ans">${ansPart}</span>`;
          } else {
            p.innerHTML = `<span class="checkpoint-ans">${p.innerHTML}</span>`;
          }
        }
      });
    }

    bq.querySelectorAll(".checkpoint-ans").forEach((ansEl) => {
      if (state.quizMode) {
        ansEl.classList.add("checkpoint-answer-hidden");
        ansEl.title = "Bấm để xem đáp án";
        ansEl.onclick = () => ansEl.classList.remove("checkpoint-answer-hidden");
      } else {
        ansEl.classList.remove("checkpoint-answer-hidden");
        ansEl.onclick = null;
      }
    });
  });
}

let scrollObserver = null;
function setupScrollSpy(headings) {
  if (scrollObserver) scrollObserver.disconnect();
  if (!headings.length) return;

  scrollObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          state.currentSection = entry.target.id;
          highlightActiveSection(entry.target.id);
        }
      });
    },
    { rootMargin: "-70px 0px -75% 0px", threshold: 0 }
  );

  headings.forEach((h) => scrollObserver.observe(h));
}

/* ---------- Load Module ---------- */
async function loadModule(modId, sectionId = null) {
  const idx = MODULES.findIndex((m) => m.id === modId);
  const mod = MODULES[idx >= 0 ? idx : 0];
  state.currentId = mod.id;
  state.currentSection = sectionId;

  els.currentModuleTitle.textContent = mod.shortTitle;
  els.article.innerHTML = `<div class="loading">Đang tải ${mod.shortTitle}...</div>`;
  renderSidebar();
  renderPager(idx >= 0 ? idx : 0);

  try {
    const res = await fetch(mod.file, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const md = await res.text();

    els.article.innerHTML = renderMarkdownWithMath(md);
    enhanceArticle(mod.id);
    renderSidebar();

    if (sectionId) {
      requestAnimationFrame(() => scrollToSection(sectionId));
    } else {
      window.scrollTo({ top: 0, behavior: "instant" });
    }
  } catch (err) {
    els.article.innerHTML = `
      <div class="loading">
        Không tải được file <code>${mod.file}</code>.<br/>
        Hãy chắc chắn bạn đang mở qua local server (<code>http://localhost:8000</code>).
      </div>
    `;
    console.error(err);
  }
}

/* ---------- Pre-scan lesson counts for accurate progress bar ---------- */
async function preloadLessonCounts() {
  for (const mod of MODULES) {
    if (mod.id === "overview") continue;
    if (state.lessonCounts[mod.id] && state.moduleLessons[mod.id]) continue;
    try {
      const res = await fetch(mod.file);
      if (!res.ok) continue;
      const md = await res.text();
      const lines = md.match(/^###\s+L\d+[a-z]?\.\d+.*$/gim) || [];
      state.lessonCounts[mod.id] = lines.length;
      state.moduleLessons[mod.id] = lines.map((line) => {
        const raw = line.replace(/^###\s+/, "").trim();
        const code = raw.match(/^(L\d+[a-z]?\.\d+)/i)[1];
        const shortLabel = raw.length > 42 ? raw.slice(0, 42) + "…" : raw;
        return { code, id: lessonCodeToId(code), shortLabel };
      });
    } catch {
      // ignore
    }
  }
  localStorage.setItem(STORAGE_KEYS.lessonCounts, JSON.stringify(state.lessonCounts));
  renderSidebar();
}

/* ---------- Init & Event Bindings ---------- */
function init() {
  applyTheme(state.theme);
  applyFontSize(state.fontSize);
  applyQuizMode(state.quizMode);

  els.sidebarToggle.addEventListener("click", () => {
    if (window.innerWidth <= 820) {
      els.layout.classList.toggle("sidebar-open-mobile");
    } else {
      els.layout.classList.toggle("sidebar-collapsed");
    }
  });

  els.backdrop.addEventListener("click", () => {
    els.layout.classList.remove("sidebar-open-mobile");
  });

  els.fontDec.addEventListener("click", () => applyFontSize(state.fontSize - 1));
  els.fontInc.addEventListener("click", () => applyFontSize(state.fontSize + 1));
  els.quizModeBtn.addEventListener("click", () => applyQuizMode(!state.quizMode));

  if (els.glossaryBtn) {
    els.glossaryBtn.addEventListener("click", () => openSymbolDrawer(null));
  }
  if (els.symDrawerClose) {
    els.symDrawerClose.addEventListener("click", closeSymbolDrawer);
  }
  if (els.symBackdrop) {
    els.symBackdrop.addEventListener("click", closeSymbolDrawer);
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && els.symDrawer && els.symDrawer.classList.contains("open")) {
      closeSymbolDrawer();
    }
  });

  els.themeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      applyTheme(btn.dataset.themeVal);
      if (els.article.querySelector(".mermaid")) {
        loadModule(state.currentId, state.currentSection);
      }
    });
  });

  window.addEventListener("hashchange", () => {
    const { modId, sectionId } = parseRouteFromHash();
    if (modId !== state.currentId) {
      loadModule(modId, sectionId);
    } else if (sectionId) {
      scrollToSection(sectionId);
    } else {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });

  const initial = parseRouteFromHash();
  loadModule(initial.modId, initial.sectionId);
  preloadLessonCounts();
}

window.addEventListener("DOMContentLoaded", init);
