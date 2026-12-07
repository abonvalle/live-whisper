/**
 * Transcript rendering.
 *
 * The server speaks in segments: `partial` replaces the volatile tail of a
 * segment, `final` locks it, `revision` patches text that was already final.
 * Everything is keyed by segment id, so a correction never appends a duplicate.
 */
(function (global) {
  const NO_SPACE_BEFORE = ".,;:!?…)]}’\"»%";
  const NO_SPACE_AFTER = "('“‘«[-/";

  function joinWords(words) {
    let out = "";
    for (const word of words) {
      const surface = (word.w || "").trim();
      if (!surface) continue;
      if (!out) out = surface;
      else if (NO_SPACE_BEFORE.includes(surface[0]) || NO_SPACE_AFTER.includes(out[out.length - 1]))
        out += surface;
      else out += " " + surface;
    }
    return out.trim();
  }

  function normalize(word) {
    return (word || "")
      .toLowerCase()
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[^\p{L}\p{N}]/gu, "");
  }

  /** Indices whose word surface changed between two hypotheses (word-level LCS). */
  function changedIndices(before, after) {
    const left = before.map((w) => normalize(w.w));
    const right = after.map((w) => normalize(w.w));
    if (left.join(" ") === right.join(" ")) return new Set();
    const rows = left.length;
    const cols = right.length;
    if (rows * cols > 20000) return new Set(right.map((_, i) => i));
    const table = Array.from({ length: rows + 1 }, () => new Uint16Array(cols + 1));
    for (let i = rows - 1; i >= 0; i -= 1) {
      for (let j = cols - 1; j >= 0; j -= 1) {
        table[i][j] =
          left[i] === right[j]
            ? table[i + 1][j + 1] + 1
            : Math.max(table[i + 1][j], table[i][j + 1]);
      }
    }
    const kept = new Set();
    let i = 0;
    let j = 0;
    while (i < rows && j < cols) {
      if (left[i] === right[j] && table[i][j] === table[i + 1][j + 1] + 1) {
        kept.add(j);
        i += 1;
        j += 1;
      } else if (table[i + 1][j] >= table[i][j + 1]) i += 1;
      else j += 1;
    }
    const changed = new Set();
    for (let index = 0; index < cols; index += 1) if (!kept.has(index)) changed.add(index);
    return changed;
  }

  function clock(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) seconds = 0;
    const total = Math.floor(seconds);
    const minutes = Math.floor(total / 60);
    return `${String(minutes).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
  }

  function srtClock(seconds) {
    const ms = Math.max(0, Math.round(seconds * 1000));
    const h = Math.floor(ms / 3600000);
    const m = Math.floor((ms % 3600000) / 60000);
    const s = Math.floor((ms % 60000) / 1000);
    const rest = ms % 1000;
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")},${String(rest).padStart(3, "0")}`;
  }

  class TranscriptView {
    constructor(root, options = {}) {
      this.root = root;
      this.empty = options.empty || null;
      this.jump = options.jump || null;
      this.segments = new Map();
      this.order = [];
      this.pinned = true;
      this.active = { entry: null, index: -1 };
      this.counters = { partials: 0, finals: 0, revisions: 0 };
      this.root.addEventListener("scroll", () => {
        const distance = this.root.scrollHeight - this.root.scrollTop - this.root.clientHeight;
        this.pinned = distance < 48;
        if (this.jump) this.jump.hidden = this.pinned;
      });
      if (this.jump) {
        this.jump.addEventListener("click", () => {
          this.pinned = true;
          this.jump.hidden = true;
          this.scrollToEnd();
        });
      }
    }

    // -- state ------------------------------------------------------------
    _ensure(seg) {
      let entry = this.segments.get(seg);
      if (entry) return entry;
      const el = document.createElement("article");
      el.className = "segment";
      el.dataset.seg = String(seg);
      el.dataset.state = "partial";
      el.innerHTML =
        '<div class="stamp"></div><div class="text"></div><div class="meta"></div>';
      this.root.appendChild(el);
      if (this.empty) this.empty.hidden = true;
      entry = {
        el,
        stamp: el.querySelector(".stamp"),
        text: el.querySelector(".text"),
        meta: el.querySelector(".meta"),
        words: [],
        stable: 0,
        lang: null,
        state: "partial",
        rev: 0,
      };
      this.segments.set(seg, entry);
      this.order.push(seg);
      return entry;
    }

    _render(entry, words, stable, { changed = new Set(), state = entry.state } = {}) {
      entry.text.textContent = "";
      const fragment = document.createDocumentFragment();
      words.forEach((word, index) => {
        const span = document.createElement("span");
        span.className = "word";
        if (state === "partial" && index >= stable) span.classList.add("volatile");
        if (changed.has(index)) span.classList.add("changed");
        span.dataset.i = String(index);
        span.textContent = word.w;
        fragment.appendChild(span);
        if (index < words.length - 1) {
          const next = (words[index + 1].w || "").trim();
          const surface = (word.w || "").trim();
          const needsSpace =
            !(NO_SPACE_BEFORE.includes(next[0]) || NO_SPACE_AFTER.includes(surface[surface.length - 1]));
          if (needsSpace) fragment.appendChild(document.createTextNode(" "));
        }
      });
      entry.text.appendChild(fragment);
      entry.words = words;
      entry.stable = stable;
      entry.el.dataset.state = state;
      entry.stamp.textContent = words.length ? clock(words[0].s) : "";
      if (changed.size) {
        window.setTimeout(() => {
          entry.text.querySelectorAll(".word.changed").forEach((el) => el.classList.remove("changed"));
        }, 1400);
      }
    }

    _meta(entry, message, reason) {
      entry.meta.innerHTML = "";
      if (message.lang) {
        const badge = document.createElement("span");
        badge.className = "badge";
        badge.textContent = message.lang.toUpperCase();
        entry.meta.appendChild(badge);
      }
      if (reason) {
        const badge = document.createElement("span");
        badge.className = "badge rev";
        badge.textContent = reason;
        entry.meta.appendChild(badge);
      }
    }

    // -- messages ---------------------------------------------------------
    apply(message) {
      switch (message.type) {
        case "partial":
          this.onPartial(message);
          break;
        case "final":
          this.onFinal(message);
          break;
        case "revision":
          this.onRevision(message);
          break;
        default:
          break;
      }
    }

    /** Changed indices that already existed; appended words are not corrections. */
    _corrections(previous, next) {
      const changed = changedIndices(previous, next);
      for (const index of [...changed]) {
        if (index >= previous.length) changed.delete(index);
      }
      return changed;
    }

    onPartial(message) {
      const entry = this._ensure(message.seg);
      const changed = this._corrections(entry.words, message.words);
      this._render(entry, message.words, message.stable, { changed, state: "partial" });
      entry.lang = message.lang || entry.lang;
      this.counters.partials += 1;
      if (this.pinned) this.scrollToEnd();
    }

    onFinal(message) {
      const entry = this._ensure(message.seg);
      if (!message.text) {
        entry.el.remove();
        this.segments.delete(message.seg);
        this.order = this.order.filter((id) => id !== message.seg);
        return;
      }
      const changed = this._corrections(entry.words, message.words);
      entry.state = "final";
      entry.lang = message.lang || entry.lang;
      entry.rev = message.rev;
      this._render(entry, message.words, message.words.length, { changed, state: "final" });
      this._meta(entry, message);
      this.counters.finals += 1;
      if (this.pinned) this.scrollToEnd();
    }

    onRevision(message) {
      const entry = this.segments.get(message.seg);
      if (!entry) return;
      const changed = changedIndices(entry.words, message.words);
      entry.lang = message.lang || entry.lang;
      entry.rev = message.rev;
      this._render(entry, message.words, message.words.length, { changed, state: "final" });
      this._meta(entry, message, message.reason);
      this.counters.revisions += 1;
    }

    // -- karaoke ----------------------------------------------------------
    tick(audioClock) {
      let target = null;
      for (const id of this.order) {
        const entry = this.segments.get(id);
        if (!entry || entry.state !== "partial") continue;
        target = { entry, index: -1 };
        for (let i = 0; i < entry.words.length; i += 1) {
          if (entry.words[i].s <= audioClock) target.index = i;
          else break;
        }
      }
      const previous = this.active;
      if (target && target.entry === previous.entry) {
        if (target.index === previous.index) return;
      }
      if (previous.entry) {
        const el = previous.entry.text.querySelector(`.word[data-i="${previous.index}"]`);
        if (el) el.classList.remove("live");
      }
      if (target && target.index >= 0) {
        const el = target.entry.text.querySelector(`.word[data-i="${target.index}"]`);
        if (el) el.classList.add("live");
      }
      this.active = {
        entry: target ? target.entry : null,
        index: target ? target.index : -1,
      };
    }

    scrollToEnd() {
      this.root.scrollTop = this.root.scrollHeight;
    }

    clear() {
      this.root.innerHTML = "";
      if (this.empty) {
        this.empty.hidden = false;
        this.root.appendChild(this.empty);
      }
      this.segments.clear();
      this.order = [];
      this.active = { entry: null, index: -1 };
      this.counters = { partials: 0, finals: 0, revisions: 0 };
    }

    // -- exports ----------------------------------------------------------
    entries() {
      return this.order.map((id) => this.segments.get(id)).filter(Boolean);
    }

    plainText() {
      return this.entries()
        .map((entry) => joinWords(entry.words))
        .filter(Boolean)
        .join("\n");
    }

    srt() {
      let index = 0;
      const blocks = [];
      for (const entry of this.entries()) {
        if (!entry.words.length) continue;
        const text = joinWords(entry.words);
        if (!text) continue;
        index += 1;
        const start = entry.words[0].s;
        const end = entry.words[entry.words.length - 1].e;
        blocks.push(`${index}\n${srtClock(start)} --> ${srtClock(end)}\n${text}\n`);
      }
      return blocks.join("\n");
    }
  }

  global.TranscriptView = TranscriptView;
  global.transcriptJoin = joinWords;
})(window);
