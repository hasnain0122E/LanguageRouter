// Language Router - page logic (UI, inbox, examples)
{
  const COLORS = { "English": "var(--en)", "Urdu": "var(--ur)", "Roman Urdu": "var(--ru)", "Unknown": "var(--muted)" };
  const ORDER = ["English", "Urdu", "Roman Urdu"];
  const INITIAL = { "English": "En", "Urdu": "Ur", "Roman Urdu": "Ru" };
  const SAMPLES = [
    "My debit card is blocked, I cannot withdraw money.",
    "میرا اکاؤنٹ بند ہو گیا ہے، مدد کریں",
    "mera order abhi tak nahi aya, kya masla hai",
    "Please refund my payment, the product was damaged.",
    "انٹرنیٹ پیکج کام نہیں کر رہا",
    "bhai mera balance kat gaya hai bina wajah",
  ];
  const KEY = "langRouterInbox.v1";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const isUrdu = (s) => /[؀-ۿ]/.test(s);
  const urCls = (s) => (isUrdu(s) ? ' class="ur-text"' : "");
  const pct = (p) => (p * 100).toFixed(1) + "%";
  let router = null;
  let inbox = [];

  function save() { try { localStorage.setItem(KEY, JSON.stringify(inbox)); } catch (e) {} }
  function load() { try { const v = JSON.parse(localStorage.getItem(KEY)); return Array.isArray(v) ? v : null; } catch (e) { return null; } }

  function renderSamples() {
    $("samples").innerHTML = SAMPLES.map((s, i) => {
      const lang = router.route(s).language;
      return `<button class="chip${isUrdu(s) ? " ur-text" : ""}" type="button" data-i="${i}" dir="auto"><i style="background:${COLORS[lang]}"></i>${esc(s)}</button>`;
    }).join("");
  }

  function showResult(text) {
    const r = router.route(text);
    const typed = text.trim() !== "";
    const has = r.language !== "Unknown";
    const col = COLORS[r.language];
    $("rLang").textContent = !typed ? "Waiting…" : has ? r.language : "No words found";
    $("rLang").style.color = typed ? col : "var(--muted)";
    $("rNote").textContent = !typed ? "Type a message to start" : has ? "Detected by Naive Bayes" : "Add some letters to detect a language";
    const p = has ? r.confidence : 0;
    $("rPct").textContent = has ? pct(p) : "–";
    $("ring").style.background = `conic-gradient(${has ? col : "var(--soft2)"} ${(p * 360).toFixed(1)}deg, var(--soft2) 0)`;
    $("rBars").innerHTML = ORDER.map((l) => {
      const q = r.probs ? r.probs[l] : 0;
      return `<div class="bar"><span>${l}</span><div class="tr"><div class="fl" style="width:${(q * 100).toFixed(1)}%;background:${COLORS[l]}"></div></div><span class="v">${pct(q)}</span></div>`;
    }).join("");
    $("route").style.background = has ? col : "var(--muted)";
    $("rTeam").textContent = typed ? r.team : "—";
    $("rKw").innerHTML = r.keywords.length ? r.keywords.map((k) => `<span dir="auto"${urCls(k)}>${esc(k)}</span>`).join("") : '<span class="empty">Type a message to see them</span>';
    explain(r);
    $("send").disabled = !has;
  }

  function explain(r) {
    $("hClean").textContent = r.cleaned || "—";
    $("hClean").classList.toggle("ur-text", isUrdu(r.cleaned));
    $("hTok").innerHTML = r.tokens.map((t) => `<code>${esc(t)}</code>`).join("") || "—";
    const grams = router.charWbNgrams(r.cleaned);
    const known = grams.filter((g) => router.has(g)).length;
    const shown = grams.slice(0, 48);
    $("hGrams").innerHTML = shown.map((g) => `<code>${esc(g.replace(/ /g, "␣"))}</code>`).join("") + (grams.length > shown.length ? `<code>+${grams.length - shown.length} more</code>` : "");
    $("hGramNote").textContent = grams.length
      ? `${grams.length} pieces of 1 to 3 letters (␣ marks a word edge); ${known} of them are in the model's vocabulary of ${router.model.ngrams.length.toLocaleString()}.`
      : "Pieces of 1 to 3 letters inside each word: the clues the model reads.";
    if (r.probs) {
      const scores = Object.entries(r.scores).sort((a, b) => b[1] - a[1]);
      $("hScores").innerHTML = scores.map(([c, s]) => `<tr><td style="color:${COLORS[c]};font-weight:700">${c}</td><td class="num">${s.toFixed(2)}</td><td class="num">${pct(r.probs[c])}</td></tr>`).join("");
      $("hRoute").innerHTML = `<b style="color:${COLORS[r.language]}">${r.language}</b> → ${esc(r.team)}<br><span class="hint">Keywords: </span><span dir="auto">${esc(r.keywords.join(", ") || "none")}</span>`;
    } else {
      $("hScores").innerHTML = '<tr><td colspan="3" class="empty">—</td></tr>';
      $("hRoute").textContent = "—";
    }
  }

  function renderInbox() {
    $("cols").innerHTML = ORDER.map((l) => {
      const items = inbox.filter((m) => m.language === l);
      const team = router.model.teams[l];
      return `<div class="chat" aria-label="${team}"><div class="chatHead" style="background:${COLORS[l]}"><span class="who"><span class="av">${INITIAL[l]}</span>${team}</span><span class="n">${items.length}</span></div><div class="chatBody">` +
        (items.length ? items.slice().reverse().map((m) => `<div class="bub"${isUrdu(m.text) ? ' style="align-self:flex-end;border-radius:18px 18px 6px 18px"' : ""}><p dir="auto"${urCls(m.text)}>${esc(m.text)}</p><div class="meta"><span>${pct(m.conf)} · ${esc(m.time)}</span><button class="x" type="button" data-id="${esc(m.id)}" aria-label="Remove message">Remove</button></div></div>`).join("")
          : '<div class="hint">No messages yet</div>') + "</div></div>";
    }).join("");
  }

  function add(text, sample) {
    const r = router.route(text);
    if (r.language === "Unknown") return;
    inbox.push({ id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6), text: text.trim(), language: r.language, conf: r.confidence,
                 time: sample ? "sample" : new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) });
    save(); renderInbox();
  }

  function start(model) {
    router = createRouter(model);
    $("sAcc").textContent = model.metrics.accuracy.toFixed(2) + "%";
    $("sFeat").textContent = model.metrics.features.toLocaleString();
    $("sTrain").textContent = model.metrics.train.toLocaleString();
    inbox = load() || [];
    if (!inbox.length) SAMPLES.forEach((s) => add(s, true));
    renderSamples(); renderInbox();
    $("msg").value = "mera order abhi tak nahi aya, kya masla hai";
    showResult($("msg").value);

    let timer = null;
    $("msg").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => showResult($("msg").value), 120); });
    $("msg").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $("send").click(); } });
    $("send").addEventListener("click", () => { const t = $("msg").value; if (!t.trim()) return; add(t, false); $("msg").value = ""; showResult(""); $("msg").focus(); });
    $("clearMsg").addEventListener("click", () => { $("msg").value = ""; showResult(""); $("msg").focus(); });
    $("samples").addEventListener("click", (e) => { const b = e.target.closest("button[data-i]"); if (!b) return; $("msg").value = SAMPLES[+b.dataset.i]; showResult($("msg").value); });
    $("cols").addEventListener("click", (e) => { const b = e.target.closest("button[data-id]"); if (!b) return; inbox = inbox.filter((m) => m.id !== b.dataset.id); save(); renderInbox(); });
    $("undo").addEventListener("click", () => { inbox.pop(); save(); renderInbox(); });
    $("reset").addEventListener("click", () => { inbox = []; SAMPLES.forEach((s) => add(s, true)); save(); renderInbox(); });
  }

  if (window.MODEL) start(window.MODEL);
  else {
    $("rLang").textContent = "Loading model…";
    fetch("model.json").then(async (res) => {
      const reader = res.body.getReader(); const parts = []; let got = 0;
      for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; $("rNote").textContent = `Loading model… ${Math.round(got / 1024)} KB`; }
      const all = new Uint8Array(got); let o = 0; for (const p of parts) { all.set(p, o); o += p.length; }
      start(JSON.parse(new TextDecoder().decode(all)));
    }).catch(() => { $("rLang").textContent = "Model could not load"; });
  }
}
