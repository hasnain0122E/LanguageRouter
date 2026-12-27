// Language Router engine: the same steps as the Python notebook, running in the browser.
// clean_text -> char_wb n-grams (1-3) -> TF-IDF (l2) -> Multinomial Naive Bayes -> team + keywords
(function (root) {
  function createRouter(model) {
    const index = new Map();
    model.ngrams.forEach((g, i) => index.set(g, i));
    const stop = {};
    for (const [lang, words] of Object.entries(model.stopwords)) stop[lang] = new Set(words);

    // Step 1: lowercase, remove links, numbers (English + Urdu digits) and punctuation
    function cleanText(text) {
      let t = String(text).toLowerCase();
      t = t.replace(/http\S+|www\.\S+/gu, " ");
      t = t.replace(/[0-9۰-۹]+/gu, " ");
      t = t.replace(/[^\p{L}\p{N}_\s]|_/gu, " ");
      return t.replace(/\s+/gu, " ").trim();
    }

    // Step 2: split into words
    function tokenize(cleaned) {
      return cleaned ? cleaned.split(" ") : [];
    }

    // Step 3: remove the stopwords of the detected language
    function removeStopwords(tokens, lang) {
      const s = stop[lang] || new Set();
      return tokens.filter((w) => !s.has(w));
    }

    // Character n-grams inside word boundaries, exactly like scikit-learn's analyzer="char_wb"
    function charWbNgrams(cleaned, minN = 1, maxN = 3) {
      const out = [];
      for (const word of cleaned.split(/\s+/u).filter(Boolean)) {
        const w = Array.from(" " + word + " ");
        for (let n = minN; n <= maxN; n++) {
          let offset = 0;
          out.push(w.slice(offset, offset + n).join(""));
          while (offset + n < w.length) {
            offset += 1;
            out.push(w.slice(offset, offset + n).join(""));
          }
          if (offset === 0) break;
        }
      }
      return out;
    }

    // TF-IDF vector (sparse) with l2 normalisation
    function tfidf(cleaned) {
      const counts = new Map();
      for (const g of charWbNgrams(cleaned)) {
        const i = index.get(g);
        if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
      }
      let norm = 0;
      const vec = [];
      for (const [i, c] of counts) {
        const v = c * model.idf[i];
        vec.push([i, v]);
        norm += v * v;
      }
      norm = Math.sqrt(norm) || 1;
      return vec.map(([i, v]) => [i, v / norm]);
    }

    // Multinomial Naive Bayes: log prior + sum(feature weight * log probability), then softmax
    function predict(cleaned) {
      const vec = tfidf(cleaned);
      const scores = model.logPrior.map((p, c) => {
        let s = p;
        for (const [i, v] of vec) s += v * model.logProb[c][i];
        return s;
      });
      const max = Math.max(...scores);
      const exps = scores.map((s) => Math.exp(s - max));
      const total = exps.reduce((a, b) => a + b, 0);
      const probs = exps.map((e) => e / total);
      let best = 0;
      probs.forEach((p, i) => { if (p > probs[best]) best = i; });
      return { language: model.classes[best], probs: Object.fromEntries(model.classes.map((c, i) => [c, probs[i]])),
               scores: Object.fromEntries(model.classes.map((c, i) => [c, scores[i]])), known: vec.length };
    }

    function route(message) {
      const cleaned = cleanText(message);
      const tokens = tokenize(cleaned);
      if (!cleaned) {
        return { message, cleaned, tokens, language: "Unknown", confidence: 0, probs: null,
                 team: "General Support Team", keywords: [] };
      }
      const p = predict(cleaned);
      return { message, cleaned, tokens, language: p.language, confidence: p.probs[p.language], probs: p.probs, scores: p.scores,
               team: model.teams[p.language], keywords: removeStopwords(tokens, p.language) };
    }

    const has = (g) => index.has(g);
    return { cleanText, tokenize, removeStopwords, charWbNgrams, predict, route, has, model };
  }

  if (typeof module !== "undefined" && module.exports) module.exports = { createRouter };
  else root.createRouter = createRouter;
})(typeof window !== "undefined" ? window : globalThis);
