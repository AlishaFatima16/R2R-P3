// Both CVSS models and the CVSS 3.1 score, running in the browser.
// The numbers come from model.js, which export_model.py writes. The steps repeat what
// scikit-learn's TfidfVectorizer, src/cvss_neural/model.py and src/cvss_baselines/scoring.py do;
// tests/test_web_demo.py checks that the answers agree.
(function () {
  "use strict";
  const METRICS = ["AV", "AC", "PR", "UI", "S", "C", "I", "A"];
  const WORD = /[\p{L}\p{N}_]{2,}/gu;
  let model = null;

  function bytes(text) {
    if (typeof Buffer !== "undefined") return Uint8Array.from(Buffer.from(text, "base64"));
    const raw = atob(text), out = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
    return out;
  }
  const int8 = (text) => new Int8Array(bytes(text).buffer);

  function load() {
    if (model) return model;
    const m = globalThis.CVSS_MODEL;
    const terms = m.terms.split("\n");
    const heads = {};
    for (const k of METRICS) heads[k] = { ...m.logreg.heads[k], weight: int8(m.logreg.heads[k].weight) };
    model = {
      size: terms.length,
      index: new Map(terms.map((t, i) => [t, i])),
      idf: new Float32Array(bytes(m.idf).buffer),
      members: m.members,
      mlp: { ...m.mlp, hidden: int8(m.mlp.hidden) },
      logreg: { known: int8(m.logreg.known), heads },
    };
    return model;
  }

  const plain = (text) => text.toLowerCase().normalize("NFKD").replace(/\p{M}/gu, "");

  // TF-IDF: count words and word pairs, dampen repeats, weigh rare terms up, scale to length 1.
  function features(text, known) {
    const { index, idf } = load();
    const words = plain(text).match(WORD) || [];
    const counts = new Map();
    const add = (term) => {
      const i = index.get(term);
      if (i !== undefined && (!known || known[i])) counts.set(i, (counts.get(i) || 0) + 1);
    };
    words.forEach((w, i) => {
      add(w);
      if (i + 1 < words.length) add(w + " " + words[i + 1]);
    });
    let sum = 0;
    const x = [];
    for (const [i, n] of counts) {
      const value = (1 + Math.log(n)) * idf[i];
      x.push([i, value]);
      sum += value * value;
    }
    const length = Math.sqrt(sum);
    return x.map(([i, value]) => [i, value / length]);
  }

  function softmax(z) {
    const top = Math.max(...z), e = z.map((v) => Math.exp(v - top));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / sum);
  }

  function answer(classes, p) {
    let best = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
    return { label: classes[best], confidence: p[best], classes, probabilities: p };
  }

  // Linear -> ReLU. Dropout is off when predicting, so it does nothing here.
  function hiddenLayer(x) {
    const { mlp, size } = load();
    return mlp.bias.map((bias, h) => {
      let z = 0;
      for (const [i, value] of x) z += mlp.hidden[h * size + i] * value;
      return Math.max(0, z * mlp.scale[h] + bias);
    });
  }

  function network(x) {
    const { mlp } = load(), active = hiddenLayer(x), out = {};
    for (const m of METRICS) {
      const head = mlp.heads[m];
      const z = head.bias.map((bias, c) => head.weight[c].reduce((s, w, h) => s + w * active[h], bias));
      out[m] = answer(head.classes, softmax(z));
    }
    return out;
  }

  function logistic(x) {
    const { logreg, size } = load(), out = {};
    for (const m of METRICS) {
      const head = logreg.heads[m];
      const z = head.bias.map((bias, c) => {
        let s = 0;
        for (const [i, value] of x) s += head.weight[c * size + i] * value;
        return s * head.scale[c] + bias;
      });
      // With two classes there is a single row of weights, for the second class.
      out[m] = answer(head.classes, z.length === 1 ? softmax([0, z[0]]) : softmax(z));
    }
    return out;
  }

  function predict(text) {
    const x = features(text), y = features(text, load().logreg.known);
    return {
      mlp: x.length ? network(x) : null,
      logreg: y.length ? logistic(y) : null,
      terms: x.length,
    };
  }

  // How much each word pushed the network towards its answer for one metric, compared with the
  // average of the other answers. For a given text a ReLU unit is either on or off, so the score
  // is a plain sum over terms and each term's part is exact. A word pair is shared by its words.
  function explain(text, metric) {
    const { mlp, size, index } = load();
    const x = features(text);
    if (!x.length) return [];
    const active = hiddenLayer(x), head = mlp.heads[metric];
    const best = head.classes.indexOf(network(x)[metric].label);
    const others = head.classes.length - 1;
    const pull = active.map((a, h) => {
      if (a <= 0) return 0;
      let rest = 0;
      head.weight.forEach((row, c) => { if (c !== best) rest += row[h]; });
      return (head.weight[best][h] - rest / others) * mlp.scale[h];
    });
    const part = new Map(x.map(([i, value]) => {
      let s = 0;
      for (let h = 0; h < pull.length; h++) if (pull[h]) s += pull[h] * mlp.hidden[h * size + i];
      return [i, s * value];
    }));
    const words = [...text.matchAll(/[\p{L}\p{N}\p{M}_]{2,}/gu)].map((w) => ({
      start: w.index, end: w.index + w[0].length, term: plain(w[0]), weight: 0,
    }));
    const places = new Map();
    const place = (term, spots) => {
      const i = index.get(term);
      if (i === undefined) return;
      if (!places.has(i)) places.set(i, []);
      places.get(i).push(spots);
    };
    words.forEach((w, k) => {
      place(w.term, [w]);
      if (k + 1 < words.length) place(w.term + " " + words[k + 1].term, [w, words[k + 1]]);
    });
    for (const [i, found] of places) {
      const share = (part.get(i) || 0) / found.length;
      for (const spots of found) for (const w of spots) w.weight += share / spots.length;
    }
    return words.map(({ start, end, weight }) => ({ start, end, weight }));
  }

  // ------------------------------------------------------------------ CVSS 3.1 base score
  const IMPACT = { H: 0.56, L: 0.22, N: 0 };
  const WEIGHTS = {
    AV: { N: 0.85, A: 0.62, L: 0.55, P: 0.2 }, AC: { L: 0.77, H: 0.44 },
    PR: { N: 0.85, L: 0.62, H: 0.27 }, UI: { N: 0.85, R: 0.62 }, C: IMPACT, I: IMPACT, A: IMPACT,
  };
  const PR_SCOPE_CHANGED = { N: 0.85, L: 0.68, H: 0.5 };

  function roundUp(value) {
    const scaled = Math.floor(value * 100000 + 0.5);
    return scaled % 10000 === 0 ? scaled / 100000 : (Math.floor(scaled / 10000) + 1) / 10;
  }

  function baseScore(v) {
    const changed = v.S === "C";
    const iss = 1 - (1 - IMPACT[v.C]) * (1 - IMPACT[v.I]) * (1 - IMPACT[v.A]);
    const impact = changed ? 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15 : 6.42 * iss;
    if (impact <= 0) return 0;
    const pr = (changed ? PR_SCOPE_CHANGED : WEIGHTS.PR)[v.PR];
    const total = impact + 8.22 * WEIGHTS.AV[v.AV] * WEIGHTS.AC[v.AC] * pr * WEIGHTS.UI[v.UI];
    return roundUp(Math.min(changed ? 1.08 * total : total, 10));
  }

  // AV "L+P" means local or physical, so it stands for two vectors and gives a range.
  function scoreRange(vector) {
    const { members } = load();
    let all = [{}];
    for (const m of METRICS) {
      all = all.flatMap((v) => members[m][vector[m]].map((value) => ({ ...v, [m]: value })));
    }
    const scores = all.map(baseScore);
    return [Math.min(...scores), Math.max(...scores)];
  }

  const api = { METRICS, load, predict, explain, baseScore, scoreRange };
  globalThis.Cvss = api;
  if (typeof module !== "undefined") module.exports = api;
})();
