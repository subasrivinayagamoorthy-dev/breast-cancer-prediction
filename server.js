// OncoScan server - zero dependencies, just Node.js (>=18)
const http = require("http");
const fs = require("fs");
const path = require("path");

const PORT = process.env.PORT || 3000;
const PUBLIC = path.join(__dirname, "public");
const model = JSON.parse(fs.readFileSync(path.join(__dirname, "model.json"), "utf8"));

const MIME = {
  ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8", ".json": "application/json",
  ".svg": "image/svg+xml", ".ico": "image/x-icon", ".png": "image/png",
};

// Same maths as sklearn: StandardScaler -> LogisticRegression
function predict(values) {
  const n = model.features.length;
  let logit = model.intercept;
  const contrib = [];
  for (let i = 0; i < n; i++) {
    const z = (values[i] - model.mean[i]) / model.scale[i];
    const c = z * model.coef[i];
    logit += c;
    contrib.push({ feature: model.features[i], value: values[i], impact: c });
  }
  const pMalignant = 1 / (1 + Math.exp(-logit));
  contrib.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  return {
    label: pMalignant >= 0.5 ? "Malignant" : "Benign",
    pMalignant, pBenign: 1 - pMalignant,
    confidence: Math.max(pMalignant, 1 - pMalignant),
    topFactors: contrib.slice(0, 6),
  };
}

function send(res, code, body, type = "application/json") {
  res.writeHead(code, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(typeof body === "string" || Buffer.isBuffer(body) ? body : JSON.stringify(body));
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);

  if (req.method === "GET" && url.pathname === "/api/model-info") {
    const { features, min, max, median, samples, metrics } = model;
    return send(res, 200, { features, min, max, median, samples, metrics });
  }

  if (req.method === "POST" && url.pathname === "/api/predict") {
    let raw = "";
    req.on("data", (c) => { raw += c; if (raw.length > 1e5) req.destroy(); });
    req.on("end", () => {
      try {
        const { values } = JSON.parse(raw);
        if (!Array.isArray(values) || values.length !== model.features.length ||
            values.some((v) => typeof v !== "number" || !isFinite(v)))
          return send(res, 400, { error: `Send exactly ${model.features.length} numeric values.` });
        send(res, 200, predict(values));
      } catch { send(res, 400, { error: "Invalid JSON body." }); }
    });
    return;
  }

  if (req.method === "GET") {
    let rel = url.pathname === "/" ? "/index.html" : url.pathname;
    const file = path.normalize(path.join(PUBLIC, rel));
    if (!file.startsWith(PUBLIC)) return send(res, 403, "Forbidden", "text/plain");
    return fs.readFile(file, (err, data) => {
      if (err) return send(res, 404, "Not found", "text/plain");
      send(res, 200, data, MIME[path.extname(file)] || "application/octet-stream");
    });
  }
  send(res, 405, { error: "Method not allowed" });
});

server.listen(PORT, () => console.log(`\n  OncoScan running  ->  http://localhost:${PORT}\n`));
