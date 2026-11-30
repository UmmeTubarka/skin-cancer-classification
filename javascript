// Front-end logic: pick an image, send it to /predict, show the result.
const CLASS_INFO = {
  "Melanoma": {
    type: "malignant",
    badge: "Malignant (cancer)",
    text: "Melanoma is the most serious type of skin cancer. It starts in the pigment-producing cells and can spread if not treated early."
  },
  "Basal Cell Carcinoma": {
    type: "malignant",
    badge: "Malignant (cancer)",
    text: "Basal cell carcinoma is the most common skin cancer. It grows slowly and rarely spreads, but it needs medical treatment."
  },
  "Dermatofibroma": {
    type: "benign",
    badge: "Benign (not cancer)",
    text: "Dermatofibroma is a common harmless skin nodule. It is not cancer, although a doctor should confirm any new or changing lesion."
  }
};
const LOW_CONFIDENCE = 0.6;      // below this, show a warning
const MAX_SIZE = 30 * 1024 * 1024;   // images are shrunk before upload, so big files are fine

const $ = (id) => document.getElementById(id);
const fileInput = $("fileInput"), dropzone = $("dropzone"), preview = $("preview"),
      placeholder = $("placeholder"), analyzeBtn = $("analyzeBtn"), resetBtn = $("resetBtn"),
      errorBox = $("error"), resultBox = $("result");

// "Selected: file name" line (created automatically if index.html does not have it)
const fileInfo = $("fileInfo") || (() => {
  const p = document.createElement("p");
  p.id = "fileInfo";
  p.hidden = true;
  p.style.cssText = "margin:12px 0 0;font-size:.9rem;color:#9fb0d3;text-align:center;word-break:break-all";
  document.querySelector(".actions").before(p);
  return p;
})();
let selectedFile = null;

function showError(msg) { errorBox.textContent = msg; errorBox.hidden = !msg; }

// If the page was opened by double-clicking index.html, the server is not reachable.
if (location.protocol === "file:") {
  showError("Please open this page from the Flask server link (for example http://127.0.0.1:5001), " +
            "NOT by double-clicking index.html. Start the server with: python app.py");
}

function setFile(file) {
  showError("");
  resultBox.hidden = true;
  if (!file) return;
  const looksLikeImage = file.type.startsWith("image/") || /\.(jpe?g|jfif|pjpeg|pjp|png|bmp|gif|webp|avif|tiff?)$/i.test(file.name);
  if (!looksLikeImage) return showError("Please choose an image file (JPG, PNG, JFIF, WEBP...).");
  if (file.size > MAX_SIZE) return showError("Image is too large (max 30 MB).");

  selectedFile = file;
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.onerror = () => { reset(); showError("This image format is not supported by your browser. Please use JPG or PNG."); };
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  placeholder.hidden = true;
  analyzeBtn.disabled = false;
  resetBtn.hidden = false;
  fileInfo.textContent = "Selected: " + file.name + " (" + (file.size / 1024).toFixed(0) + " KB)";
  fileInfo.hidden = false;
}

// Decode any browser-supported image, shrink it (max 1024 px) and re-encode it as JPEG.
// This makes uploads small and avoids format problems on the server.
async function toJpegBlob(file, maxSide = 1024) {
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error("This image format is not supported. Please use JPG or PNG."));
      im.src = url;
    });
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
    const c = canvas.getContext("2d");
    c.fillStyle = "#fff";                       // white background for transparent PNG/WEBP
    c.fillRect(0, 0, canvas.width, canvas.height);
    c.drawImage(img, 0, 0, canvas.width, canvas.height);
    return await new Promise((resolve, reject) =>
      canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Could not process the image."))), "image/jpeg", 0.92));
  } finally {
    URL.revokeObjectURL(url);
  }
}

function reset() {
  selectedFile = null;
  fileInput.value = "";
  preview.hidden = true;
  preview.removeAttribute("src");
  placeholder.hidden = false;
  analyzeBtn.disabled = true;
  resetBtn.hidden = true;
  resultBox.hidden = true;
  fileInfo.hidden = true;
  showError("");
}

fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
resetBtn.addEventListener("click", (e) => { e.preventDefault(); reset(); });
dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("dragover"); }));
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("dragover"); }));
dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  showError("");
  analyzeBtn.disabled = true;
  analyzeBtn.classList.add("loading");
  analyzeBtn.textContent = "Analyzing";

  try {
    const form = new FormData();
    const blob = await toJpegBlob(selectedFile);
    form.append("image", blob, "upload.jpg");

    const res = await fetch("/predict", { method: "POST", body: form });
    const text = await res.text();
    let data = {};
    try { data = JSON.parse(text); } catch (_) { /* response was not JSON */ }
    if (!res.ok) throw new Error(data.error || ("Server error " + res.status + ": " + text.slice(0, 120)));
    showResult(data);
  } catch (err) {
    console.error(err);
    if (err instanceof TypeError) {
      showError("Cannot reach the server. Make sure 'python app.py' is running and open the link it prints " +
                "(for example http://127.0.0.1:5001).");
    } else {
      showError(err.message || "Something went wrong.");
    }
  } finally {
    analyzeBtn.classList.remove("loading");
    analyzeBtn.textContent = "Analyze image";
    analyzeBtn.disabled = false;
  }
});

function showResult(data) {
  const info = CLASS_INFO[data.prediction] || { type: "", badge: "", text: "" };
  $("resultLabel").textContent = data.prediction;
  const badge = $("resultBadge");
  badge.textContent = info.badge;
  badge.className = "badge " + info.type;
  badge.hidden = !info.badge;
  $("resultInfo").textContent = info.text;
  $("lowConf").hidden = data.confidence >= LOW_CONFIDENCE;

  const bars = $("bars");
  bars.innerHTML = "";
  data.probabilities.forEach((p, i) => {
    const row = document.createElement("div");
    row.className = "bar-row" + (i === 0 ? " top" : "");
    const pct = (p.probability * 100).toFixed(1);
    row.innerHTML =
      '<div class="bar-label"><span></span><span>' + pct + '%</span></div>' +
      '<div class="bar-track"><div class="bar-fill"></div></div>';
    row.querySelector("span").textContent = p.label;   // textContent avoids HTML injection
    bars.appendChild(row);
    requestAnimationFrame(() => requestAnimationFrame(() => { row.querySelector(".bar-fill").style.width = pct + "%"; }));
  });

  resultBox.hidden = false;
  resultBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
