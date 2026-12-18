(() => {
  const $ = id => document.getElementById(id);
  const ready = document.body.dataset.ready === "1";
  const max = Number(document.body.dataset.limit) * 1024 ** 2;
  const video = document.querySelector("video");
  const storageKey = "tomat.riwayat.v1";
  let files = [], results = [], log = [], busy = false, stream, preview, cameraRequest = 0;
  const pct = n => n.toFixed(2).replace(".", ",") + "%";
  const kind = r => r.score_kind === "probabilitas" ? "Estimasi probabilitas" : "Skor relatif";
  const add = (parent, tag, text, cls) => {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (cls) el.className = cls;
    parent.append(el);
    return el;
  };
  function error(message = "") {
    $("error").textContent = message;
    $("error").hidden = !message;
  }
  function stopCamera() {
    cameraRequest++;
    stream?.getTracks().forEach(track => track.stop());
    stream = video.srcObject = null;
    $("camera").hidden = true;
    $("drop").hidden = false;
  }
  document.querySelectorAll("nav button").forEach(btn => {
    btn.onclick = () => {
      stopCamera();
      document.querySelectorAll("main > section").forEach(s => s.hidden = s.id !== btn.dataset.page);
      document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-pressed", b === btn));
    };
  });
  function showPreview(file) {
    if (preview) URL.revokeObjectURL(preview);
    preview = file ? URL.createObjectURL(file) : "";
    $("preview").hidden = !file;
    $("prompt").hidden = Boolean(file);
    if (file) $("preview").src = preview;
    else $("preview").removeAttribute("src");
  }
  function select(list) {
    if (busy) return;
    stopCamera();
    files = Array.from(list);
    results = [];
    error();
    if (files.length > 20 || files.some(f => !/\.(jpe?g|jfif|bmp|png|webp)$/i.test(f.name) || !f.size || f.size > max)) {
      error("Pilih 1–20 foto yang didukung. Setiap berkas harus berisi data dan berukuran maksimal 8 MB.");
      files = [];
    }
    $("start").disabled = !ready || !files.length;
    $("queue").replaceChildren();
    $("result").replaceChildren();
    $("details").hidden = true;
    $("empty").hidden = false;
    $("count").textContent = files.length ? files.length + " foto dipilih" : "Maks. 20 foto";
    $("progress").textContent = "";
    showPreview(files[0]);
  }
  $("choose").onclick = $("drop").onclick = () => $("files").click();
  $("files").onchange = e => { select(e.target.files); e.target.value = ""; };
  $("drop").ondragover = e => { e.preventDefault(); $("drop").classList.add("over"); };
  $("drop").ondragleave = () => $("drop").classList.remove("over");
  $("drop").ondrop = e => {
    e.preventDefault();
    $("drop").ondragleave();
    select(e.dataTransfer.files);
  };
  $("open").onclick = async () => {
    error();
    stopCamera();
    const token = cameraRequest;
    try {
      const incoming = await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:"environment"}},audio:false});
      if (token !== cameraRequest) return incoming.getTracks().forEach(t => t.stop());
      stream = video.srcObject = incoming;
      $("drop").hidden = true;
      $("camera").hidden = false;
    } catch {
      error("Kamera tidak tersedia. Izinkan kamera di localhost atau HTTPS, atau pilih berkas foto.");
    }
  };
  $("capture").onclick = () => {
    if (!video.videoWidth) return error("Tunggu sampai kamera siap.");
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob(blob => {
      if (blob) select([new File([blob], "kamera-" + Date.now() + ".jpg", {type:"image/jpeg"})]);
      else error("Gagal mengambil foto.");
    }, "image/jpeg", 0.92);
  };
  $("stop").onclick = stopCamera;
  window.addEventListener("pagehide", stopCamera);

  function inspect(i) {
    const r = results[i];
    showPreview(files[i]);
    Array.from($("queue").children).forEach((b,j) => b.classList.toggle("active", i === j));
    const panel = $("result"), detail = $("details");
    panel.replaceChildren();
    detail.replaceChildren();
    detail.hidden = true;
    if (r.error) {
      add(panel, "h3", r.status === 422 ? "Foto ditolak" : "Gagal diproses");
      add(panel, "p", r.error);
      return;
    }
    add(panel, "h2", r.label_info || r.label);
    add(panel, "p", kind(r) + " · " + pct(r.prediction_score));
    add(panel, "h3", "Skor per kelas");
    Object.entries(r.class_scores).forEach(([c,n]) => {
      const row = add(panel, "div", undefined, "row");
      add(row, c === r.label ? "strong" : "span", c);
      add(row, "small", pct(n));
      const bar = add(add(panel,"div",undefined,"track"),"div");
      bar.style.width = n + "%";
      bar.classList.toggle("selected", c === r.label);
    });
    add(panel, "small", "Area mask " + pct(r.mask_area) + " · " + r.seconds + " detik");
    detail.hidden = false;
    if (r.kernel_predictions) {
      const pair = add(detail, "div", undefined, "pair");
      add(pair, "h2", "Perbandingan kernel pada foto ini");
      const cards = add(pair, "div", undefined, "layout");
      for (const [key, title] of [["linear","Sebelum · SVM linear"],["rbf","Sesudah · SVM RBF"]]) {
        const card = add(cards, "div");
        add(card, "small", title);
        add(card, "h3", r.kernel_predictions[key]);
      }
      add(pair, "p", "Dua model pembanding memakai fitur yang sama dan C = 1 tanpa augmentasi. Prediksi utama di atas memakai model yang sudah disetel. Akurasi tiap kernel tersedia di menu Evaluasi.");
    }
    add(detail, "h2", "Tahapan pengolahan");
    const stages = add(detail,"div",undefined,"stages");
    r.stages.forEach(s => {
      const figure = add(stages,"figure"), img = add(figure,"img");
      img.src = s.src;
      img.alt = s.title;
      add(figure,"figcaption",s.title);
    });
    add(detail,"h3","Histogram warna HSV");
    add(detail,"small","Tinggi batang menunjukkan proporsi piksel di dalam mask. Arahkan kursor untuk melihat nilainya.");
    const plots = add(detail,"div",undefined,"plots");
    Object.entries(r.hsv).forEach(([c, bins]) => {
      const figure = add(plots,"figure");
      add(figure,"figcaption", {H:"Hue", S:"Saturasi", V:"Nilai terang"}[c]);
      const chart = add(figure,"div",undefined,"hist");
      bins.forEach((n,j) => {
        const bar = add(chart,"span");
        bar.style.height = n*100 + "%";
        bar.title = "Bin " + (j+1) + " · " + pct(n);
        if (c === "H") bar.style.backgroundColor = "hsl(" + (j*360/bins.length) + " 62% 44%)";
      });
    });
    add(detail,"h3","Tekstur GLCM");
    const table = add(detail,"table"), head = add(table,"tr");
    ["Properti","1 piksel","2 piksel","3 piksel"].forEach(v => add(head,"th",v));
    const props = ["Kontras","Perbedaan","Homogenitas","Energi","Korelasi","ASM"];
    r.glcm.forEach((values,j) => {
      const row = add(table,"tr");
      add(row,"th",props[j]);
      values.forEach(v => {
        const cell = add(row,"td",v.toFixed(4));
        cell.style.background = "linear-gradient(90deg,#def0e2 " +
          Math.abs(v)*100/Math.max(1e-8,...values.map(Math.abs)) + "%,transparent 0)";
      });
    });
    add(detail,"small","Panjang batang dibandingkan dengan nilai absolut terbesar di baris yang sama.");
  }
  function renderLog() {
    $("log").replaceChildren();
    log.forEach(entry => {
      const row = add($("log"),"tr");
      entry.forEach(v => add(row,"td",v));
    });
    $("none").hidden = !!log.length;
    ["csv","pdf","clear"].forEach(id => $(id).disabled = !log.length);
  }
  try {
    const records = JSON.parse(localStorage.getItem(storageKey) || "[]");
    if (Array.isArray(records)) log = records.filter(r => Array.isArray(r) && r.length === 5).slice(0,100);
  } catch { /* Riwayat sementara ketika penyimpanan dinonaktifkan. */ }
  renderLog();
  function save() {
    try { localStorage.setItem(storageKey, JSON.stringify(log)); }
    catch { error("Riwayat hanya tersedia sementara."); }
    renderLog();
  }
  $("clear").onclick = () => { if (confirm("Hapus riwayat di browser ini?")) { log = []; save(); } };
  $("pdf").onclick = () => window.print();
  $("csv").onclick = () => {
    const quote = v => {
      const s = String(v).replace(/"/g, '""');
      return '"' + (/^\s*[=+@-]/.test(s) ? "'" : "") + s + '"';
    };
    const rows = [["Waktu","Nama","Hasil","Jenis skor","Skor"],...log];
    const csv = rows.map(row => row.map(quote).join(",")).join("\r\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(["\ufeff",csv],{type:"text/csv;charset=utf-8"}));
    a.download = "riwayat-tomat.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  $("start").onclick = async () => {
    if (busy || !ready || !files.length) return;
    stopCamera();
    const buttons = ["choose","start","drop","open"];
    busy = true;
    buttons.forEach(id => $(id).disabled = true);
    $("queue").replaceChildren();
    $("result").replaceChildren();
    $("empty").hidden = $("details").hidden = true;
    results = [];
    try {
      for (const [i, file] of files.entries()) {
        $("progress").textContent = "Memproses " + (i+1) + " / " + files.length;
        const form = new FormData();
        form.append("image", file);
        let r;
        try {
          const res = await fetch("/predict", {method:"POST", body:form});
          r = await res.json();
          r.status = res.status;
          if (!res.ok && !r.error) r.error = "Permintaan gagal.";
        } catch { r = {error:"Server tidak dapat dihubungi."}; }
        results.push(r);
        const b = add($("queue"), "button", (i+1) + ". " + file.name + (r.error ? " · !" : ""));
        b.onclick = () => inspect(i);
        if (i === 0) inspect(i);
        log.unshift([new Date().toLocaleString("id-ID"),file.name,
          r.error ? (r.status === 422 ? "Ditolak" : "Gagal") : r.label,
          r.error ? "-" : kind(r),r.error ? "-" : pct(r.prediction_score)]);
        log = log.slice(0,100);
        save();
      }
      $("progress").textContent = files.length + " selesai";
    } finally {
      busy = false;
      buttons.forEach(id => $(id).disabled = false);
    }
  };
})();