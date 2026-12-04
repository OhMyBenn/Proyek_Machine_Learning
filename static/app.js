(() => {
  const $ = (id) => document.getElementById(id);
  const form = $("form"),
    file = $("file"),
    drop = $("drop"),
    preview = $("preview"),
    hint = $("hint");
  const go = $("go"),
    reset = $("reset"),
    errBox = $("error"),
    result = $("result");
  const MAX = 8 * 1024 * 1024;

  const showError = (msg) => {
    errBox.textContent = msg || "";
    errBox.hidden = !msg;
  };

  function setFile(f) {
    showError("");
    result.hidden = true;
    if (!f) return;
    if (!f.type.startsWith("image/"))
      return showError("File harus berupa gambar.");
    if (f.size > MAX)
      return showError("Ukuran file terlalu besar (maksimal 8 MB).");
    const dt = new DataTransfer();
    dt.items.add(f);
    file.files = dt.files;
    preview.src = URL.createObjectURL(f);
    preview.hidden = false;
    hint.hidden = true;
    go.disabled = false;
    reset.hidden = false;
  }

  function clearAll() {
    file.value = "";
    preview.hidden = true;
    hint.hidden = false;
    go.disabled = true;
    reset.hidden = true;
    result.hidden = true;
    showError("");
  }

  file.addEventListener("change", () => setFile(file.files[0]));
  reset.addEventListener("click", clearAll);
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      file.click();
    }
  });
  ["dragenter", "dragover"].forEach((t) =>
    drop.addEventListener(t, (e) => {
      e.preventDefault();
      drop.classList.add("over");
    }),
  );
  ["dragleave", "drop"].forEach((t) =>
    drop.addEventListener(t, (e) => {
      e.preventDefault();
      drop.classList.remove("over");
    }),
  );
  drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

  const pct = (n) => n.toFixed(2).replace(".", ",") + "%";

  function render(r) {
    $("label").textContent = r.label;
    $("info").textContent = r.label_info;
    $("acc").textContent = pct(r.accuracy);
    $("acc-note").textContent =
      r.score_kind === "probabilitas"
        ? "Probabilitas kelas hasil identifikasi"
        : "Perkiraan relatif antar kelas";
    $("model-acc").textContent =
      r.model_accuracy == null ? "-" : pct(r.model_accuracy);
    $("area").textContent =
      r.mask_area.toFixed(1).replace(".", ",") + "% dari gambar";
    $("secs").textContent = r.seconds.toFixed(2).replace(".", ",") + " detik";

    const bars = $("bars");
    bars.replaceChildren();
    r.class_scores.forEach((c, i) => {
      const li = document.createElement("li");
      if (i === 0) li.className = "top";
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = c.label;
      const track = document.createElement("span");
      track.className = "track";
      const fill = document.createElement("span");
      fill.className = "fill";
      track.append(fill);
      const p = document.createElement("span");
      p.className = "pct";
      p.textContent = pct(c.percent);
      li.append(name, track, p);
      bars.append(li);
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          fill.style.width = c.percent + "%";
        }),
      );
    });

    const st = $("stages");
    st.replaceChildren();
    r.stages.forEach((s) => {
      const li = document.createElement("li");
      const img = document.createElement("img");
      img.src = s.src;
      img.alt = s.title;
      li.append(img, document.createTextNode(s.title));
      st.append(li);
    });

    result.hidden = false;
    result.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!file.files[0]) return showError("Pilih gambar terlebih dahulu.");
    showError("");
    go.disabled = true;
    go.textContent = "Memproses...";
    try {
      const res = await fetch("/predict", {
        method: "POST",
        body: new FormData(form),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok)
        throw new Error(data.error || "Terjadi kesalahan pada server.");
      render(data);
    } catch (err) {
      showError(err.message || "Tidak dapat terhubung ke server.");
    } finally {
      go.disabled = false;
      go.textContent = "Identifikasi";
    }
  });
})();
