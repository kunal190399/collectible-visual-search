const get = (id) => document.getElementById(id);
const state = { samples: new Map(), selected: null, uploaded: null, objectUrl: null };

function present(card) {
  get("query-image").src = card.image_url;
  get("query-image").alt = card.title;
  get("query-image").hidden = false;
}

function selectCard(card) {
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = null;
  state.uploaded = null;
  state.selected = card;
  get("image-file").value = "";
  get("file-name").hidden = true;
  get("sample").value = state.samples.has(card.id) ? card.id : "";
  present(card);
}

function compare(match, query) {
  const dialog = get("comparison");
  get("compare-query").src = query.image_url;
  get("compare-match").src = match.image_url;
  get("compare-match-title").textContent = match.title + " · " + match.variant;
  get("comparison-text").textContent = "Rank " + match.rank + " · cosine similarity " + match.similarity.toFixed(3);
  get("reuse").onclick = () => {
    dialog.close();
    selectCard(match);
    search();
  };
  dialog.showModal();
}

function renderMatches(matches, query) {
  const fragment = document.createDocumentFragment();
  for (const match of matches) {
    const card = get("match-template").content.firstElementChild.cloneNode(true);
    card.setAttribute("aria-label", "Compare " + match.title + ", " + match.variant);
    const thumb = card.querySelector("img");
    thumb.src = match.image_url;
    thumb.alt = "";
    card.querySelector(".rank").textContent = String(match.rank).padStart(2, "0");
    card.querySelector(".match-title").textContent = match.title;
    card.querySelector(".match-no").textContent = match.id;
    card.querySelector(".match-variant").textContent = match.variant;
    card.querySelector(".score").textContent = match.similarity.toFixed(3);
    card.querySelector(".score").title = "Cosine similarity";
    card.addEventListener("click", () => compare(match, query));
    fragment.append(card);
  }
  get("results").replaceChildren(fragment);
}

async function search() {
  if (!state.selected || get("run").disabled) return;
  const query = state.selected;
  const payload = new FormData();
  payload.set("k", get("match-count").value);
  if (state.uploaded) payload.set("image", state.uploaded);
  else payload.set("sample_id", query.id);

  get("error").hidden = true;
  get("run").disabled = true;
  get("sample").disabled = true;
  get("image-file").disabled = true;
  get("match-count").disabled = true;
  get("results-subtitle").textContent = "Searching the index…";
  get("results").replaceChildren();
  try {
    const response = await fetch("/api/search", { method: "POST", body: payload });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The search request was invalid.");
    get("results-subtitle").textContent = data.matches.length + " matches · " + data.query_ms.toFixed(1) + " ms query · cosine similarity";
    renderMatches(data.matches, query);
  } catch (error) {
    get("error").textContent = error.message;
    get("error").hidden = false;
    get("results-subtitle").textContent = "Search could not finish.";
  } finally {
    get("run").disabled = false;
    get("sample").disabled = false;
    get("image-file").disabled = false;
    get("match-count").disabled = false;
  }
}

get("search-form").addEventListener("submit", (event) => { event.preventDefault(); search(); });
get("match-count").addEventListener("change", search);
get("sample").addEventListener("change", (event) => {
  const card = state.samples.get(event.target.value);
  if (!card) return;
  selectCard(card);
  get("results").replaceChildren();
  get("error").hidden = true;
  get("results-subtitle").textContent = "Ready to search with the selected scan.";
});
get("image-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  get("results").replaceChildren();
  get("results-subtitle").textContent = "Ready to search with the uploaded image.";
  state.objectUrl = URL.createObjectURL(file);
  state.uploaded = file;
  state.selected = { title: file.name, image_url: state.objectUrl };
  get("file-name").textContent = file.name;
  get("file-name").hidden = false;
  get("sample").value = "";
  present(state.selected);
});

async function boot() {
  get("run").disabled = true;
  try {
    const request = await fetch("/api/catalogue");
    if (!request.ok) throw new Error("Catalogue is unavailable.");
    const data = await request.json();
    get("index-count").textContent = data.count.toLocaleString() + " cards indexed";
    const encoder = data.encoder === "demo" ? "Demo descriptor" : data.encoder.split("/").at(-1).split("@")[0];
    get("mode").textContent = data.index + " · " + encoder;
    get("mode").hidden = false;
    get("data-caption").hidden = !data.demo_catalogue;
    for (const sample of data.samples) {
      state.samples.set(sample.id, sample);
      get("sample").append(new Option(sample.title + " · " + sample.id, sample.id));
    }
    selectCard(data.samples[0]);
    get("run").disabled = false;
    search();
  } catch (error) {
    get("results-subtitle").textContent = error.message;
  }
}

boot();
