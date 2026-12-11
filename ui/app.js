"use strict";

const byId = (id) => document.getElementById(id);
const state = { sites: [], domain: "", view: "overview", history: new Map(), busy: false };
const crawlDialog = byId("crawl-dialog");
const imageDialog = byId("image-dialog");
const titles = { overview: "Overview", research: "Research", gallery: "Image library" };
const stages = {
  load: "Loading the pipeline", crawl: "Crawling website pages",
  images: "Saving extracted images", index: "Loading or building the vector index",
  sync: "Syncing vectors to Pinecone", retrieve: "Retrieving relevant passages",
  answer: "Generating an answer with Gemini",
};

function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function safeLink(value) {
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) ? url.href : "";
  } catch {
    return "";
  }
}

async function request(path, body) {
  const options = body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : {};
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "The request failed.");
  return result;
}

const activeSite = () => state.sites.find((site) => site.domain === state.domain);
const activeChat = () => state.history.get(state.domain) || [];

function showNotice(message, error = false) {
  const notice = byId("notice");
  notice.textContent = message;
  notice.hidden = !message;
  notice.toggleAttribute("data-error", error);
}

function setBusy(busy) {
  state.busy = busy;
  byId("ask").disabled = busy || !activeSite();
  byId("new-crawl").disabled = busy;
  byId("clear-chat").disabled = busy || !activeChat().length;
}

function setView(view) {
  state.view = view;
  byId("view-title").textContent = titles[view];
  for (const key of Object.keys(titles)) byId(key).hidden = key !== view;
  document.querySelectorAll(".nav-item").forEach((button) => {
    const current = button.dataset.view === view;
    button.classList.toggle("active", current);
    if (current) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  window.scrollTo(0, 0);
}

function showImage(asset) {
  byId("image-title").textContent = asset.description;
  const image = byId("full-image");
  image.src = asset.src;
  image.alt = asset.description;
  const source = safeLink(asset.source) || safeLink(asset.original);
  const link = byId("image-source");
  link.hidden = !source;
  if (source) link.href = source;
  imageDialog.showModal();
}

function imageCard(asset) {
  const button = element("button", "image-card");
  button.type = "button";
  const image = element("img");
  image.src = asset.src;
  image.alt = "";
  image.loading = "lazy";
  const caption = element("div");
  caption.append(element("strong", "", asset.description));
  const source = safeLink(asset.source);
  if (source) {
    const url = new URL(source);
    caption.append(element("small", "", url.hostname + url.pathname));
  }
  button.append(image, caption);
  button.addEventListener("click", () => showImage(asset));
  return button;
}

function renderImages(target, images, emptyText) {
  target.replaceChildren(...images.map(imageCard));
  if (!images.length) target.append(element("p", "empty", emptyText));
}

function renderGallery() {
  const allImages = activeSite()?.images || [];
  const query = byId("image-search").value.trim().toLowerCase();
  const images = allImages.filter((asset) => [asset.description, asset.source]
    .some((value) => value.toLowerCase().includes(query)));
  byId("gallery-count").textContent = query
    ? images.length + " of " + allImages.length
    : images.length + (images.length === 1 ? " image" : " images");
  renderImages(byId("gallery-images"), images, query ? "No images match this filter." : "This collection has no saved images.");
}

function renderSite() {
  const buttons = state.sites.map((site) => {
    const button = element("button", "site-item");
    const current = site.domain === state.domain;
    button.classList.toggle("active", current);
    button.setAttribute("aria-pressed", String(current));
    const avatar = element("span", "site-avatar", site.domain.slice(0, 2).toUpperCase());
    avatar.setAttribute("aria-hidden", "true");
    button.append(avatar, document.createTextNode(site.domain));
    button.addEventListener("click", () => {
      state.domain = site.domain;
      byId("image-search").value = "";
      renderSite();
    });
    return button;
  });
  byId("sites").replaceChildren(...buttons);
  byId("site-count").textContent = state.sites.length;
  const site = activeSite();
  byId("collection-title").textContent = site?.domain || "Select a site";
  const cache = byId("cache-state");
  cache.hidden = !site;
  cache.textContent = site?.indexed ? "Local index cached" : "Text cached";
  byId("page-count").textContent = site ? site.pages.toLocaleString() : "—";
  byId("image-count").textContent = site ? site.images.length.toLocaleString() : "—";
  byId("text-size").textContent = site
    ? (site.bytes >= 1048576 ? (site.bytes / 1048576).toFixed(1) + " MB" : Math.ceil(site.bytes / 1024) + " KB")
    : "—";
  document.querySelectorAll(".current-domain").forEach((label) => {
    label.textContent = site?.domain || "Select a cached site or start a new crawl.";
  });
  const preview = [...(site?.images || [])].sort((a, b) =>
    Number(a.description === "Website content image") - Number(b.description === "Website content image"));
  renderImages(byId("preview"), preview.slice(0, 3), "Saved images will appear after a crawl.");
  renderGallery();
  renderChat();
  setBusy(state.busy);
}

async function loadSites(preferred) {
  const { sites } = await request("/api/sites");
  state.sites = sites;
  state.domain = [preferred, state.domain, "sit.ac.in", sites[0]?.domain]
    .find((domain) => sites.some((site) => site.domain === domain)) || "";
  renderSite();
}

function appendInline(node, input) {
  const tokens = /(!?\[[^\]\n]+\]\([^\s)]+\)|\*\*[^*\n]+\*\*|`[^`\n]+`)/g;
  let offset = 0;
  for (const match of input.matchAll(tokens)) {
    node.append(input.slice(offset, match.index));
    const token = match[0];
    if (token.startsWith("**")) node.append(element("strong", "", token.slice(2, -2)));
    else if (token.startsWith("`")) node.append(element("code", "", token.slice(1, -1)));
    else {
      const parts = token.match(/^!?\[([^\]]+)\]\(([^)]+)\)$/);
      const link = safeLink(parts[2]);
      if (token.startsWith("!") || !link) node.append(parts[1]);
      else {
        const anchor = element("a", "", parts[1]);
        anchor.href = link;
        anchor.target = "_blank";
        anchor.rel = "noopener noreferrer";
        node.append(anchor);
      }
    }
    offset = match.index + token.length;
  }
  node.append(input.slice(offset));
}

function renderAnswer(result) {
  const answer = element("div", "answer");
  let list;
  for (const line of result.answer.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) { list = undefined; continue; }
    if (/^!\[[^\]]*\]\([^)]*\)$/.test(trimmed)) continue;
    const bullet = trimmed.match(/^([-*]|\d+\.)\s+(.+)/);
    if (bullet) {
      const type = /\d/.test(bullet[1]) ? "OL" : "UL";
      if (list?.tagName !== type) {
        list = element(type.toLowerCase());
        answer.append(list);
      }
      const row = element("li");
      appendInline(row, bullet[2]);
      list.append(row);
    } else {
      list = undefined;
      const title = /^#{1,6}\s+/.test(trimmed);
      const row = element(title ? "h3" : "p");
      appendInline(row, title ? trimmed.replace(/^#+\s+/, "") : trimmed);
      answer.append(row);
    }
  }
  if (result.images.length) {
    const images = element("div", "image-grid");
    renderImages(images, result.images, "");
    answer.append(images);
  }
  if (!answer.childNodes.length) answer.append(element("p", "", "No displayable answer was returned."));
  return answer;
}

function renderEvidence(result) {
  const target = byId("evidence");
  byId("engine").textContent = result ? result.engine : "Semantic matches";
  target.replaceChildren();
  if (!result?.matches.length) {
    target.append(element("p", "empty", "Retrieved passages will appear here after an answer."));
    return;
  }
  result.matches.forEach((match, index) => {
    const details = element("details", "passage");
    details.append(element("summary", "", "Passage " + (index + 1) + " · similarity " + match.score.toFixed(3)),
      element("p", "", match.text));
    const source = safeLink(match.source);
    if (source) {
      const link = element("a", "text-button", "Open source ↗");
      link.href = source;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      details.append(link);
    }
    target.append(details);
  });
}

function renderChat() {
  const target = byId("conversation");
  const chat = activeChat();
  target.replaceChildren();
  if (!chat.length) {
    target.append(element("p", "empty", activeSite()
      ? "Ask a question about " + state.domain + " to begin."
      : "Select a cached site or start a crawl to begin."));
  }
  for (const entry of chat) {
    target.append(element("p", "question-bubble", entry.question));
    if (entry.result) target.append(renderAnswer(entry.result));
    else target.append(element("p", "empty", entry.error || "Working on your question…"));
  }
  target.scrollTop = target.scrollHeight;
  renderEvidence([...chat].reverse().find((entry) => entry.result)?.result);
}

async function runJob(path, payload) {
  const { id } = await request(path, payload);
  let failures = 0;
  while (true) {
    await new Promise((resolve) => setTimeout(resolve, 850));
    let job;
    try {
      job = await request("/api/jobs/" + id);
      failures = 0;
    } catch (error) {
      if (++failures >= 3) throw error;
      continue;
    }
    if (job.status === "done") return job.result;
    if (job.status === "error") throw new Error(job.error);
    showNotice((stages[job.stage] || "Running pipeline") + "…");
  }
}

document.querySelectorAll("[data-view]").forEach((button) => {
  button.addEventListener("click", () => setView(button.dataset.view));
});
byId("image-search").addEventListener("input", renderGallery);
byId("close-image").addEventListener("click", () => imageDialog.close());
byId("close-crawl").addEventListener("click", () => crawlDialog.close());
byId("crawl-mode").addEventListener("change", () => {
  const cached = byId("crawl-mode").value === "cached";
  byId("page-field").hidden = cached;
  byId("pages").disabled = cached;
});
byId("new-crawl").addEventListener("click", () => {
  byId("url").value = activeSite() ? "https://" + state.domain : "";
  byId("crawl-mode").value = activeSite() ? "cached" : "fresh";
  byId("crawl-mode").dispatchEvent(new Event("change"));
  crawlDialog.showModal();
});
byId("crawl-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = {
    url: byId("url").value.trim(), pages: Number(byId("pages").value),
    cached: byId("crawl-mode").value === "cached", cloud: byId("vector-engine").value === "cloud",
  };
  if (payload.cached) payload.pages = 75;
  setBusy(true);
  crawlDialog.close();
  showNotice("Starting the pipeline…");
  try {
    const result = await runJob("/api/crawl", payload);
    await loadSites(result.domain);
    setView("overview");
    showNotice(result.domain + " is ready · " + result.chunks.toLocaleString() + " chunks · " + result.engine);
  } catch (error) {
    showNotice(error.message, true);
  } finally {
    setBusy(false);
  }
});

byId("question-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = byId("question");
  const question = input.value.trim();
  const domain = state.domain;
  if (!question || !domain || state.busy) return;
  const chat = activeChat();
  const entry = { question };
  chat.push(entry);
  state.history.set(domain, chat);
  input.value = "";
  setBusy(true);
  renderChat();
  showNotice("Preparing the question…");
  try {
    entry.result = await runJob("/api/ask", { url: "https://" + domain, question });
    showNotice("");
  } catch (error) {
    entry.error = error.message;
    showNotice("Question could not be completed for " + domain + ".", true);
  } finally {
    if (domain === state.domain) renderChat();
    setBusy(false);
  }
});

byId("clear-chat").addEventListener("click", () => {
  state.history.delete(state.domain);
  renderChat();
  setBusy(false);
});

setView("overview");
setBusy(false);
loadSites().catch((error) => showNotice(error.message, true));
