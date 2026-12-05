const params = new URLSearchParams(window.location.search);
const docId = params.get("id");

const userEmailEl = document.getElementById("user-email");
const logoutBtn = document.getElementById("logout-btn");
const errorBanner = document.getElementById("error-banner");
const docTitle = document.getElementById("doc-title");
const docMeta = document.getElementById("doc-meta");
const textPanel = document.getElementById("text-panel");
const downloadLink = document.getElementById("download-link");
const deleteBtn = document.getElementById("delete-btn");

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.add("show");
}

function formatSize(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDate(iso) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, {
    year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

async function requireAuth() {
  const res = await fetch("/api/auth/me", { credentials: "include" });
  if (!res.ok) {
    window.location.replace("/index.html");
    return null;
  }
  const data = await res.json();
  userEmailEl.textContent = data.user.email;
  return data.user;
}

async function loadDocument() {
  if (!docId) {
    showError("No document specified");
    return;
  }
  const res = await fetch(`/api/documents/${docId}`, { credentials: "include" });
  if (res.status === 401) {
    window.location.replace("/index.html");
    return;
  }
  if (res.status === 404) {
    docTitle.textContent = "Not found";
    textPanel.textContent = "This document doesn't exist, or doesn't belong to you.";
    return;
  }
  const data = await res.json();
  const doc = data.document;

  docTitle.textContent = doc.filename;
  docMeta.textContent = `${doc.page_count} pages · ${formatSize(doc.file_size)} · uploaded ${formatDate(doc.uploaded_at)}`;
  downloadLink.href = `/api/documents/${doc.id}/download`;

  textPanel.innerHTML = doc.pages
    .map((p) => `<span class="page-marker" id="page-${p.page}">Page ${p.page}</span>${escapeHtml(p.text || "(no extractable text on this page)")}`)
    .join("\n");
}

deleteBtn.addEventListener("click", async () => {
  if (!confirm("Delete this document? This cannot be undone.")) return;
  const res = await fetch(`/api/documents/${docId}`, { method: "DELETE", credentials: "include" });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    showError(data.error || "Could not delete document");
    return;
  }
  window.location.replace("/library.html");
});

const reindexBtn = document.getElementById("reindex-btn");

// Called from chat.js when a citation's "Jump to page" button is clicked.
function jumpToPage(page) {
  const marker = document.getElementById(`page-${page}`);
  if (!marker) return;
  textPanel.scrollTo({ top: marker.offsetTop - textPanel.offsetTop - 8, behavior: "smooth" });
  marker.classList.remove("flash");
  void marker.offsetWidth; // restart the animation
  marker.classList.add("flash");
  textPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}

reindexBtn.addEventListener("click", async () => {
  reindexBtn.disabled = true;
  const original = reindexBtn.textContent;
  reindexBtn.textContent = "Re-indexing…";
  try {
    const res = await fetch(`/api/documents/${docId}/reindex`, { method: "POST", credentials: "include" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "Could not re-index");
    reindexBtn.textContent = `Done (${data.chunks} chunks)`;
  } catch (err) {
    showError(err.message);
    reindexBtn.textContent = original;
  } finally {
    setTimeout(() => { reindexBtn.textContent = original; reindexBtn.disabled = false; }, 2500);
  }
});

logoutBtn.addEventListener("click", async () => {
  await fetch("/api/auth/logout", { method: "POST", credentials: "include" });
  window.location.replace("/index.html");
});

(async function init() {
  const user = await requireAuth();
  if (user) loadDocument();
})();
