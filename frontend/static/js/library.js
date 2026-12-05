const docList = document.getElementById("doc-list");
const emptyState = document.getElementById("empty-state");
const errorBanner = document.getElementById("error-banner");
const fileInput = document.getElementById("file-input");
const uploadBtn = document.getElementById("upload-btn");
const userEmailEl = document.getElementById("user-email");
const logoutBtn = document.getElementById("logout-btn");

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.add("show");
}
function clearError() {
  errorBanner.classList.remove("show");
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

async function loadDocuments() {
  const res = await fetch("/api/documents", { credentials: "include" });
  if (res.status === 401) {
    window.location.replace("/index.html");
    return;
  }
  const data = await res.json();
  renderDocuments(data.documents || []);
}

function renderDocuments(docs) {
  docList.innerHTML = "";
  emptyState.style.display = docs.length ? "none" : "block";

  docs.forEach((doc, i) => {
    const li = document.createElement("li");
    li.className = "doc-row";
    li.innerHTML = `
      <span class="idx mono">${String(i + 1).padStart(2, "0")}</span>
      <div class="doc-main">
        <a class="doc-name" href="/document.html?id=${doc.id}">${escapeHtml(doc.filename)}</a>
        <div class="doc-meta">${doc.page_count} pages · ${formatSize(doc.file_size)} · uploaded ${formatDate(doc.uploaded_at)}</div>
      </div>
      <button class="btn-danger" data-id="${doc.id}">Delete</button>
    `;
    li.querySelector("button.btn-danger").addEventListener("click", (e) => {
      e.stopPropagation();
      deleteDocument(doc.id, doc.filename);
    });
    docList.appendChild(li);
  });
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

async function deleteDocument(id, filename) {
  if (!confirm(`Delete "${filename}"? This cannot be undone.`)) return;
  const res = await fetch(`/api/documents/${id}`, { method: "DELETE", credentials: "include" });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    showError(data.error || "Could not delete document");
    return;
  }
  loadDocuments();
}

uploadBtn.addEventListener("click", async () => {
  clearError();
  const file = fileInput.files[0];
  if (!file) {
    showError("Choose a PDF file first");
    return;
  }
  if (file.type !== "application/pdf" && !file.name.toLowerCase().endsWith(".pdf")) {
    showError("Only PDF files are allowed");
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showError("File exceeds the 20 MB limit");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  uploadBtn.disabled = true;
  uploadBtn.textContent = "Uploading...";

  try {
    const res = await fetch("/api/documents", {
      method: "POST",
      credentials: "include",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Upload failed");
      return;
    }
    fileInput.value = "";
    loadDocuments();
  } catch (err) {
    showError("Could not reach the server. Please try again.");
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "Upload";
  }
});

logoutBtn.addEventListener("click", async () => {
  await fetch("/api/auth/logout", { method: "POST", credentials: "include" });
  window.location.replace("/index.html");
});

(async function init() {
  const user = await requireAuth();
  if (user) loadDocuments();
})();
