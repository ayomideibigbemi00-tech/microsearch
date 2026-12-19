import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  Code2,
  Copy,
  FileText,
  FolderPlus,
  HardDrive,
  Image as ImageIcon,
  Layers,
  RefreshCw,
  Search,
  Sparkles,
  StickyNote,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api } from "./api";
import type {
  DocumentDetail,
  FolderItem,
  HealthResponse,
  IndexJob,
  Modality,
  PcFolderPreset,
  SearchHit,
  SearchMode,
  SearchResponse,
} from "./types";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function modalityIcon(modality: string) {
  switch (modality) {
    case "image":
      return <ImageIcon size={14} />;
    case "pdf":
      return <FileText size={14} />;
    case "code":
      return <Code2 size={14} />;
    default:
      return <StickyNote size={14} />;
  }
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [folders, setFolders] = useState<FolderItem[]>([]);
  const [pcPresets, setPcPresets] = useState<PcFolderPreset[]>([]);
  const [selectedPresets, setSelectedPresets] = useState<string[]>([]);
  const [jobs, setJobs] = useState<IndexJob[]>([]);
  const [selectedFolderId, setSelectedFolderId] = useState<string | null>(null);

  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [modality, setModality] = useState<Modality>("all");

  const [searchResp, setSearchResp] = useState<SearchResponse | null>(null);
  const [recentDocs, setRecentDocs] = useState<DocumentDetail[]>([]);
  const [searching, setSearching] = useState(false);

  const [folderPath, setFolderPath] = useState("");
  const [folderLabel, setFolderLabel] = useState("");
  const [useOcr, setUseOcr] = useState(true);
  const [indexing, setIndexing] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const [inspectorDoc, setInspectorDoc] = useState<DocumentDetail | null>(null);
  const [banner, setBanner] = useState<{ kind: "info" | "error"; text: string } | null>(null);

  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const visualInputRef = useRef<HTMLInputElement | null>(null);

  const refreshMetadata = useCallback(async () => {
    try {
      const [h, f, p, j] = await Promise.all([
        api.health(),
        api.listFolders(),
        api.pcFolderPresets(),
        api.listJobs(),
      ]);
      setHealth(h);
      setFolders(f);
      setPcPresets(p);
      setJobs(j);
      setSelectedPresets((prev) => (prev.length > 0 ? prev : p.map((item) => item.path)));
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to connect to MicroSearch backend.",
      });
    }
  }, []);

  const refreshRecent = useCallback(async () => {
    try {
      const docs = await api.listDocuments(modality, selectedFolderId);
      setRecentDocs(docs);
    } catch {
      // ignore initial error
    }
  }, [modality, selectedFolderId]);

  useEffect(() => {
    void refreshMetadata();
  }, [refreshMetadata]);

  const activeJob = jobs.find((j) => j.status === "queued" || j.status === "running") ?? null;
  const activeJobId = activeJob?.id ?? null;

  useEffect(() => {
    if (!activeJobId) return;
    const interval = window.setInterval(async () => {
      try {
        const [j, h] = await Promise.all([api.listJobs(), api.health()]);
        setJobs(j);
        setHealth(h);
        const stillRunning = j.some((item) => item.status === "queued" || item.status === "running");
        if (!stillRunning) {
          const finished = j.find((item) => item.id === activeJobId);
          if (finished) {
            setBanner({
              kind: finished.status === "failed" ? "error" : "info",
              text:
                finished.status === "failed"
                  ? `Indexing failed: ${finished.error_message ?? "unknown error"}`
                  : `${finished.label} (${finished.status}): +${finished.indexed} indexed, ${finished.skipped} unchanged, -${finished.removed} removed in ${(finished.elapsed_ms / 1000).toFixed(1)}s.`,
            });
          }
          await refreshMetadata();
          await refreshRecent();
        }
      } catch {
        // ignore transient poll error
      }
    }, 800);
    return () => window.clearInterval(interval);
  }, [activeJobId, refreshMetadata, refreshRecent]);

  useEffect(() => {
    if (!query.trim()) {
      setSearchResp(null);
      void refreshRecent();
      return;
    }
    const timer = window.setTimeout(async () => {
      setSearching(true);
      try {
        const res = await api.search({
          q: query,
          mode,
          modality,
          folderId: selectedFolderId,
        });
        setSearchResp(res);
      } catch (err) {
        setBanner({
          kind: "error",
          text: err instanceof Error ? err.message : "Search failed.",
        });
      } finally {
        setSearching(false);
      }
    }, 180);

    return () => window.clearTimeout(timer);
  }, [query, mode, modality, selectedFolderId, refreshRecent]);

  async function handleIndexFolder(e: React.FormEvent) {
    e.preventDefault();
    if (!folderPath.trim()) return;
    setIndexing(true);
    setBanner(null);
    try {
      const job = await api.startIndexJob(
        [{ path: folderPath.trim(), label: folderLabel.trim() || undefined }],
        folderLabel.trim() || undefined,
        false,
        useOcr
      );
      setFolderPath("");
      setFolderLabel("");
      setJobs((prev) => [job, ...prev.filter((item) => item.id !== job.id)]);
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Folder indexing failed.",
      });
    } finally {
      setIndexing(false);
    }
  }

  async function handleIndexPcFolders() {
    const chosen = pcPresets.filter((p) => selectedPresets.includes(p.path));
    if (chosen.length === 0) return;
    setIndexing(true);
    setBanner(null);
    try {
      const job = await api.startIndexJob(
        chosen.map((c) => ({ path: c.path, label: c.label })),
        `My PC (${chosen.map((c) => c.label).join(", ")})`,
        false,
        useOcr
      );
      setJobs((prev) => [job, ...prev.filter((item) => item.id !== job.id)]);
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to start PC indexing job.",
      });
    } finally {
      setIndexing(false);
    }
  }

  async function handleReindexAll() {
    setIndexing(true);
    setBanner(null);
    try {
      const job = await api.reindexAll(false);
      setJobs((prev) => [job, ...prev.filter((item) => item.id !== job.id)]);
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Re-index all failed.",
      });
    } finally {
      setIndexing(false);
    }
  }

  async function handleCancelJob(jobId: string) {
    try {
      const updated = await api.cancelJob(jobId);
      setJobs((prev) => prev.map((j) => (j.id === jobId ? updated : j)));
    } catch {
      // ignore
    }
  }

  function togglePreset(path: string) {
    setSelectedPresets((prev) =>
      prev.includes(path) ? prev.filter((p) => p !== path) : [...prev, path]
    );
  }

  async function handleReindex(folderId: string) {
    const folder = folders.find((f) => f.id === folderId);
    if (!folder) return;
    setIndexing(true);
    setBanner(null);
    try {
      const job = await api.startIndexJob(
        [{ path: folder.path, label: folder.label }],
        `Re-index ${folder.label}`
      );
      setJobs((prev) => [job, ...prev.filter((item) => item.id !== job.id)]);
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Re-index failed.",
      });
    } finally {
      setIndexing(false);
    }
  }

  async function handleDeleteFolder(folderId: string) {
    try {
      await api.deleteFolder(folderId);
      if (selectedFolderId === folderId) setSelectedFolderId(null);
      await refreshMetadata();
      await refreshRecent();
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to remove folder.",
      });
    }
  }

  async function handleFilesUpload(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    setIndexing(true);
    setBanner(null);
    let okCount = 0;
    const errors: string[] = [];
    for (const file of Array.from(fileList)) {
      try {
        await api.uploadFile(file);
        okCount += 1;
      } catch (err) {
        errors.push(`${file.name}: ${err instanceof Error ? err.message : "failed"}`);
      }
    }
    setIndexing(false);
    if (errors.length > 0) {
      setBanner({ kind: "error", text: `Uploaded ${okCount}; errors: ${errors.join("; ")}` });
    } else {
      setBanner({ kind: "info", text: `Indexed ${okCount} uploaded file(s).` });
    }
    await refreshMetadata();
    await refreshRecent();
  }

  async function handleVisualSearch(fileList: FileList | null) {
    const file = fileList?.[0];
    if (!file) return;
    setSearching(true);
    setBanner(null);
    try {
      const res = await api.searchByImage(file, modality);
      setQuery("");
      setSearchResp(res);
      setBanner({
        kind: "info",
        text: `Visual similarity search for "${file.name}" (${res.timing_ms.total_ms} ms).`,
      });
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Visual search failed.",
      });
    } finally {
      setSearching(false);
    }
  }

  async function handleFindSimilar(docId: string, title: string) {
    setSearching(true);
    setBanner(null);
    try {
      const res = await api.similarDocuments(docId);
      setSearchResp(res);
      setInspectorDoc(null);
      setBanner({
        kind: "info",
        text: `Showing items most similar to "${title}" (${res.timing_ms.total_ms} ms).`,
      });
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Similarity search failed.",
      });
    } finally {
      setSearching(false);
    }
  }

  async function openInspector(docId: string) {
    try {
      const detail = await api.getDocument(docId);
      setInspectorDoc(detail);
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Could not load document.",
      });
    }
  }

  async function handleDeleteDoc(docId: string) {
    try {
      await api.deleteDocument(docId);
      setInspectorDoc(null);
      if (searchResp) {
        setSearchResp({
          ...searchResp,
          results: searchResp.results.filter((r) => r.document_id !== docId),
        });
      }
      await refreshMetadata();
      await refreshRecent();
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to delete document.",
      });
    }
  }

  const stats = health?.stats;
  const showingSearch = searchResp !== null;
  const displayedHits: SearchHit[] = showingSearch
    ? searchResp.results
    : recentDocs.map((d) => ({
        document_id: d.id,
        title: d.title,
        filename: d.filename,
        path: d.path,
        extension: d.extension,
        modality: d.modality,
        mime_type: d.mime_type,
        locator:
          d.modality === "image" && d.width && d.height
            ? `${d.width}×${d.height}`
            : d.page_count
              ? `${d.page_count} pages`
              : d.extension.replace(".", "").toUpperCase(),
        snippet: d.preview_text,
        has_thumbnail: Boolean(d.thumbnail_path),
        size_bytes: d.size_bytes,
        width: d.width,
        height: d.height,
        page_count: d.page_count,
        folder_id: d.folder_id,
        indexed_at: d.indexed_at,
        score: 0,
        cosine_score: 0,
        match_sources: [],
      }));

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Layers size={20} />
          </div>
          <div>
            <h1>MicroSearch</h1>
            <p>Offline CLIP + FTS5 Local Search</p>
          </div>
        </div>

        <div className="status-card">
          <div className="status-row">
            <span style={{ color: "var(--muted)" }}>Engine</span>
            <span className={`pill ${health?.embed_backend === "onnx_clip" ? "green" : "amber"}`}>
              {health?.embed_backend === "onnx_clip" ? "ONNX CLIP" : "Local Fallback"}
            </span>
          </div>
          <div className="status-row">
            <span style={{ color: "var(--muted)" }}>Indexed Files</span>
            <strong>{stats?.total_documents ?? 0}</strong>
          </div>
          <div className="status-row">
            <span style={{ color: "var(--muted)" }}>Chunks &amp; Vectors</span>
            <strong>{stats?.total_chunks ?? 0}</strong>
          </div>
          <div className="status-row">
            <span style={{ color: "var(--muted)" }}>Index Size</span>
            <strong>{formatBytes(stats?.db_size_bytes ?? 0)}</strong>
          </div>
        </div>

        {pcPresets.length > 0 && (
          <div>
            <h2 className="section-title">Index My PC Folders</h2>
            <div className="preset-grid">
              {pcPresets.map((p) => {
                const selected = selectedPresets.includes(p.path);
                return (
                  <button
                    key={p.path}
                    type="button"
                    className={`preset-chip ${selected ? "selected" : ""}`}
                    onClick={() => togglePreset(p.path)}
                    title={p.path}
                  >
                    {p.label}
                    {p.already_indexed ? " ✓" : ""}
                  </button>
                );
              })}
            </div>
            <label
              style={{
                display: "flex",
                alignItems: "center",
                gap: 7,
                fontSize: "0.76rem",
                color: "var(--muted)",
                marginBottom: 8,
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={useOcr}
                onChange={(e) => setUseOcr(e.target.checked)}
              />
              Screenshot OCR (reads text inside images)
            </label>
            <button
              className="btn primary"
              style={{ width: "100%" }}
              type="button"
              disabled={indexing || Boolean(activeJob) || selectedPresets.length === 0}
              onClick={() => void handleIndexPcFolders()}
            >
              <HardDrive size={15} />
              Index Selected ({selectedPresets.length})
            </button>
          </div>
        )}

        <div>
          <h2 className="section-title">Index Custom Folder</h2>
          <form className="index-form" onSubmit={handleIndexFolder}>
            <input
              className="input"
              placeholder="C:\Users\User\Pictures\Screenshots"
              value={folderPath}
              onChange={(e) => setFolderPath(e.target.value)}
            />
            <input
              className="input"
              placeholder="Optional label (e.g. Uni Notes)"
              value={folderLabel}
              onChange={(e) => setFolderLabel(e.target.value)}
            />
            <button
              className="btn"
              type="submit"
              disabled={indexing || Boolean(activeJob) || !folderPath.trim()}
            >
              <FolderPlus size={15} />
              {indexing ? "Starting..." : "Index Folder"}
            </button>
          </form>
        </div>

        <div>
          <h2 className="section-title">Upload Files / Screenshots</h2>
          <div
            className={`dropzone ${dragActive ? "active" : ""}`}
            onClick={() => uploadInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              void handleFilesUpload(e.dataTransfer.files);
            }}
          >
            <Upload size={18} style={{ marginBottom: 6 }} />
            <div>Drop PNG, JPG, PDF, MD, or Code</div>
            <div style={{ fontSize: "0.72rem", marginTop: 2 }}>or click to browse</div>
          </div>
          <input
            ref={uploadInputRef}
            type="file"
            multiple
            hidden
            onChange={(e) => void handleFilesUpload(e.target.files)}
          />
        </div>

        <div style={{ flex: 1, minHeight: 0, overflowY: "auto" }}>
          <div className="status-row" style={{ marginBottom: 8 }}>
            <h2 className="section-title" style={{ margin: 0 }}>
              Indexed Sources ({folders.length})
            </h2>
            {folders.length > 0 && (
              <button
                className="btn icon-btn"
                title="Re-index all watched folders"
                disabled={indexing || Boolean(activeJob)}
                onClick={() => void handleReindexAll()}
              >
                <RefreshCw size={13} />
              </button>
            )}
          </div>
          <div className="folder-list">
            {folders.length === 0 ? (
              <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>
                No folders indexed yet. Add a local directory or drop files above.
              </div>
            ) : (
              folders.map((f) => (
                <div
                  key={f.id}
                  className={`folder-item ${selectedFolderId === f.id ? "selected" : ""}`}
                  onClick={() => setSelectedFolderId(selectedFolderId === f.id ? null : f.id)}
                >
                  <div className="folder-meta">
                    <div className="folder-label">{f.label}</div>
                    <div className="folder-sub">
                      {f.file_count} files · {f.path}
                    </div>
                  </div>
                  <div className="folder-actions" onClick={(e) => e.stopPropagation()}>
                    <button
                      className="btn icon-btn"
                      title="Re-index incrementally"
                      onClick={() => void handleReindex(f.id)}
                      disabled={indexing}
                    >
                      <RefreshCw size={13} />
                    </button>
                    <button
                      className="btn icon-btn danger"
                      title="Remove from index"
                      onClick={() => void handleDeleteFolder(f.id)}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </aside>

      <main className="main">
        <div className="search-bar-wrap">
          <div className="search-box">
            <Search size={19} color="var(--muted)" />
            <input
              className="search-input"
              placeholder='Search screenshots, PDFs, code & notes... e.g. "FastAPI error screenshot" or "federated diagram"'
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button className="btn icon-btn" onClick={() => setQuery("")} title="Clear">
                <X size={15} />
              </button>
            )}
            <button
              className="btn"
              onClick={() => visualInputRef.current?.click()}
              title="Reverse Image / Visual Similarity Search"
            >
              <Camera size={15} />
              Visual Search
            </button>
            <input
              ref={visualInputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => void handleVisualSearch(e.target.files)}
            />
          </div>

          <div className="controls-row">
            <div className="filter-pills">
              {(
                [
                  ["all", "All", stats?.total_documents ?? 0],
                  ["image", "Images", stats?.by_modality.image ?? 0],
                  ["pdf", "PDFs", stats?.by_modality.pdf ?? 0],
                  ["code", "Code", stats?.by_modality.code ?? 0],
                  ["note", "Notes", stats?.by_modality.note ?? 0],
                ] as const
              ).map(([key, label, count]) => (
                <button
                  key={key}
                  className={`filter-pill ${modality === key ? "active" : ""}`}
                  onClick={() => setModality(key)}
                >
                  {label} <span>({count})</span>
                </button>
              ))}
            </div>

            <div className="mode-select">
              {searchResp && (
                <span className="pill green">
                  {searchResp.timing_ms.total_ms} ms · {searchResp.results.length} hits
                </span>
              )}
              <select
                className="select"
                value={mode}
                onChange={(e) => setMode(e.target.value as SearchMode)}
              >
                <option value="hybrid">Hybrid (FTS5 + CLIP RRF)</option>
                <option value="semantic">Semantic (CLIP Vector)</option>
                <option value="keyword">Keyword (FTS5 BM25)</option>
              </select>
            </div>
          </div>
        </div>

        {activeJob && (
          <div className="job-card">
            <div className="job-head">
              <strong>
                Indexing {activeJob.label} — {activeJob.percent}%
              </strong>
              <button
                className="btn danger"
                style={{ padding: "4px 10px", fontSize: "0.76rem" }}
                onClick={() => void handleCancelJob(activeJob.id)}
              >
                Cancel
              </button>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${activeJob.percent}%` }} />
            </div>
            <div className="job-sub">
              <span>
                {activeJob.processed} / {activeJob.total_files || "?"} files · +{activeJob.indexed}{" "}
                new · {activeJob.skipped} unchanged
              </span>
              <span>
                {activeJob.current_folder}
                {activeJob.current_file ? ` / ${activeJob.current_file}` : ""}
              </span>
            </div>
          </div>
        )}

        {banner && (
          <div className={`banner ${banner.kind}`}>
            <span>{banner.text}</span>
            <button className="btn icon-btn" onClick={() => setBanner(null)}>
              <X size={14} />
            </button>
          </div>
        )}

        {searching ? (
          <div className="empty-state">Searching local index...</div>
        ) : displayedHits.length === 0 ? (
          <div className="empty-state">
            <Sparkles size={28} color="var(--accent)" />
            <strong style={{ color: "var(--text)" }}>
              {showingSearch ? "No matching files found" : "Your MicroSearch index is empty"}
            </strong>
            <span>
              {showingSearch
                ? "Try switching between Hybrid, Semantic, and Keyword modes or broadening your query."
                : "Add a local folder path on the left (e.g. Screenshots, Projects, or Notes) or drag & drop files to begin."}
            </span>
          </div>
        ) : (
          <div className="results-grid">
            {displayedHits.map((hit) => (
              <article
                key={hit.document_id}
                className="result-card"
                onClick={() => void openInspector(hit.document_id)}
              >
                {hit.modality === "image" && hit.has_thumbnail && (
                  <div className="thumb-wrap">
                    <img
                      src={api.thumbnailUrl(hit.document_id)}
                      alt={hit.filename}
                      loading="lazy"
                    />
                  </div>
                )}
                <div className="card-body">
                  <div className="card-header">
                    <div className="card-title">{hit.title}</div>
                    <span className="pill blue">
                      {modalityIcon(hit.modality)}
                      {hit.modality}
                    </span>
                  </div>
                  <div className="card-path" title={hit.path}>
                    {hit.path}
                  </div>
                  {hit.snippet && <div className="card-snippet">{hit.snippet}</div>}
                  <div className="card-footer">
                    <div className="badge-row">
                      {hit.locator && <span className="pill">{hit.locator}</span>}
                      {hit.match_sources.map((src) => (
                        <span key={src} className="pill green">
                          {src}
                        </span>
                      ))}
                      {hit.cosine_score > 0 && (
                        <span className="pill">cos {(hit.cosine_score * 100).toFixed(0)}%</span>
                      )}
                    </div>
                    <button
                      className="btn icon-btn"
                      title="Find visually/semantically similar"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleFindSimilar(hit.document_id, hit.title);
                      }}
                    >
                      <Sparkles size={13} />
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </main>

      {inspectorDoc && (
        <div className="modal-backdrop" onClick={() => setInspectorDoc(null)}>
          <div className="inspector" onClick={(e) => e.stopPropagation()}>
            <div className="status-row">
              <div>
                <h2 style={{ margin: 0, fontSize: "1.05rem" }}>{inspectorDoc.title}</h2>
                <div style={{ fontSize: "0.75rem", color: "var(--muted)", marginTop: 4 }}>
                  {inspectorDoc.path}
                </div>
              </div>
              <button className="btn icon-btn" onClick={() => setInspectorDoc(null)}>
                <X size={16} />
              </button>
            </div>

            <div className="badge-row">
              <span className="pill blue">{inspectorDoc.modality}</span>
              <span className="pill">{formatBytes(inspectorDoc.size_bytes)}</span>
              {inspectorDoc.width && inspectorDoc.height && (
                <span className="pill">
                  {inspectorDoc.width}×{inspectorDoc.height}
                </span>
              )}
              {inspectorDoc.page_count && <span className="pill">{inspectorDoc.page_count} pages</span>}
            </div>

            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button
                className="btn"
                onClick={() => {
                  void navigator.clipboard.writeText(inspectorDoc.path);
                  setBanner({ kind: "info", text: "Copied file path to clipboard." });
                }}
              >
                <Copy size={14} /> Copy Path
              </button>
              <button
                className="btn"
                onClick={() => void handleFindSimilar(inspectorDoc.id, inspectorDoc.title)}
              >
                <Sparkles size={14} /> Find Similar
              </button>
              <a
                className="btn"
                href={api.fileUrl(inspectorDoc.id)}
                target="_blank"
                rel="noreferrer"
                style={{ textDecoration: "none" }}
              >
                Open Raw File
              </a>
              <button
                className="btn danger"
                onClick={() => void handleDeleteDoc(inspectorDoc.id)}
              >
                <Trash2 size={14} /> Remove
              </button>
            </div>

            {inspectorDoc.modality === "image" && (
              <img
                className="inspector-img"
                src={api.fileUrl(inspectorDoc.id)}
                alt={inspectorDoc.filename}
              />
            )}

            <div>
              <h3 className="section-title">
                Indexed Chunks ({inspectorDoc.chunks?.length ?? 0})
              </h3>
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                {(inspectorDoc.chunks ?? []).map((chunk) => (
                  <div key={chunk.id} className="chunk-box">
                    <div className="chunk-loc">
                      {chunk.locator || `Chunk #${chunk.chunk_index + 1}`} · {chunk.embed_model} (
                      {chunk.vector_dim}d)
                    </div>
                    <pre className="chunk-text">{chunk.content}</pre>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
