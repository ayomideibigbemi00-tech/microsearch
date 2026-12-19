import type {
  DocumentDetail,
  FolderItem,
  HealthResponse,
  IndexJob,
  Modality,
  PcFolderPreset,
  SearchMode,
  SearchResponse,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let message = `Request failed (${resp.status})`;
    try {
      const body = await resp.json();
      if (body?.detail) message = String(body.detail);
    } catch {
      // ignore non-JSON body
    }
    throw new Error(message);
  }
  return (await resp.json()) as T;
}

export const api = {
  health: () => jsonFetch<HealthResponse>("/api/health"),

  listFolders: async (): Promise<FolderItem[]> => {
    const res = await jsonFetch<{ folders: FolderItem[] }>("/api/folders");
    return res.folders;
  },

  pcFolderPresets: async (): Promise<PcFolderPreset[]> => {
    const res = await jsonFetch<{ presets: PcFolderPreset[] }>("/api/presets/pc-folders");
    return res.presets;
  },

  listJobs: async (): Promise<IndexJob[]> => {
    const res = await jsonFetch<{ jobs: IndexJob[] }>("/api/index/jobs");
    return res.jobs;
  },

  startIndexJob: async (
    targets: { path: string; label?: string }[],
    label?: string,
    force = false,
    useOcr = true
  ): Promise<IndexJob> => {
    const res = await jsonFetch<{ job: IndexJob }>("/api/index/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targets, label: label || null, force, use_ocr: useOcr }),
    });
    return res.job;
  },

  reindexAll: async (force = false): Promise<IndexJob> => {
    const res = await jsonFetch<{ job: IndexJob }>(`/api/index/reindex-all?force=${force}`, {
      method: "POST",
    });
    return res.job;
  },

  cancelJob: async (jobId: string): Promise<IndexJob> => {
    const res = await jsonFetch<{ job: IndexJob }>(
      `/api/index/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: "POST" }
    );
    return res.job;
  },

  indexFolder: (path: string, label?: string, force = false) =>
    jsonFetch<{
      folder: FolderItem;
      indexed: number;
      skipped: number;
      removed: number;
      elapsed_ms: number;
    }>("/api/index/folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, label: label || null, force }),
    }),

  reindexFolder: (folderId: string, force = false) =>
    jsonFetch<{
      folder: FolderItem;
      indexed: number;
      skipped: number;
      removed: number;
      elapsed_ms: number;
    }>(`/api/folders/${encodeURIComponent(folderId)}/reindex?force=${force}`, {
      method: "POST",
    }),

  deleteFolder: (folderId: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/folders/${encodeURIComponent(folderId)}`, {
      method: "DELETE",
    }),

  uploadFile: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return jsonFetch<{ document: DocumentDetail; status: string }>("/api/index/upload", {
      method: "POST",
      body: form,
    });
  },

  search: (params: {
    q: string;
    mode: SearchMode;
    modality: Modality;
    folderId?: string | null;
    limit?: number;
  }) => {
    const qs = new URLSearchParams({
      q: params.q,
      mode: params.mode,
      limit: String(params.limit ?? 30),
    });
    if (params.modality !== "all") qs.set("modality", params.modality);
    if (params.folderId) qs.set("folder_id", params.folderId);
    return jsonFetch<SearchResponse>(`/api/search?${qs.toString()}`);
  },

  searchByImage: (file: File, modality: Modality = "all") => {
    const form = new FormData();
    form.append("file", file);
    const qs = new URLSearchParams();
    if (modality !== "all") qs.set("modality", modality);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return jsonFetch<SearchResponse>(`/api/search/image${suffix}`, {
      method: "POST",
      body: form,
    });
  },

  similarDocuments: (docId: string) =>
    jsonFetch<SearchResponse>(`/api/documents/${encodeURIComponent(docId)}/similar`),

  listDocuments: async (modality: Modality, folderId?: string | null) => {
    const qs = new URLSearchParams({ limit: "60" });
    if (modality !== "all") qs.set("modality", modality);
    if (folderId) qs.set("folder_id", folderId);
    const res = await jsonFetch<{ documents: DocumentDetail[] }>(
      `/api/documents?${qs.toString()}`
    );
    return res.documents;
  },

  getDocument: async (docId: string) => {
    const res = await jsonFetch<{ document: DocumentDetail }>(
      `/api/documents/${encodeURIComponent(docId)}`
    );
    return res.document;
  },

  deleteDocument: (docId: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
    }),

  thumbnailUrl: (docId: string) => `/api/documents/${encodeURIComponent(docId)}/thumbnail`,
  fileUrl: (docId: string) => `/api/documents/${encodeURIComponent(docId)}/file`,
};
