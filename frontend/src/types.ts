export type Modality = "all" | "image" | "pdf" | "code" | "note";
export type SearchMode = "hybrid" | "semantic" | "keyword";

export interface VaultStats {
  total_documents: number;
  total_chunks: number;
  total_folders: number;
  by_modality: {
    image: number;
    pdf: number;
    code: number;
    note: number;
  };
  db_size_bytes: number;
}

export interface HealthResponse {
  ok: boolean;
  product: string;
  version: string;
  embed_backend: string;
  embed_model: string;
  embed_dim: number;
  onnx_installed: boolean;
  ocr_available: boolean;
  stats: VaultStats;
}

export interface FolderItem {
  id: string;
  path: string;
  label: string;
  file_count: number;
  last_indexed_at: string | null;
  created_at: string;
}

export interface PcFolderPreset {
  label: string;
  path: string;
  already_indexed: boolean;
}

export interface IndexJob {
  id: string;
  label: string;
  targets: { path: string; label: string }[];
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  total_files: number;
  processed: number;
  percent: number;
  indexed: number;
  skipped: number;
  removed: number;
  errors_count: number;
  current_folder: string;
  current_file: string;
  error_message: string | null;
  created_at: string;
  finished_at: string | null;
  elapsed_ms: number;
}

export interface SearchHit {
  document_id: string;
  chunk_id?: number | null;
  title: string;
  filename: string;
  path: string;
  extension: string;
  modality: Exclude<Modality, "all">;
  mime_type: string;
  locator: string;
  snippet: string;
  has_thumbnail: boolean;
  size_bytes: number;
  width?: number | null;
  height?: number | null;
  page_count?: number | null;
  folder_id?: string | null;
  indexed_at?: string | null;
  score: number;
  cosine_score: number;
  match_sources: string[];
}

export interface SearchResponse {
  query: string;
  mode: string;
  backend: string;
  results: SearchHit[];
  timing_ms: {
    fts_ms: number;
    vector_ms: number;
    total_ms: number;
  };
}

export interface DocumentChunk {
  id: number;
  chunk_index: number;
  modality: string;
  locator: string;
  content: string;
  vector_dim: number;
  embed_model: string;
}

export interface DocumentDetail {
  id: string;
  folder_id: string | null;
  path: string;
  filename: string;
  extension: string;
  modality: Exclude<Modality, "all">;
  mime_type: string;
  size_bytes: number;
  title: string;
  preview_text: string;
  thumbnail_path: string | null;
  width: number | null;
  height: number | null;
  page_count: number | null;
  indexed_at: string;
  metadata: Record<string, unknown>;
  chunks?: DocumentChunk[];
}
