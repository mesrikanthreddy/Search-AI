import type { Document, SearchResponse } from "./types";

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8001";

async function parseOrThrow(response: Response) {
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${response.status})`);
  }
  return response.json();
}

export async function uploadDocument(file: File): Promise<{ document_id: number; chunk_count: number }> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(`${API_URL}/api/upload`, {
    method: "POST",
    body: formData,
  });
  return parseOrThrow(response);
}

export async function listDocuments(): Promise<Document[]> {
  const response = await fetch(`${API_URL}/api/documents`);
  const data = await parseOrThrow(response);
  return data.documents;
}

export async function deleteDocument(id: number): Promise<void> {
  const response = await fetch(`${API_URL}/api/documents/${id}`, {
    method: "DELETE",
  });
  await parseOrThrow(response);
}

export async function search(query: string, topK = 5): Promise<SearchResponse> {
  const response = await fetch(`${API_URL}/api/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, top_k: topK }),
  });
  return parseOrThrow(response);
}
