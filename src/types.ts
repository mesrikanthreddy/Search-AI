export interface Document {
  id: number;
  filename: string;
  uploaded_at: string;
  chunk_count: number;
}

export interface SearchResultItem {
  document_id: number;
  filename: string;
  chunk_text: string;
  score: number;
  matched_terms: string[];
}

export interface SearchResponse {
  query: string;
  results: SearchResultItem[];
}
