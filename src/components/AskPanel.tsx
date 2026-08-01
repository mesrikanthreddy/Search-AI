import { useState, type ReactNode } from "react";
import {
  Box,
  Button,
  Chip,
  LinearProgress,
  Paper,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { search } from "../api";
import type { SearchResultItem } from "../types";

function highlight(text: string, terms: string[]): ReactNode {
  if (terms.length === 0) return text;
  const pattern = new RegExp(`(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
  const parts = text.split(pattern);
  return parts.map((part, i) =>
    terms.some((t) => t.toLowerCase() === part.toLowerCase()) ? (
      <mark key={i}>{part}</mark>
    ) : (
      <span key={i}>{part}</span>
    ),
  );
}

export default function AskPanel() {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchResultItem[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSearch = async () => {
    if (!query.trim()) return;
    setLoading(true);
    setError("");
    setResults(null);
    try {
      const response = await search(query.trim());
      setResults(response.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Paper elevation={2} sx={{ p: 3 }}>
      <Typography variant="h6" gutterBottom>
        Search
      </Typography>

      <Box sx={{ display: "flex", gap: 2, mb: 2 }}>
        <TextField
          fullWidth
          label="Search your documents"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleSearch()}
          disabled={loading}
        />
        <Button variant="contained" onClick={handleSearch} disabled={loading || !query.trim()}>
          Search
        </Button>
      </Box>

      {loading && <LinearProgress sx={{ mb: 2 }} />}

      {error && (
        <Typography color="error" sx={{ mb: 2 }}>
          {error}
        </Typography>
      )}

      {results !== null && results.length === 0 && !error && (
        <Typography color="text.secondary">No matching passages found.</Typography>
      )}

      {results && results.length > 0 && (
        <Stack spacing={2}>
          {results.map((r, i) => (
            <Paper key={`${r.document_id}-${i}`} variant="outlined" sx={{ p: 2 }}>
              <Box sx={{ display: "flex", justifyContent: "space-between", mb: 1 }}>
                <Typography variant="subtitle2">{r.filename}</Typography>
                <Chip size="small" label={`score ${(r.score * 100).toFixed(1)}%`} />
              </Box>
              <Typography variant="body2" sx={{ whiteSpace: "pre-wrap" }}>
                {highlight(r.chunk_text, r.matched_terms)}
              </Typography>
            </Paper>
          ))}
        </Stack>
      )}
    </Paper>
  );
}
