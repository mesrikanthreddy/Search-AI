import { useEffect, useState } from "react";
import {
  Box,
  Button,
  IconButton,
  List,
  ListItem,
  ListItemText,
  Paper,
  Typography,
} from "@mui/material";
import DeleteIcon from "@mui/icons-material/Delete";
import { deleteDocument, listDocuments, uploadDocument } from "../api";
import type { Document } from "../types";

interface DocumentPanelProps {
  onDocumentsChanged?: () => void;
}

export default function DocumentPanel({ onDocumentsChanged }: DocumentPanelProps) {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const refresh = async () => {
    try {
      setDocuments(await listDocuments());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents");
    }
  };

  useEffect(() => {
    refresh();
  }, []);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    setSelectedFile(event.target.files?.[0] ?? null);
    setMessage("");
    setError("");
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setIsUploading(true);
    setMessage("");
    setError("");
    try {
      const result = await uploadDocument(selectedFile);
      setMessage(`Indexed "${selectedFile.name}" — ${result.chunk_count} chunk(s)`);
      setSelectedFile(null);
      await refresh();
      onDocumentsChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setIsUploading(false);
    }
  };

  const handleDelete = async (id: number) => {
    try {
      await deleteDocument(id);
      await refresh();
      onDocumentsChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  return (
    <Paper elevation={2} sx={{ p: 3 }}>
      <Typography variant="h6" gutterBottom>
        Documents
      </Typography>

      <Box sx={{ display: "flex", gap: 2, alignItems: "center", mb: 2 }}>
        <Button variant="outlined" component="label" disabled={isUploading}>
          Choose File
          <input type="file" accept=".txt,.pdf" hidden onChange={handleFileChange} />
        </Button>
        <Typography variant="body2" color="text.secondary" sx={{ flex: 1 }}>
          {selectedFile ? selectedFile.name : "No file selected"}
        </Typography>
        <Button
          variant="contained"
          onClick={handleUpload}
          disabled={!selectedFile || isUploading}
        >
          {isUploading ? "Uploading…" : "Upload"}
        </Button>
      </Box>

      {message && (
        <Typography color="success.main" variant="body2" sx={{ mb: 1 }}>
          {message}
        </Typography>
      )}
      {error && (
        <Typography color="error" variant="body2" sx={{ mb: 1 }}>
          {error}
        </Typography>
      )}

      {documents.length === 0 ? (
        <Typography variant="body2" color="text.secondary">
          No documents uploaded yet.
        </Typography>
      ) : (
        <List dense>
          {documents.map((doc) => (
            <ListItem
              key={doc.id}
              secondaryAction={
                <IconButton edge="end" aria-label="delete" onClick={() => handleDelete(doc.id)}>
                  <DeleteIcon />
                </IconButton>
              }
            >
              <ListItemText
                primary={doc.filename}
                secondary={`${doc.chunk_count} chunk(s) — uploaded ${new Date(doc.uploaded_at).toLocaleString()}`}
              />
            </ListItem>
          ))}
        </List>
      )}
    </Paper>
  );
}
