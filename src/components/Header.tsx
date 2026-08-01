import { AppBar, Toolbar, Typography, Box } from "@mui/material";

export default function Header() {
  return (
    <AppBar position="static" color="default">
      <Toolbar>
        <img src="/your-logo.png" alt="Logo" style={{ height: 40, marginRight: 16 }} />
        <Box>
          <Typography variant="h6">IDP — Intelligent Document Processing</Typography>
          <Typography variant="caption" color="text.secondary">
            Algorithmic search — TF-IDF &amp; cosine similarity, no external AI service
          </Typography>
        </Box>
      </Toolbar>
    </AppBar>
  );
}
