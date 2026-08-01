import { Container, Stack } from "@mui/material";
import Header from "./components/Header";
import DocumentPanel from "./components/DocumentPanel";
import AskPanel from "./components/AskPanel";

export default function App() {
  return (
    <>
      <Header />
      <Container maxWidth="md" sx={{ py: 4 }}>
        <Stack spacing={3}>
          <DocumentPanel />
          <AskPanel />
        </Stack>
      </Container>
    </>
  );
}
