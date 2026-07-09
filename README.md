# FDA Compliance Hub

A local knowledge base for FDA medical device compliance documents. Upload guidance PDFs, ask regulatory questions with cited answers, and explore a compliance dashboard — all running on your machine.

## Features

- **Document ingestion** — Upload PDF, Word, TXT, and Markdown FDA guidance documents
- **Smart categorization** — Auto-tags documents into areas like 510(k), QSR, cybersecurity, SaMD, etc.
- **RAG Q&A** — Ask compliance questions and get answers grounded in your documents with source citations
- **Compliance dashboard** — Visualize document coverage, identify gaps, and track your regulatory library
- **Cursor integration** — MCP server lets you query your document library directly from Cursor chat

## Quick Start

```bash
cd ~/Projects/fda-compliance-hub

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies (first run downloads ~90MB embedding model)
pip install -r requirements.txt

# Copy environment config
cp .env.example .env

# Launch the web app
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## LLM Options

The app works in two modes:

### 1. Retrieval-only (no LLM needed)
Upload documents and search — returns relevant excerpts with relevance scores.

### 2. Full Q&A (recommended)
Connect an LLM for synthesized answers:

**LM Studio (local, free)** — You have LM Studio installed:
1. Open LM Studio and load a model
2. Start the local server (default port 1234)
3. Set `LLM_PROVIDER=lmstudio` in `.env`

**OpenAI (cloud)**:
1. Add your API key to `.env`: `OPENAI_API_KEY=sk-...`
2. Set `LLM_PROVIDER=openai`

## Cursor Integration

Add this to `~/.cursor/mcp.json` to query your FDA docs from Cursor chat:

```json
{
  "mcpServers": {
    "fda-compliance": {
      "command": "/Users/gauravshah/Projects/fda-compliance-hub/.venv/bin/python3",
      "args": ["/Users/gauravshah/Projects/fda-compliance-hub/mcp_server.py"]
    }
  }
}
```

Then in Cursor you can ask:
- *"Search my FDA docs for premarket cybersecurity requirements"*
- *"What do my documents say about 510(k) substantial equivalence?"*
- *"Show me my compliance dashboard — what areas have gaps?"*

## Supported Compliance Areas

| Area | Examples |
|------|----------|
| 510(k) | Premarket notification, substantial equivalence |
| PMA / De Novo | Class III, novel devices |
| QSR (21 CFR 820) | Design controls, CAPA, DHR |
| Risk Management | ISO 14971, FMEA |
| Cybersecurity | Premarket cyber guidance, SBOM |
| SaMD | IEC 62304, software validation |
| Clinical | IDE, clinical evidence |
| Labeling | IFU, indications for use |
| UDI | GUDID, traceability |
| Biocompatibility | ISO 10993 |
| Sterilization | ISO 11135, packaging |
| Postmarket | MDR, recalls, vigilance |

## Project Structure

```
fda-compliance-hub/
├── app.py              # Streamlit web UI
├── mcp_server.py       # Cursor MCP integration
├── config/settings.py  # Configuration
├── src/
│   ├── ingestion/      # Document parsing & indexing
│   ├── rag/            # Retrieval & Q&A
│   ├── dashboard/      # Analytics
│   └── categories.py   # FDA topic taxonomy
└── data/               # Documents & vector DB (auto-created)
```

## Privacy

All documents and embeddings stay on your machine. Nothing is sent to external services unless you configure an OpenAI API key.
