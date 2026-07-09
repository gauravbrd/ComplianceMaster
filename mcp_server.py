#!/usr/bin/env python3
"""MCP server for FDA Compliance Hub — integrates with Cursor."""

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool
except ImportError as exc:
    raise SystemExit(
        "MCP support requires the optional 'mcp' package. Install it with Python 3.10+ using: pip install 'mcp>=1.0.0'"
    ) from exc

from src.categories import FDA_CATEGORIES
from src.dashboard.analytics import get_library_stats, get_coverage_matrix
from src.ingestion.indexer import get_document, list_documents
from src.rag.chat import ask_question
from src.rag.retriever import search_documents

server = Server("fda-compliance-hub")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="search_fda_documents",
            description=(
                "Semantic search across the user's uploaded FDA medical device "
                "compliance and guidance documents. Returns relevant excerpts with "
                "source filenames and relevance scores."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query about FDA compliance topics",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 6)",
                        "default": 6,
                    },
                    "category": {
                        "type": "string",
                        "description": (
                            "Optional category filter: 510k, pma_denovo, qsr, "
                            "risk_management, cybersecurity, samd, clinical, labeling, "
                            "udi, biocompatibility, sterilization, postmarket"
                        ),
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="ask_fda_compliance",
            description=(
                "Ask a compliance question and get an answer synthesized from "
                "the user's uploaded FDA documents, with source citations."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "FDA compliance question to answer",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional compliance area filter",
                    },
                },
                "required": ["question"],
            },
        ),
        Tool(
            name="list_fda_documents",
            description="List all uploaded FDA documents in the knowledge base with metadata.",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="get_fda_dashboard",
            description=(
                "Get dashboard summary: document counts, category coverage, "
                "compliance gaps, and library statistics."
            ),
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="get_fda_document",
            description="Get metadata for a specific document by its ID.",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "Document ID",
                    },
                },
                "required": ["doc_id"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    try:
        if name == "search_fda_documents":
            hits = search_documents(
                arguments["query"],
                top_k=arguments.get("top_k", 6),
                category_filter=arguments.get("category"),
            )
            return [TextContent(type="text", text=json.dumps(hits, indent=2))]

        if name == "ask_fda_compliance":
            result = ask_question(
                arguments["question"],
                category_filter=arguments.get("category"),
            )
            output = {
                "answer": result["answer"],
                "sources": [
                    {
                        "filename": s["filename"],
                        "relevance": s["relevance_score"],
                        "excerpt": s["content"][:600],
                    }
                    for s in result["sources"]
                ],
                "mode": result["mode"],
            }
            return [TextContent(type="text", text=json.dumps(output, indent=2))]

        if name == "list_fda_documents":
            docs = list_documents()
            summary = [
                {
                    "doc_id": d["doc_id"],
                    "filename": d["filename"],
                    "categories": [
                        FDA_CATEGORIES.get(c, {}).get("label", c)
                        for c in d.get("categories", [])
                    ],
                    "chunks": d.get("chunk_count", 0),
                    "words": d.get("word_count", 0),
                }
                for d in docs
            ]
            return [TextContent(type="text", text=json.dumps(summary, indent=2))]

        if name == "get_fda_dashboard":
            stats = get_library_stats()
            matrix = get_coverage_matrix()
            gaps = matrix[matrix["Status"] == "Gap"]["Area"].tolist() if not matrix.empty else []
            dashboard = {
                "total_documents": stats["total_documents"],
                "total_chunks": stats["total_chunks"],
                "total_words": stats["total_words"],
                "category_coverage_pct": round(
                    stats["category_coverage"] / stats["total_category_types"] * 100
                ) if stats["total_category_types"] else 0,
                "categories": {
                    FDA_CATEGORIES.get(k, {}).get("label", k): v
                    for k, v in stats["categories"].items()
                },
                "coverage_gaps": gaps,
                "recent_uploads": [
                    d["filename"] for d in stats.get("recent_uploads", [])
                ],
            }
            return [TextContent(type="text", text=json.dumps(dashboard, indent=2))]

        if name == "get_fda_document":
            doc = get_document(arguments["doc_id"])
            if not doc:
                return [TextContent(type="text", text=f"Document {arguments['doc_id']} not found.")]
            return [TextContent(type="text", text=json.dumps(doc, indent=2))]

        return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        return [TextContent(type="text", text=f"Error: {e}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
