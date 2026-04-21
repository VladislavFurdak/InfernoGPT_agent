"""JSON schemas for all tools available to the LLM."""

WEB_SEARCH_SCHEMA = {
    "name": "web_search",
    "description": "Search the web for relevant sources via SearXNG",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "top_k": {
                "type": "integer",
                "default": 5,
                "description": "Number of results to return",
            },
            "preferred_domains": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Preferred domains to prioritize",
            },
        },
        "required": ["query"],
    },
}

WEB_FETCH_SCHEMA = {
    "name": "web_fetch",
    "description": "Fetch a webpage and return title, URL, date if available, and cleaned text",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL to fetch"},
        },
        "required": ["url"],
    },
}

PYTHON_EXEC_SCHEMA = {
    "name": "python_exec",
    "description": (
        "Run Python code in an isolated sandbox. Use for calculations, data parsing, "
        "deduplication, statistical checks, unit conversions, and validation."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python code to execute"},
            "timeout_seconds": {
                "type": "integer",
                "default": 30,
                "description": "Max execution time in seconds",
            },
        },
        "required": ["code"],
    },
}

EVIDENCE_WRITE_SCHEMA = {
    "name": "evidence_write",
    "description": "Store a normalized evidence item in the evidence store",
    "parameters": {
        "type": "object",
        "properties": {
            "claim": {"type": "string", "description": "The factual claim"},
            "claim_type": {
                "type": "string",
                "enum": ["OBSERVED", "INFERRED", "ESTIMATED", "UNKNOWN"],
                "description": "Classification of the claim",
            },
            "source_type": {
                "type": "string",
                "enum": ["web", "computation", "user_provided", "inference"],
                "description": "Type of evidence source",
            },
            "source_ref": {
                "type": "string",
                "description": "URL or reference to the source",
            },
            "source_title": {"type": "string", "description": "Title of the source"},
            "support_strength": {
                "type": "string",
                "enum": ["strong", "moderate", "weak", "contradictory"],
                "description": "How strongly this evidence supports the claim",
            },
            "notes": {"type": "string", "description": "Additional notes"},
        },
        "required": ["claim", "claim_type", "source_type", "source_ref"],
    },
}

NOTES_WRITE_SCHEMA = {
    "name": "notes_write",
    "description": "Write a note to the research ledger or scratchpad",
    "parameters": {
        "type": "object",
        "properties": {
            "key": {
                "type": "string",
                "description": "Note identifier (e.g. 'hypothesis_1', 'branch_summary')",
            },
            "content": {"type": "string", "description": "Note content"},
        },
        "required": ["key", "content"],
    },
}

NOTES_READ_SCHEMA = {
    "name": "notes_read",
    "description": "Read a note from the research ledger or scratchpad",
    "parameters": {
        "type": "object",
        "properties": {
            "key": {
                "type": "string",
                "description": "Note identifier to read. Use '*' to list all keys.",
            },
        },
        "required": ["key"],
    },
}

PDF_READ_SCHEMA = {
    "name": "pdf_read",
    "description": "Download and extract text from a PDF file. Use when URL ends with .pdf",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL of the PDF file"},
            "max_pages": {
                "type": "integer",
                "default": 50,
                "description": "Maximum number of pages to extract",
            },
        },
        "required": ["url"],
    },
}

DIAGRAM_GEN_SCHEMA = {
    "name": "diagram_gen",
    "description": (
        "Generate a diagram or schematic. Describe WHAT to draw — GPT will create the code, "
        "Kroki will render it. Supports: flowchart, sequenceDiagram, classDiagram, stateDiagram, "
        "erDiagram, gantt, mindmap. Returns saved SVG/PNG file path."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "What the diagram should show (e.g. 'Show the nuclear fission chain reaction process')",
            },
            "elements": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of entities/components/actors to include",
            },
            "relationships": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of connections between elements (e.g. 'Neutron hits Uranium-235 nucleus')",
            },
            "requested_type": {
                "type": "string",
                "description": "Diagram type hint: flowchart, sequenceDiagram, classDiagram, stateDiagram, etc.",
            },
            "context": {
                "type": "string",
                "description": "Background context for the diagram",
            },
        },
        "required": ["goal"],
    },
}

ALL_TOOL_SCHEMAS = {
    "web_search": WEB_SEARCH_SCHEMA,
    "web_fetch": WEB_FETCH_SCHEMA,
    "pdf_read": PDF_READ_SCHEMA,
    "python_exec": PYTHON_EXEC_SCHEMA,
    "evidence_write": EVIDENCE_WRITE_SCHEMA,
    "notes_write": NOTES_WRITE_SCHEMA,
    "notes_read": NOTES_READ_SCHEMA,
    "diagram_gen": DIAGRAM_GEN_SCHEMA,
}
