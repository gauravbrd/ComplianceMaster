"""FDA medical device compliance topic categories."""

FDA_CATEGORIES = {
    "510k": {
        "label": "510(k) Premarket Notification",
        "keywords": ["510(k)", "510k", "premarket notification", "substantial equivalence", "predicate"],
        "color": "#3B82F6",
    },
    "pma_denovo": {
        "label": "PMA / De Novo",
        "keywords": ["pma", "premarket approval", "de novo", "class iii", "novel device"],
        "color": "#8B5CF6",
    },
    "qsr": {
        "label": "Quality System Regulation (21 CFR 820)",
        "keywords": ["qsr", "21 cfr 820", "quality system", "design control", "capa", "dhr"],
        "color": "#10B981",
    },
    "risk_management": {
        "label": "Risk Management (ISO 14971)",
        "keywords": ["iso 14971", "risk management", "hazard", "fmea", "residual risk"],
        "color": "#F59E0B",
    },
    "cybersecurity": {
        "label": "Cybersecurity",
        "keywords": ["cybersecurity", "premarket cybersecurity", "sbom", "vulnerability", "threat model"],
        "color": "#EF4444",
    },
    "samd": {
        "label": "Software as Medical Device (SaMD)",
        "keywords": ["samd", "software as medical device", "iec 62304", "software validation"],
        "color": "#06B6D4",
    },
    "clinical": {
        "label": "Clinical Evidence",
        "keywords": ["clinical trial", "clinical study", "clinical evidence", "ide", "investigational"],
        "color": "#EC4899",
    },
    "labeling": {
        "label": "Labeling & IFU",
        "keywords": ["labeling", "ifu", "instructions for use", "indications for use"],
        "color": "#84CC16",
    },
    "udi": {
        "label": "UDI & Traceability",
        "keywords": ["udi", "unique device identification", "gudid", "traceability"],
        "color": "#6366F1",
    },
    "biocompatibility": {
        "label": "Biocompatibility",
        "keywords": ["biocompatibility", "iso 10993", "biological evaluation"],
        "color": "#14B8A6",
    },
    "sterilization": {
        "label": "Sterilization & Packaging",
        "keywords": ["sterilization", "iso 11135", "iso 11607", "packaging validation"],
        "color": "#A855F7",
    },
    "postmarket": {
        "label": "Postmarket Surveillance",
        "keywords": ["postmarket", "mdr", "medical device reporting", "recall", "vigilance"],
        "color": "#F97316",
    },
    "general": {
        "label": "General / Other",
        "keywords": [],
        "color": "#6B7280",
    },
}


def classify_document(text: str, filename: str = "") -> list[str]:
    """Classify a document into FDA compliance categories based on keyword matching."""
    combined = f"{filename} {text[:8000]}".lower()
    scores: dict[str, int] = {}

    for cat_id, cat in FDA_CATEGORIES.items():
        if cat_id == "general":
            continue
        score = sum(1 for kw in cat["keywords"] if kw in combined)
        if score > 0:
            scores[cat_id] = score

    if not scores:
        return ["general"]

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [cat_id for cat_id, _ in ranked[:3]]
