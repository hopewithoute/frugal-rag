from app.extraction.contracts import ExtractorContract
from app.extraction.regex_extractor import RegexExtractor
from app.extraction.pipeline import TermExtractionPipeline
from app.settings import Settings, get_settings

# GLiNER general concept labels
GLINER_LABELS = [
    "concept", "topic", "technology", "tool", "framework",
    "method", "process", "principle", "metric",
    "organization", "person", "location", "event",
    "disease", "treatment", "symptom", "drug",
    "protein", "gene", "virus", "species",
]


def create_term_extractor(settings: Settings | None = None) -> ExtractorContract:
    resolved = settings or get_settings()
    extractors: list[ExtractorContract] = []

    # Always add regex for structured patterns (error codes, versions, etc.)
    extractors.append(RegexExtractor())

    # Add GLiNER for general concept extraction
    try:
        import gliner  # noqa: F401
        from app.extraction.gliner_extractor import GLiNERExtractor
        extractors.append(GLiNERExtractor(model_name=resolved.GLINER_MODEL))
    except Exception:
        pass

    return TermExtractionPipeline(extractors)


def get_gliner_labels() -> list[str]:
    """Return GLiNER labels for general concept extraction."""
    return GLINER_LABELS
