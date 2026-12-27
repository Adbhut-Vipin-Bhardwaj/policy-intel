"""Project configuration constants."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_PIB_DIR = DATA_DIR / "raw" / "pib"
DB_PATH = DATA_DIR / "policy_intel.db"

PIB_MOD_ID = "6"  # Press Releases module
PIB_LANG = "1"  # 1 = English, 2 = Hindi
PIB_REGID = "3"  # National Region
PIB_REG = "48"  # National Region
PIB_BASE_URL = "https://www.pib.gov.in"
PIB_RSS_URL = (
    f"{PIB_BASE_URL}/RssMain.aspx"
    f"?ModId={PIB_MOD_ID}&Lang={PIB_LANG}&Regid={PIB_REGID}&reg={PIB_REG}"
)
PIB_ARCHIVE_URL = f"{PIB_BASE_URL}/allRel.aspx?reg={PIB_REG}&lang={PIB_LANG}"
PIB_RELEASE_URL_TEMPLATE = (
    "https://pib.gov.in/PressReleaseIframePage.aspx?PRID={prid}&Lang={lang}"
)
REQUEST_TIMEOUT_SECONDS = 20.0
MAX_RETRIES = 2
RETRY_BASE_DELAY_SECONDS = 1.0
USER_AGENT = "policy-intel/0.1 (+local-research)"
FETCH_DELAY_SECONDS = 0.5 # Polite pause between consecutive release fetches
# When True, re-fetch HTML for already-stored PRIDs to check for upstream HTML edits
# When True, this can increase load on pib servers, so it is False by default
REFETCH_STORED_RELEASES = False

# Embedding & indexing configuration (changing model/dim requires rebuilding chunks_vec)
EMBEDDING_MODEL = "opensearch-project/opensearch-neural-embed-v1"
EMBEDDING_DIM = 2048
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "8"))  # chunks per GPU forward pass
EMBED_MAX_BATCH_TOKENS = int(os.getenv("EMBED_MAX_BATCH_TOKENS", "3000"))  # padded token cap per batch
INDEX_CHECKPOINT_DOCS = int(os.getenv("INDEX_CHECKPOINT_DOCS", "16"))  # docs grouped per commit window

# Search defaults (mode: "bm25", "vector", or "hybrid")
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid")
DEFAULT_TOP_K = 5
SEARCH_CANDIDATE_POOL = 20
RRF_K = 60

# LLM defaults (OpenAI-compatible API: OpenRouter, llama.cpp server, Ollama, etc.)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "google/gemma-4-26b-a4b-it")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL", "https://openrouter.ai/api/v1")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "google/gemma-4-31b-it")
JUDGE_TEMPERATURE = float(os.getenv("JUDGE_TEMPERATURE", "0.0"))
JUDGE_API_KEY = os.getenv("JUDGE_API_KEY", "")

LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60.0"))
AGENT_MAX_STEPS = 5
