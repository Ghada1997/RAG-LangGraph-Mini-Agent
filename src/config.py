MODEL_NAME = "gpt-4o-mini"
TEMPERATURE = 0.0

TOP_K = 2

# FAISS similarity_search_with_score typically returns a distance (lower is better).
RETRIEVAL_DISTANCE_THRESHOLD = 0.6

# We allow only one rewrite+retry to keep behavior controlled.
MAX_RETRIES = 1