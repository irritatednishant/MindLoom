import logfire

from src.config.config import settings
from src.retrieval.embeddings import embed_query
from supabase import Client, create_client

_supabase_client: Client | None = None


def get_supabase() -> Client:
    """Return (and lazily create) the shared Supabase client."""
    global _supabase_client
    if _supabase_client is None:
        if not settings.SUPABASE_URL or not settings.SUPABASE_KEY:
            raise OSError(
                "SUPABASE_URL and SUPABASE_KEY must be set in your .env file."
            )
        _supabase_client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
    return _supabase_client


def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Performs semantic similarity search in Supabase (pgvector) via match_documents RPC.
    """
    try:
        query_vector = embed_query(query)
        response = (
            get_supabase()
            .rpc(
                "match_documents",
                {
                    "query_embedding": query_vector,
                    "match_count": limit,
                },
            )
            .execute()
        )

        return [
            {
                "content": row.get("content", ""),
                "source": row.get("source", "Unknown"),
                "score": row.get("score", 0.0),
            }
            for row in (response.data or [])
        ]
    except Exception as e:
        logfire.error(f"❌ Supabase Search Failed: {e}")
        return []
