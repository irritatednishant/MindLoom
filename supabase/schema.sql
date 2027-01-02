-- Run this in your Supabase project's SQL Editor before running ingestion.

-- 1. Enable pgvector extension
create extension if not exists vector;

-- 2. Documents table
-- Uses 768 dimensions so both normalized Gemini embeddings (output_dimensionality=768)
-- and the local all-mpnet-base-v2 fallback (768-dim) share the same schema.
create table if not exists public.documents (
    id uuid primary key default gen_random_uuid(),
    content text not null,
    source text not null,
    source_type text not null,
    metadata jsonb not null default '{}'::jsonb,
    embedding vector(768) not null
);

-- 3. Cosine similarity HNSW index
create index if not exists documents_embedding_hnsw_idx
    on public.documents
    using hnsw (embedding vector_cosine_ops);

create index if not exists documents_source_type_idx
    on public.documents (source_type);

-- 4. Similarity search RPC called by src/retrieval/supabase_service.py
create or replace function public.match_documents (
    query_embedding vector(768),
    match_count int default 15,
    filter_source_type text default null
)
returns table (
    id uuid,
    content text,
    source text,
    source_type text,
    metadata jsonb,
    score float
)
language sql
stable
as $$
    select
        d.id,
        d.content,
        d.source,
        d.source_type,
        d.metadata,
        1 - (d.embedding <=> query_embedding) as score
    from public.documents d
    where filter_source_type is null or d.source_type = filter_source_type
    order by d.embedding <=> query_embedding
    limit match_count;
$$;

-- 5. Lock down public access with RLS and grant server-side privileges to service_role
alter table public.documents enable row level security;

grant usage on schema public to service_role;
grant select, insert, update, delete on table public.documents to service_role;
grant execute on function public.match_documents(vector(768), int, text) to service_role;
