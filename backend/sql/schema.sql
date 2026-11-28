-- Subtext database schema (v2). Run once in the Supabase SQL editor (docker compose runs it automatically).
-- Upgrading from v1? Run backend/sql/upgrade_v1_to_v2.sql instead.
create extension if not exists vector;

create table if not exists users (
    id bigserial primary key,
    username text unique not null,
    pin_hash text,                     -- salted PBKDF2 hash of the user's PIN
    token_hash text,                   -- SHA-256 of the current login token
    created_at timestamptz default now()
);

create table if not exists conversations (
    id bigserial primary key,
    user_id bigint references users(id) on delete cascade,
    source text,                       -- screenshot, screenshots, text, export
    method text,                       -- extraction method used (vlm / ocr_llm / baseline / parser)
    prompt_version text,
    title text,
    conversation jsonb not null,       -- validated transcript with tones and quality flags
    analytics jsonb,
    created_at timestamptz default now()
);
create index if not exists conversations_user_idx on conversations(user_id, created_at desc);

-- The user's own past messages: the style corpus that RAG retrieves from.
create table if not exists style_messages (
    id bigserial primary key,
    user_id bigint references users(id) on delete cascade,
    text text not null,
    embedding vector(768),
    created_at timestamptz default now()
);
create index if not exists style_messages_embedding_idx on style_messages using hnsw (embedding vector_cosine_ops);
create index if not exists style_messages_user_idx on style_messages(user_id);

create table if not exists replies (
    id bigserial primary key,
    conversation_id bigint references conversations(id) on delete cascade,
    mode text,
    goal text,
    replies jsonb,
    retrieved jsonb,
    created_at timestamptz default now()
);

create table if not exists commitments (
    id bigserial primary key,
    user_id bigint references users(id) on delete cascade,
    conversation_id bigint references conversations(id) on delete cascade,
    message_index integer,
    message_text text,
    kind text,                         -- commitment, conditional, request
    owner text,                        -- me / them: who has to act
    action text,
    due_text text,
    due_date date,
    due_date_assumed boolean default false,
    confidence real,
    status text default 'unconfirmed', -- unconfirmed, confirmed, done, dismissed
    created_at timestamptz default now(),
    updated_at timestamptz default now()
);
create index if not exists commitments_user_idx on commitments(user_id, status);

create table if not exists reminders (
    id bigserial primary key,
    user_id bigint references users(id) on delete cascade,
    commitment_id bigint references commitments(id) on delete cascade,
    remind_at timestamptz not null,
    note text,
    status text default 'pending',     -- pending, sent, cancelled
    sent_at timestamptz,               -- when the app showed it
    created_at timestamptz default now()
);
create index if not exists reminders_due_idx on reminders(status, remind_at);

-- One row per model call: the source of latency and cost numbers.
create table if not exists llm_calls (
    id bigserial primary key,
    request_id text,
    component text,
    model text,
    latency_ms real,
    input_tokens integer,
    output_tokens integer,
    cost_usd double precision,
    ok boolean,
    error text,
    created_at timestamptz default now()
);
