-- Run once in the Supabase SQL editor if you created the database with the v1 schema.
alter table users add column if not exists pin_hash text;
alter table users add column if not exists token_hash text;
-- Telegram was removed: these v1 columns are no longer used.
alter table users drop column if exists telegram_chat_id;
alter table conversations add column if not exists title text;
alter table replies add column if not exists goal text;
-- New tables (safe to run again):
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
    sent_at timestamptz,
    created_at timestamptz default now()
);
create index if not exists reminders_due_idx on reminders(status, remind_at);
