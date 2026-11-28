"""Storage. Postgres + pgvector (Supabase) when DATABASE_URL is set; otherwise an in-memory store so the app
still runs on a laptop with no database (everything is lost on restart).

Both stores offer the same methods. Every method that reads or changes user data takes the user's id, so one
user can never reach another user's records.
"""
import hashlib
import hmac
import json
import math
import secrets
import threading
from datetime import datetime, timedelta, timezone
from statistics import median

from . import config


def _vec(v):
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def _now():
    return datetime.now(timezone.utc)


def hash_pin(pin: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(8)
    h = hashlib.pbkdf2_hmac("sha256", pin.encode(), salt.encode(), 120_000).hex()
    return f"{salt}${h}"


def check_pin(pin: str, stored: str | None) -> bool:
    if not stored or "$" not in stored:
        return False
    salt = stored.split("$", 1)[0]
    return hmac.compare_digest(hash_pin(pin, salt), stored)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1)] if xs else None


def summarise_calls(rows):
    by = {}
    for r in rows:
        by.setdefault(r["component"], []).append(r)
    out = {}
    for comp, rs in by.items():
        lat = [r["latency_ms"] for r in rs if r["ok"]]
        out[comp] = {"calls": len(rs), "failures": sum(not r["ok"] for r in rs),
                     "median_ms": round(median(lat)) if lat else None,
                     "p95_ms": round(_p95(lat)) if lat else None,
                     "avg_cost_usd": round(sum(r["cost_usd"] or 0 for r in rs) / len(rs), 6)}
    return out


class AuthError(Exception):
    pass


COMMITMENT_FIELDS = ["id", "user_id", "conversation_id", "message_index", "message_text", "kind", "owner", "action",
                     "due_text", "due_date", "due_date_assumed", "confidence", "status", "created_at", "updated_at"]
EDITABLE = {"action", "due_date", "status", "owner", "kind"}
STATUSES = {"unconfirmed", "confirmed", "done", "dismissed"}


class PostgresDB:
    def __init__(self, url):
        import psycopg

        self._psycopg = psycopg
        self.url = url

    def _conn(self):
        # prepare_threshold=None: needed for Supabase's transaction pooler (port 6543).
        return self._psycopg.connect(self.url, autocommit=True, prepare_threshold=None)

    def _one(self, sql, args=()):
        with self._conn() as c, c.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchone() if cur.description else None

    def _all(self, sql, args=()):
        with self._conn() as c, c.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchall()

    # --- accounts -------------------------------------------------------------
    def login(self, username, pin):
        row = self._one("select id, pin_hash from users where username=%s", (username,))
        token = secrets.token_urlsafe(24)
        if row is None:
            uid = self._one("insert into users(username, pin_hash, token_hash) values (%s,%s,%s) returning id",
                            (username, hash_pin(pin), hash_token(token)))[0]
            return uid, token, True
        uid, ph = row
        if ph is None:  # account created by v1 without a PIN: claim it now
            self._one("update users set pin_hash=%s where id=%s", (hash_pin(pin), uid))
        elif not check_pin(pin, ph):
            raise AuthError("Wrong PIN for this username.")
        self._one("update users set token_hash=%s where id=%s", (hash_token(token), uid))
        return uid, token, False

    def user_by_token(self, token):
        row = self._one("select id, username from users where token_hash=%s", (hash_token(token),))
        return {"id": row[0], "username": row[1]} if row else None

    def user_info(self, uid):
        return {"username": self._one("select username from users where id=%s", (uid,))[0]}

    # --- conversations ---------------------------------------------------------
    def save_conversation(self, uid, source, method, prompt_version, conv, analytics, title=None):
        return self._one("insert into conversations(user_id, source, method, prompt_version, title, conversation, "
                         "analytics) values (%s,%s,%s,%s,%s,%s,%s) returning id",
                         (uid, source, method, prompt_version, title, json.dumps(conv), json.dumps(analytics)))[0]

    def update_conversation(self, uid, cid, conv, analytics):
        self._one("update conversations set conversation=%s, analytics=%s where id=%s and user_id=%s",
                  (json.dumps(conv), json.dumps(analytics), cid, uid))

    def get_conversation(self, uid, cid):
        r = self._one("select id, method, source, title, conversation, analytics, created_at from conversations "
                      "where id=%s and user_id=%s", (cid, uid))
        if not r:
            return None
        return {"id": r[0], "user_id": uid, "method": r[1], "source": r[2], "title": r[3], "conversation": r[4],
                "analytics": r[5], "created_at": r[6].isoformat()}

    def list_conversations(self, uid, limit=50):
        rows = self._all("select id, source, method, title, created_at, jsonb_array_length(conversation->'messages') "
                         "from conversations where user_id=%s order by created_at desc limit %s", (uid, limit))
        return [{"id": a, "source": b, "method": c, "title": d, "created_at": e.isoformat(), "messages": f}
                for a, b, c, d, e, f in rows]

    def delete_conversation(self, uid, cid):
        self._one("delete from conversations where id=%s and user_id=%s", (cid, uid))

    # --- style corpus -------------------------------------------------------------
    def add_style(self, uid, texts, embs):
        with self._conn() as c, c.cursor() as cur:
            cur.executemany("insert into style_messages(user_id, text, embedding) values (%s, %s, %s::vector)",
                            [(uid, t, _vec(e)) for t, e in zip(texts, embs)])

    def count_style(self, uid):
        return self._one("select count(*) from style_messages where user_id=%s", (uid,))[0]

    def style_texts(self, uid, limit=2000):
        return [r[0] for r in self._all("select text from style_messages where user_id=%s order by id desc limit %s",
                                        (uid, limit))]

    def search(self, uid, emb, k=5):
        return [r[0] for r in self._all("select text from style_messages where user_id=%s "
                                        "order by embedding <=> %s::vector limit %s", (uid, _vec(emb), k))]

    def clear_style(self, uid):
        self._one("delete from style_messages where user_id=%s", (uid,))

    # --- replies -------------------------------------------------------------------
    def save_replies(self, cid, mode, goal, replies, retrieved):
        return self._one("insert into replies(conversation_id, mode, goal, replies, retrieved) values (%s,%s,%s,%s,%s) "
                         "returning id", (cid, mode, goal, json.dumps(replies), json.dumps(retrieved)))[0]

    def list_replies(self, uid, cid):
        rows = self._all("select r.id, r.mode, r.goal, r.replies, r.created_at from replies r join conversations c "
                         "on c.id=r.conversation_id where c.id=%s and c.user_id=%s order by r.id desc", (cid, uid))
        return [{"id": a, "mode": b, "goal": g, "replies": c, "created_at": d.isoformat()} for a, b, g, c, d in rows]

    # --- commitments -----------------------------------------------------------------
    def replace_commitments(self, uid, cid, items):
        self._one("delete from commitments where conversation_id=%s and user_id=%s and status='unconfirmed'", (cid, uid))
        with self._conn() as c, c.cursor() as cur:
            cur.executemany(
                "insert into commitments(user_id, conversation_id, message_index, message_text, kind, owner, action, "
                "due_text, due_date, due_date_assumed, confidence, status) values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                [(uid, cid, i["message_index"], i["message_text"], i["kind"], i["owner"], i["action"], i["due_text"],
                  i["due_date"], i["due_date_assumed"], i["confidence"], "unconfirmed") for i in items])

    def list_commitments(self, uid, cid=None, statuses=None):
        sql = f"select {', '.join(COMMITMENT_FIELDS)} from commitments where user_id=%s"
        args = [uid]
        if cid is not None:
            sql += " and conversation_id=%s"
            args.append(cid)
        if statuses:
            sql += " and status = any(%s)"
            args.append(list(statuses))
        rows = self._all(sql + " order by due_date nulls last, id", tuple(args))
        return [self._c(r) for r in rows]

    def _c(self, r):
        d = dict(zip(COMMITMENT_FIELDS, r))
        for k in ("due_date", "created_at", "updated_at"):
            if d[k] is not None:
                d[k] = d[k].isoformat()
        return d

    def update_commitment(self, uid, item_id, fields):
        fields = {k: v for k, v in fields.items() if k in EDITABLE}
        if "status" in fields and fields["status"] not in STATUSES:
            raise ValueError("bad status")
        if not fields:
            return self.get_commitment(uid, item_id)
        sets = ", ".join(f"{k}=%s" for k in fields) + ", updated_at=now()"
        self._one(f"update commitments set {sets} where id=%s and user_id=%s", (*fields.values(), item_id, uid))
        if fields.get("status") in ("done", "dismissed"):
            self._one("update reminders set status='cancelled' where commitment_id=%s and status='pending'", (item_id,))
        return self.get_commitment(uid, item_id)

    def get_commitment(self, uid, item_id):
        r = self._one(f"select {', '.join(COMMITMENT_FIELDS)} from commitments where id=%s and user_id=%s", (item_id, uid))
        return self._c(r) if r else None

    # --- reminders ---------------------------------------------------------------------
    def add_reminder(self, uid, item_id, remind_at, note):
        return self._one("insert into reminders(user_id, commitment_id, remind_at, note) values (%s,%s,%s,%s) returning id",
                         (uid, item_id, remind_at, note))[0]

    def list_reminders(self, uid):
        rows = self._all("select r.id, r.commitment_id, r.remind_at, r.note, r.status, c.action from reminders r "
                         "join commitments c on c.id=r.commitment_id where r.user_id=%s order by r.remind_at", (uid,))
        return [{"id": a, "commitment_id": b, "remind_at": c.isoformat(), "note": d, "status": e, "action": f}
                for a, b, c, d, e, f in rows]

    def cancel_reminder(self, uid, rid):
        self._one("update reminders set status='cancelled' where id=%s and user_id=%s", (rid, uid))

    def due_reminders(self, uid):
        rows = self._all("select r.id, r.commitment_id, r.remind_at, c.action, c.message_text, r.note from reminders r "
                         "join commitments c on c.id=r.commitment_id where r.user_id=%s and r.status='pending' "
                         "and r.remind_at <= now() and c.status not in ('done','dismissed') order by r.remind_at", (uid,))
        return [{"id": a, "commitment_id": b, "remind_at": c.isoformat(), "action": d, "message_text": e, "note": f}
                for a, b, c, d, e, f in rows]

    def mark_shown(self, uid, rid):
        self._one("update reminders set status='sent', sent_at=now() where id=%s and user_id=%s", (rid, uid))

    # --- privacy -------------------------------------------------------------------------
    def delete_all(self, uid, keep_account=True):
        for t in ("reminders", "commitments", "style_messages", "conversations"):
            self._one(f"delete from {t} where user_id=%s", (uid,))
        if not keep_account:
            self._one("delete from users where id=%s", (uid,))

    def purge_older_than(self, days):
        self._one("delete from conversations where created_at < now() - (%s || ' days')::interval", (str(days),))

    # --- call log ---------------------------------------------------------------------------
    def log_calls(self, request_id, calls):
        if not calls:
            return
        with self._conn() as c, c.cursor() as cur:
            cur.executemany("insert into llm_calls(request_id, component, model, latency_ms, input_tokens, "
                            "output_tokens, cost_usd, ok, error) values (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                            [(request_id, x["component"], x["model"], x["latency_ms"], x["input_tokens"],
                              x["output_tokens"], x["cost_usd"], x["ok"], x["error"]) for x in calls])

    def call_stats(self):
        rows = self._all("select component, latency_ms, cost_usd, ok from llm_calls")
        return summarise_calls([{"component": a, "latency_ms": b, "cost_usd": c, "ok": d} for a, b, c, d in rows])


class MemoryDB:
    """Same interface, kept in Python dictionaries."""

    def __init__(self):
        self.lock = threading.RLock()
        self.users, self.convs, self.style, self.replies, self.items, self.rems, self.calls = {}, {}, [], [], {}, {}, []
        self._ids = {}

    def _id(self, kind):
        self._ids[kind] = self._ids.get(kind, 0) + 1
        return self._ids[kind]

    def login(self, username, pin):
        with self.lock:
            token = secrets.token_urlsafe(24)
            u = next((u for u in self.users.values() if u["username"] == username), None)
            if u is None:
                uid = self._id("user")
                self.users[uid] = {"id": uid, "username": username, "pin_hash": hash_pin(pin),
                                   "token_hash": hash_token(token)}
                return uid, token, True
            if not check_pin(pin, u["pin_hash"]):
                raise AuthError("Wrong PIN for this username.")
            u["token_hash"] = hash_token(token)
            return u["id"], token, False

    def user_by_token(self, token):
        h = hash_token(token)
        u = next((u for u in self.users.values() if u["token_hash"] == h), None)
        return {"id": u["id"], "username": u["username"]} if u else None

    def user_info(self, uid):
        return {"username": self.users[uid]["username"]}

    def save_conversation(self, uid, source, method, prompt_version, conv, analytics, title=None):
        with self.lock:
            cid = self._id("conv")
            self.convs[cid] = {"id": cid, "user_id": uid, "method": method, "source": source, "title": title,
                               "conversation": conv, "analytics": analytics, "created_at": _now().isoformat()}
            return cid

    def update_conversation(self, uid, cid, conv, analytics):
        c = self.get_conversation(uid, cid)
        if c:
            c.update(conversation=conv, analytics=analytics)

    def get_conversation(self, uid, cid):
        c = self.convs.get(cid)
        return c if c and c["user_id"] == uid else None

    def list_conversations(self, uid, limit=50):
        rows = [c for c in self.convs.values() if c["user_id"] == uid]
        rows.sort(key=lambda c: c["created_at"], reverse=True)
        return [{"id": c["id"], "source": c["source"], "method": c["method"], "title": c["title"],
                 "created_at": c["created_at"], "messages": len(c["conversation"]["messages"])} for c in rows[:limit]]

    def delete_conversation(self, uid, cid):
        if self.get_conversation(uid, cid):
            del self.convs[cid]
            self.replies = [r for r in self.replies if r["cid"] != cid]
            for iid in [i for i, it in self.items.items() if it["conversation_id"] == cid]:
                self._drop_item(iid)

    def _drop_item(self, iid):
        self.items.pop(iid, None)
        for rid in [r for r, x in self.rems.items() if x["commitment_id"] == iid]:
            del self.rems[rid]

    def add_style(self, uid, texts, embs):
        self.style += [(uid, t, e) for t, e in zip(texts, embs)]

    def count_style(self, uid):
        return sum(1 for u, _, _ in self.style if u == uid)

    def style_texts(self, uid, limit=2000):
        return [t for u, t, _ in self.style if u == uid][-limit:]

    def search(self, uid, emb, k=5):
        return InMemoryStore([(t, e) for u, t, e in self.style if u == uid]).search(None, emb, k)

    def clear_style(self, uid):
        self.style = [x for x in self.style if x[0] != uid]

    def save_replies(self, cid, mode, goal, replies, retrieved):
        self.replies.append({"id": len(self.replies) + 1, "cid": cid, "mode": mode, "goal": goal, "replies": replies,
                             "retrieved": retrieved, "created_at": _now().isoformat()})
        return len(self.replies)

    def list_replies(self, uid, cid):
        if not self.get_conversation(uid, cid):
            return []
        return [{k: r[k] for k in ("id", "mode", "goal", "replies", "created_at")}
                for r in reversed(self.replies) if r["cid"] == cid]

    def replace_commitments(self, uid, cid, items):
        for iid in [i for i, it in self.items.items()
                    if it["conversation_id"] == cid and it["user_id"] == uid and it["status"] == "unconfirmed"]:
            self._drop_item(iid)
        for it in items:
            iid = self._id("item")
            self.items[iid] = {**{k: None for k in COMMITMENT_FIELDS}, **it, "id": iid, "user_id": uid,
                               "conversation_id": cid, "status": "unconfirmed", "created_at": _now().isoformat(),
                               "updated_at": _now().isoformat()}

    def list_commitments(self, uid, cid=None, statuses=None):
        rows = [dict(it) for it in self.items.values() if it["user_id"] == uid
                and (cid is None or it["conversation_id"] == cid) and (not statuses or it["status"] in statuses)]
        rows.sort(key=lambda r: (r["due_date"] is None, r["due_date"] or "", r["id"]))
        return [{k: r.get(k) for k in COMMITMENT_FIELDS} for r in rows]

    def update_commitment(self, uid, item_id, fields):
        it = self.items.get(item_id)
        if not it or it["user_id"] != uid:
            return None
        fields = {k: v for k, v in fields.items() if k in EDITABLE}
        if "status" in fields and fields["status"] not in STATUSES:
            raise ValueError("bad status")
        it.update(fields, updated_at=_now().isoformat())
        if fields.get("status") in ("done", "dismissed"):
            for r in self.rems.values():
                if r["commitment_id"] == item_id and r["status"] == "pending":
                    r["status"] = "cancelled"
        return {k: it.get(k) for k in COMMITMENT_FIELDS}

    def get_commitment(self, uid, item_id):
        it = self.items.get(item_id)
        return {k: it.get(k) for k in COMMITMENT_FIELDS} if it and it["user_id"] == uid else None

    def add_reminder(self, uid, item_id, remind_at, note):
        rid = self._id("rem")
        self.rems[rid] = {"id": rid, "user_id": uid, "commitment_id": item_id, "remind_at": remind_at, "note": note,
                          "status": "pending"}
        return rid

    def list_reminders(self, uid):
        out = []
        for r in sorted(self.rems.values(), key=lambda r: r["remind_at"]):
            if r["user_id"] == uid:
                out.append({**{k: r[k] for k in ("id", "commitment_id", "note", "status")},
                            "remind_at": r["remind_at"].isoformat(),
                            "action": self.items.get(r["commitment_id"], {}).get("action")})
        return out

    def cancel_reminder(self, uid, rid):
        r = self.rems.get(rid)
        if r and r["user_id"] == uid:
            r["status"] = "cancelled"

    def due_reminders(self, uid):
        out = []
        for r in sorted(self.rems.values(), key=lambda r: r["remind_at"]):
            it = self.items.get(r["commitment_id"], {})
            if (r["user_id"] == uid and r["status"] == "pending" and r["remind_at"] <= _now()
                    and it.get("status") not in ("done", "dismissed")):
                out.append({"id": r["id"], "commitment_id": r["commitment_id"], "remind_at": r["remind_at"].isoformat(),
                            "action": it.get("action"), "message_text": it.get("message_text"), "note": r["note"]})
        return out

    def mark_shown(self, uid, rid):
        r = self.rems.get(rid)
        if r and r["user_id"] == uid:
            r["status"] = "sent"

    def delete_all(self, uid, keep_account=True):
        for cid in [c for c, v in self.convs.items() if v["user_id"] == uid]:
            self.delete_conversation(uid, cid)
        self.clear_style(uid)
        if not keep_account:
            self.users.pop(uid, None)

    def purge_older_than(self, days):
        cutoff = (_now() - timedelta(days=days)).isoformat()
        for cid in [c for c, v in self.convs.items() if v["created_at"] < cutoff]:
            self.delete_conversation(self.convs[cid]["user_id"], cid)

    def log_calls(self, request_id, calls):
        self.calls += calls

    def call_stats(self):
        return summarise_calls(self.calls)


class InMemoryStore:
    """Cosine-similarity search over (text, embedding) pairs. Also used by the evaluation scripts."""

    def __init__(self, items):
        self.items = list(items)

    def search(self, _user, emb, k=5):
        def cos(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(y * y for y in b)) or 1.0
            return dot / (na * nb)

        ranked = sorted(self.items, key=lambda te: cos(te[1], emb), reverse=True)
        return [t for t, _ in ranked[:k]]


_db = None


def get_db():
    global _db
    if _db is None:
        _db = PostgresDB(config.DATABASE_URL) if config.DATABASE_URL else MemoryDB()
    return _db
