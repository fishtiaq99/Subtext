"""FastAPI backend. Run locally from backend/:  uvicorn app.main:app --reload --port 8000

Every /api route except /api/auth/login needs the header  Authorization: Bearer <token>  from the login.
"""
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import config, pipeline, style, textinput
from .db import AuthError, get_db
from .replies import GOALS, MODES

app = FastAPI(title="Subtext API", version="0.2")
app.add_middleware(CORSMiddleware, allow_origins=config.ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])
MAX_BYTES = 8 * 1024 * 1024


@app.on_event("startup")
def _startup():
    try:
        pipeline.purge_old()
    except Exception:
        pass


def current_user(authorization: str = Header(default="")) -> dict:
    token = authorization.removeprefix("Bearer ").strip()
    user = get_db().user_by_token(token) if token else None
    if not user:
        raise HTTPException(401, "Please log in again.")
    return user


@app.get("/health")
def health():
    return {"ok": True, "model": config.GEMINI_MODEL, "database": "postgres" if config.DATABASE_URL else "memory",
            "reply_mode": config.REPLY_MODE}


# --- accounts -----------------------------------------------------------------
class Login(BaseModel):
    username: str
    pin: str


@app.post("/api/auth/login")
def login(body: Login):
    username = body.username.strip().lower()
    if not username or len(body.pin) < 4:
        raise HTTPException(400, "Enter a username and a PIN of at least 4 characters.")
    try:
        uid, token, created = get_db().login(username, body.pin)
    except AuthError as e:
        raise HTTPException(401, str(e))
    return {"token": token, "username": username, "created": created}


@app.get("/api/me")
def me(user=Depends(current_user)):
    db = get_db()
    return {**db.user_info(user["id"]), "style_messages": db.count_style(user["id"])}


# --- analysis -------------------------------------------------------------------
@app.post("/api/analyze")
async def analyze(files: list[UploadFile] = File(...), method: str = Form("vlm"), blur: bool = Form(True),
                  user=Depends(current_user)):
    """One or more screenshots of the same chat, uploaded oldest first."""
    if method not in ("vlm", "ocr_llm", "baseline"):
        raise HTTPException(400, "method must be vlm, ocr_llm or baseline")
    if not 1 <= len(files) <= 10:
        raise HTTPException(400, "Upload between 1 and 10 screenshots.")
    images = []
    for f in files:
        data = await f.read()
        if not data or len(data) > MAX_BYTES:
            raise HTTPException(400, f"{f.filename}: upload images under 8 MB.")
        images.append(data)
    try:
        return pipeline.analyze_images(images, user["id"], method=method, blur=blur)
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")


class TextInput(BaseModel):
    text: str
    me_name: str | None = None


@app.post("/api/text/speakers")
def speakers(body: TextInput, user=Depends(current_user)):
    return {"speakers": textinput.speakers(body.text)}


@app.post("/api/analyze-text")
def analyze_text(body: TextInput, user=Depends(current_user)):
    if len(body.text) > 2_000_000:
        raise HTTPException(400, "Text is too long.")
    try:
        return pipeline.analyze_text(body.text, user["id"], body.me_name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")


# --- history ------------------------------------------------------------------------
@app.get("/api/conversations")
def list_conversations(user=Depends(current_user)):
    return get_db().list_conversations(user["id"])


@app.get("/api/conversations/{cid}")
def get_conversation(cid: int, user=Depends(current_user)):
    db = get_db()
    row = db.get_conversation(user["id"], cid)
    if not row:
        raise HTTPException(404, "Not found")
    return {**row, "commitments": db.list_commitments(user["id"], cid), "replies": db.list_replies(user["id"], cid)}


class TranscriptEdit(BaseModel):
    conversation: dict
    retone: bool = False


@app.put("/api/conversations/{cid}")
def edit_conversation(cid: int, body: TranscriptEdit, user=Depends(current_user)):
    if not get_db().get_conversation(user["id"], cid):
        raise HTTPException(404, "Not found")
    try:
        return pipeline.update_transcript(user["id"], cid, body.conversation, body.retone)
    except Exception as e:
        raise HTTPException(400, f"Invalid transcript: {e}")


@app.delete("/api/conversations/{cid}")
def delete_conversation(cid: int, user=Depends(current_user)):
    get_db().delete_conversation(user["id"], cid)
    return {"deleted": cid}


# --- replies ---------------------------------------------------------------------------
@app.get("/api/goals")
def goals():
    return {"goals": GOALS, "modes": MODES}


class ReplyRequest(BaseModel):
    goal: str = "natural"
    mode: str | None = None  # leave empty to use the product default (REPLY_MODE)


@app.post("/api/conversations/{cid}/replies")
def make_replies(cid: int, body: ReplyRequest, user=Depends(current_user)):
    if body.goal not in GOALS or (body.mode and body.mode not in MODES):
        raise HTTPException(400, "Unknown goal or mode.")
    try:
        return pipeline.suggest_replies(user["id"], cid, body.goal, body.mode)
    except KeyError:
        raise HTTPException(404, "Not found")
    except Exception as e:
        raise HTTPException(500, f"Reply generation failed: {e}")


class RefineRequest(BaseModel):
    reply: str
    instruction: str


@app.post("/api/conversations/{cid}/refine")
def refine(cid: int, body: RefineRequest, user=Depends(current_user)):
    if not body.instruction.strip() or len(body.instruction) > 300:
        raise HTTPException(400, "Write a short instruction, e.g. 'make it shorter'.")
    try:
        return pipeline.refine_reply(user["id"], cid, body.reply, body.instruction)
    except KeyError:
        raise HTTPException(404, "Not found")


# --- writing style -----------------------------------------------------------------------
class StyleRequest(BaseModel):
    messages: list[str]


def _style_call(fn, *args):
    """Run a style-saving call and turn failures into readable HTTP errors (the browser then shows the
    message instead of 'Failed to fetch')."""
    from .llm import EmbeddingQuotaError

    try:
        return fn(*args)
    except EmbeddingQuotaError as e:
        raise HTTPException(429, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            raise HTTPException(429, "Gemini's embedding limit has been reached. Nothing was saved. "
                                     "Wait about a minute and try again.")
        raise HTTPException(502, f"Could not save your messages: {str(e)[:200]}")


@app.post("/api/style")
def add_style(body: StyleRequest, user=Depends(current_user)):
    if len(body.messages) > 1000:
        raise HTTPException(400, "Send at most 1000 messages at a time.")
    return _style_call(pipeline.add_style_messages, user["id"], body.messages)


@app.post("/api/style/import-export")
def import_export(body: TextInput, user=Depends(current_user)):
    if not body.me_name:
        raise HTTPException(400, "Choose which speaker is you.")
    return _style_call(pipeline.import_style_from_export, user["id"], body.text, body.me_name)


@app.post("/api/conversations/{cid}/add-to-style")
def add_conv_to_style(cid: int, user=Depends(current_user)):
    if not get_db().get_conversation(user["id"], cid):
        raise HTTPException(404, "Not found")
    return _style_call(pipeline.style_from_conversation, user["id"], cid)


@app.get("/api/style/profile")
def style_profile(user=Depends(current_user)):
    texts = get_db().style_texts(user["id"])
    return {"profile": style.profile(texts), "description": style.describe(style.profile(texts))}


@app.delete("/api/style")
def clear_style(user=Depends(current_user)):
    get_db().clear_style(user["id"])
    return {"total": 0}


# --- commitments and reminders ------------------------------------------------------------
@app.get("/api/commitments")
def list_commitments(status: str | None = None, user=Depends(current_user)):
    statuses = status.split(",") if status else None
    return get_db().list_commitments(user["id"], statuses=statuses)


class CommitmentEdit(BaseModel):
    status: str | None = None
    action: str | None = None
    due_date: str | None = None
    owner: str | None = None
    kind: str | None = None


@app.patch("/api/commitments/{item_id}")
def edit_commitment(item_id: int, body: CommitmentEdit, user=Depends(current_user)):
    try:
        item = get_db().update_commitment(user["id"], item_id, body.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not item:
        raise HTTPException(404, "Not found")
    return item


class ReminderRequest(BaseModel):
    hours: float | None = None
    at: str | None = None  # ISO date-time
    note: str = ""


@app.post("/api/commitments/{item_id}/reminders")
def add_reminder(item_id: int, body: ReminderRequest, user=Depends(current_user)):
    try:
        return pipeline.set_reminder(user["id"], item_id, body.hours, body.at, body.note)
    except KeyError:
        raise HTTPException(404, "Not found")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/reminders")
def reminders(user=Depends(current_user)):
    return get_db().list_reminders(user["id"])


@app.get("/api/reminders/due")
def due_reminders(user=Depends(current_user)):
    """Reminders whose time has come. The web app checks this every minute while it is open."""
    return get_db().due_reminders(user["id"])


@app.post("/api/reminders/{rid}/seen")
def reminder_seen(rid: int, user=Depends(current_user)):
    get_db().mark_shown(user["id"], rid)
    return {"seen": rid}


@app.delete("/api/reminders/{rid}")
def cancel_reminder(rid: int, user=Depends(current_user)):
    get_db().cancel_reminder(user["id"], rid)
    return {"cancelled": rid}


# --- privacy -----------------------------------------------------------------------------------
@app.delete("/api/me/data")
def delete_my_data(delete_account: bool = False, user=Depends(current_user)):
    """Deletes conversations, replies, embeddings (style corpus), commitments and reminders."""
    get_db().delete_all(user["id"], keep_account=not delete_account)
    return {"deleted": True, "account_deleted": delete_account}


@app.get("/api/stats")
def stats():
    """Latency (median, p95), failures and average cost per AI component, from logged calls."""
    return get_db().call_stats()


@app.get("/api/observability/recent")
def observability_recent(limit: int = 100):
    """The most recent model calls with component, model, prompt version, latency, tokens, cost and errors."""
    from . import llm
    rows = list(llm.RECENT)[-max(1, min(limit, 500)):]
    return {"calls": rows[::-1], "count": len(rows)}

