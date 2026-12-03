"use client";

import { useEffect, useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const TONE_WORDS = {
  neutral: "neutral", friendly: "friendly", angry: "annoyed", sarcastic: "sarcastic", urgent: "urgent",
};
const GOALS = [
  ["natural", "Reply naturally"], ["clarify", "Ask for clarification"], ["decline", "Decline politely"],
  ["follow_up", "Follow up"], ["confirm", "Confirm / agree"], ["professional", "Professional"],
];
const REFINES = ["Make it shorter", "Make it more formal", "Make it friendlier", "Make it more direct"];
const FLAG_TEXT = {
  cut_off: "cut off", no_time: "no time", time_out_of_order: "time out of order",
  possible_gap_before: "messages may be missing above",
};

function store(key, value) {
  try {
    if (value === undefined) return window.localStorage.getItem(key);
    if (value === null) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, value);
  } catch { return null; }
}

export default function Home() {
  const [token, setToken] = useState(null);
  const [username, setUsername] = useState("");
  const [tab, setTab] = useState("analyse");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [openId, setOpenId] = useState(null);

  useEffect(() => {
    setToken(store("subtext-token"));
    setUsername(store("subtext-user") || "");
  }, []);

  async function api(path, options = {}) {
    const headers = { ...(options.headers || {}) };
    if (token) headers.Authorization = `Bearer ${token}`;
    if (options.json !== undefined) {
      headers["Content-Type"] = "application/json";
      options = { ...options, body: JSON.stringify(options.json) };
    }
    const res = await fetch(API + path, { ...options, headers });
    const body = await res.json().catch(() => ({}));
    if (res.status === 401 && token) logout();
    if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
    return body;
  }

  async function run(label, fn) {
    setError("");
    setBusy(label);
    try { return await fn(); } catch (e) { setError(e.message); } finally { setBusy(""); }
  }

  function logout() {
    store("subtext-token", null);
    setToken(null);
  }

  const ctx = { api, run, busy, setError, openConversation: (id) => { setOpenId(id); setTab("history"); } };

  if (!token) {
    return <main><Login onLogin={(t, u) => { store("subtext-token", t); store("subtext-user", u); setToken(t); setUsername(u); }} /></main>;
  }

  return (
    <main>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div>
          <h1>Subtext</h1>
          <p className="sub">Understand a chat, keep track of promises, and reply in your own style.</p>
        </div>
        <span className="muted">Signed in as <b>{username}</b></span>
      </div>
      <nav className="tabs">
        {[["analyse", "Analyse"], ["history", "History"], ["commitments", "Commitments"], ["style", "My style"], ["settings", "Settings"]].map(([k, l]) => (
          <button key={k} className={tab === k ? "tab active" : "tab"} onClick={() => { setTab(k); if (k !== "history") setOpenId(null); }}>{l}</button>
        ))}
      </nav>
      <DueReminders api={api} openCommitments={() => setTab("commitments")} />
      {busy && <p className="muted">{busy}</p>}
      {error && <p className="error">{error}</p>}
      {tab === "analyse" && <Analyse {...ctx} />}
      {tab === "history" && <History {...ctx} openId={openId} setOpenId={setOpenId} />}
      {tab === "commitments" && <Commitments {...ctx} />}
      {tab === "style" && <Style {...ctx} />}
      {tab === "settings" && <Settings {...ctx} logout={logout} />}
    </main>
  );
}

function Login({ onLogin }) {
  const [u, setU] = useState("");
  const [pin, setPin] = useState("");
  const [err, setErr] = useState("");
  async function submit() {
    setErr("");
    const res = await fetch(API + "/api/auth/login", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ username: u, pin }),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) return setErr(body.detail || "Login failed");
    onLogin(body.token, body.username);
  }
  return (
    <div className="card" style={{ maxWidth: 420, margin: "60px auto" }}>
      <h1>Subtext</h1>
      <p className="muted">New username? An account is created with this PIN. Your data is only visible with your PIN.</p>
      <label>Username<input type="text" value={u} onChange={(e) => setU(e.target.value)} /></label>
      <label style={{ marginTop: 8 }}>PIN (4+ characters)<input type="password" value={pin} onChange={(e) => setPin(e.target.value)} onKeyDown={(e) => e.key === "Enter" && submit()} /></label>
      <button style={{ marginTop: 12 }} disabled={!u || pin.length < 4} onClick={submit}>Continue</button>
      {err && <p className="error">{err}</p>}
    </div>
  );
}

function Analyse({ api, run, busy, openConversation }) {
  const [mode, setMode] = useState("screens");
  const [files, setFiles] = useState([]);
  const [method, setMethod] = useState("vlm");
  const [blur, setBlur] = useState(true);
  const [text, setText] = useState("");
  const [speakers, setSpeakers] = useState([]);
  const [me, setMe] = useState("");
  const [result, setResult] = useState(null);

  function move(i, d) {
    const f = [...files];
    const j = i + d;
    if (j < 0 || j >= f.length) return;
    [f[i], f[j]] = [f[j], f[i]];
    setFiles(f);
  }

  const analyseScreens = () => run("Reading screenshots…", async () => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    fd.append("method", method);
    fd.append("blur", blur ? "true" : "false");
    setResult(await api("/api/analyze", { method: "POST", body: fd }));
  });

  const findSpeakers = () => run("Reading the chat…", async () => {
    const r = await api("/api/text/speakers", { method: "POST", json: { text } });
    setSpeakers(r.speakers);
    setMe(r.speakers[0] || "");
  });

  const analyseText = () => run("Analysing…", async () => {
    setResult(await api("/api/analyze-text", { method: "POST", json: { text, me_name: me } }));
  });

  return (
    <>
      <div className="card">
        <div className="row">
          <button className={mode === "screens" ? "" : "secondary"} onClick={() => setMode("screens")}>Screenshots</button>
          <button className={mode === "text" ? "" : "secondary"} onClick={() => setMode("text")}>Paste chat or export</button>
        </div>
        {mode === "screens" ? (
          <div style={{ marginTop: 12 }}>
            <p className="muted">Add one or more screenshots of the same chat, <b>oldest first</b>. Overlapping messages are merged.</p>
            <div className="row">
              <input type="file" accept="image/*" multiple onChange={(e) => setFiles([...files, ...Array.from(e.target.files || [])])} />
              <label>Method
                <select value={method} onChange={(e) => setMethod(e.target.value)}>
                  <option value="vlm">V1 – Direct VLM</option><option value="ocr_llm">P1 – OCR + LLM</option><option value="baseline">B0 – Tesseract + rules</option>
                </select>
              </label>
              <label style={{ flexDirection: "row", alignItems: "center" }}><input type="checkbox" checked={blur} onChange={(e) => setBlur(e.target.checked)} /> Blur names and numbers</label>
            </div>
            {files.map((f, i) => (
              <div key={i} className="row muted" style={{ marginTop: 4 }}>
                <span>{i + 1}. {f.name}</span>
                <button className="secondary small-btn" onClick={() => move(i, -1)}>↑</button>
                <button className="secondary small-btn" onClick={() => move(i, 1)}>↓</button>
                <button className="secondary small-btn" onClick={() => setFiles(files.filter((_, j) => j !== i))}>✕</button>
              </div>
            ))}
            <button style={{ marginTop: 10 }} disabled={!files.length || !!busy} onClick={analyseScreens}>Analyse {files.length || ""} screenshot{files.length === 1 ? "" : "s"}</button>
          </div>
        ) : (
          <div style={{ marginTop: 12 }}>
            <p className="muted">Paste a WhatsApp export (Chat → More → Export chat → Without media) or lines like <code>Ali: kal class hai?</code></p>
            <textarea value={text} onChange={(e) => { setText(e.target.value); setSpeakers([]); }} placeholder={"12/11/2026, 21:05 - Ali: kal class hai?\n12/11/2026, 21:30 - Sara: haan 9 baje"} />
            <div className="row" style={{ marginTop: 8 }}>
              {!speakers.length ? (
                <button disabled={!text.trim() || !!busy} onClick={findSpeakers}>Next</button>
              ) : (
                <>
                  <label>Which one is you?
                    <select value={me} onChange={(e) => setMe(e.target.value)}>{speakers.map((s) => <option key={s}>{s}</option>)}</select>
                  </label>
                  <button disabled={!me || !!busy} onClick={analyseText} style={{ marginTop: 18 }}>Analyse</button>
                </>
              )}
            </div>
          </div>
        )}
      </div>
      {result && <ConversationView api={api} run={run} busy={busy} initial={result} id={result.conversation_id} />}
    </>
  );
}

function ConversationView({ api, run, busy, initial, id, onDeleted }) {
  const [conv, setConv] = useState(initial.conversation);
  const [stats, setStats] = useState(initial.analytics);
  const [items, setItems] = useState(initial.commitments || []);
  const [dirty, setDirty] = useState(false);
  const [goal, setGoal] = useState("natural");
  const [replies, setReplies] = useState(null);
  const [refineText, setRefineText] = useState({});

  useEffect(() => {
    setConv(initial.conversation); setStats(initial.analytics); setItems(initial.commitments || []); setReplies(null);
  }, [initial]);

  function edit(i, patch) {
    setConv({ ...conv, messages: conv.messages.map((m, j) => (j === i ? { ...m, ...patch } : m)) });
    setDirty(true);
  }

  const save = (retone) => run("Saving…", async () => {
    const r = await api(`/api/conversations/${id}`, { method: "PUT", json: { conversation: conv, retone } });
    setConv(r.conversation); setStats(r.analytics); setItems(r.commitments); setDirty(false);
  });

  const suggest = () => run("Writing replies…", async () => {
    if (dirty) await save(false);
    setReplies(await api(`/api/conversations/${id}/replies`, { method: "POST", json: { goal } }));
  });

  const refine = (i, instruction) => run("Refining…", async () => {
    const r = await api(`/api/conversations/${id}/refine`, { method: "POST", json: { reply: replies.replies[i].text, instruction } });
    const rs = replies.replies.map((x, j) => (j === i ? { ...x, text: r.text, refined: true } : x));
    setReplies({ ...replies, replies: rs });
  });

  const setStatus = (item, status) => run("Updating…", async () => {
    const r = await api(`/api/commitments/${item.id}`, { method: "PATCH", json: { status } });
    setItems(items.map((x) => (x.id === r.id ? r : x)));
  });

  const rel = stats.reliability || {};
  const q = conv.quality || {};
  const interp = conv.messages.filter((m) => m.tone && m.tone !== "neutral");

  return (
    <>
      {q.warnings?.length > 0 && <div className="warn">{q.warnings.map((w, i) => <div key={i}>⚠️ {w}</div>)}</div>}
      <div className="grid">
        <div className="card">
          <h2>Transcript <span className="muted">({conv.messages.length} messages{initial.method_used ? ` · ${initial.method_used}` : ""}{initial.latency_ms ? ` · ${(initial.latency_ms / 1000).toFixed(1)} s` : ""})</span></h2>
          <p className="muted">Check this first — everything else is built on it. Fix mistakes, then save.</p>
          {conv.messages.map((m, i) => (
            <div key={i}>
              {m.flags?.includes("possible_gap_before") && <div className="gap">— messages may be missing here —</div>}
              {m.day_label && <div className="day">{m.day_label}</div>}
              <div className={`msg ${m.sender}`}>
                <div className="bubble">
                  <input className="text" value={m.text || ""} placeholder={m.media ? `[${m.media}]` : ""} onChange={(e) => edit(i, { text: e.target.value })} />
                  <div className="meta">
                    <select value={m.sender} onChange={(e) => edit(i, { sender: e.target.value })}><option value="me">me</option><option value="them">them</option></select>
                    <input type="text" size={5} placeholder="HH:MM" value={m.time || ""} onChange={(e) => edit(i, { time: e.target.value || null })} />
                    {(m.flags || []).filter((f) => f !== "possible_gap_before").map((f) => <span key={f} className="chip flag">{FLAG_TEXT[f] || f}</span>)}
                    <button className="secondary small-btn" onClick={() => { setConv({ ...conv, messages: conv.messages.filter((_, j) => j !== i) }); setDirty(true); }}>✕</button>
                  </div>
                </div>
              </div>
            </div>
          ))}
          <div className="row">
            <button className="secondary" onClick={() => { setConv({ ...conv, messages: [...conv.messages, { sender: "them", text: "", time: null, flags: [] }] }); setDirty(true); }}>+ Add message</button>
            <button className="secondary" disabled={!dirty || !!busy} onClick={() => save(false)}>Save edits</button>
            <button className="secondary" disabled={!!busy} onClick={() => save(true)}>Save and re-read tone and commitments</button>
          </div>
        </div>

        <div>
          <div className="card">
            <h2>What the messages show</h2>
            <p className="muted">{stats.note}</p>
            <Stat label="Messages (you / them)" value={`${stats.message_counts.me} / ${stats.message_counts.them}`} />
            <Stat label="Your median reply time" value={stats.median_reply_text.me} note={rel.median_reply?.me?.note} />
            <Stat label="Their median reply time" value={stats.median_reply_text.them} note={rel.median_reply?.them?.note} />
            <Stat label="Messages from them after your last message" value={stats.pending_on_me} />
            <Stat label="Conversation starts (you / them)" value={stats.conversation_starts ? `${stats.conversation_starts.me} / ${stats.conversation_starts.them}` : null} note={rel.conversation_starts?.note} />
            <Stat label="Longest gap" value={stats.longest_gap_text} note={rel.longest_gap?.note} />
            {stats.unanswered_questions.length > 0 && (
              <div style={{ marginTop: 8 }}><span className="muted">Questions not answered in these messages:</span>
                <ul>{stats.unanswered_questions.map((x, i) => <li key={i}>{x}</li>)}</ul></div>
            )}
          </div>

          <div className="card">
            <h2>Possible readings <span className="muted">(interpretations, not facts)</span></h2>
            {interp.length === 0 ? <p className="muted">Nothing stands out; messages read as neutral.</p> : interp.map((m, i) => (
              <div key={i} className="reading">
                <span className="quote">“{m.text}”</span>{" "}
                {m.tone === "uncertain"
                  ? <span className="muted">— unclear without more context</span>
                  : <span>— may read as <b>{TONE_WORDS[m.tone]}</b> <span className="muted">(confidence {Math.round((m.tone_confidence || 0) * 100)}%)</span></span>}
              </div>
            ))}
          </div>

          <div className="card">
            <h2>Possible commitments</h2>
            {items.length === 0 ? <p className="muted">None found.</p> : items.map((c) => (
              <div key={c.id} className="item">
                <div><span className="chip">{c.kind}</span> <b>{c.owner === "me" ? "You" : "They"}</b>: {c.action}{c.repeats > 1 && <span className="muted"> (asked {c.repeats} times)</span>}</div>
                <div className="muted">“{c.message_text}”{c.due_date && <> · due {c.due_date}{c.due_date_assumed && " (date assumed from today)"}</>}</div>
                <div className="row">
                  <span className="muted">{c.status}</span>
                  {c.status === "unconfirmed" && <button className="secondary small-btn" onClick={() => setStatus(c, "confirmed")}>Confirm</button>}
                  {c.status !== "dismissed" && <button className="secondary small-btn" onClick={() => setStatus(c, "dismissed")}>Dismiss</button>}
                </div>
              </div>
            ))}
            <p className="muted">Set reminders in the Commitments tab.</p>
          </div>

          <div className="card">
            <h2>Reply suggestions</h2>
            <div className="row">
              <label>What do you want to do?
                <select value={goal} onChange={(e) => setGoal(e.target.value)}>{GOALS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>
              </label>
              <button style={{ marginTop: 18 }} disabled={!!busy} onClick={suggest}>Suggest 3 replies</button>
            </div>
            {replies && (
              <div style={{ marginTop: 10 }}>
                {replies.note && <p className="muted">{replies.note}</p>}
                {replies.warnings?.length > 0 && <div className="warn">{replies.warnings.map((w, i) => <div key={i}>⚠️ {w}</div>)}</div>}
                {replies.replies.length === 0 && <p className="muted">No safe reply could be suggested for this chat. Try another goal or write the reply yourself.</p>}
                {replies.replies.map((r, i) => (
                  <div key={i} className="reply">
                    <div className="tone">{r.approach}{r.refined ? " · refined" : ""}</div>
                    <div>{r.text}</div>
                    <div className="row" style={{ marginTop: 6 }}>
                      <button className="secondary small-btn" onClick={() => navigator.clipboard?.writeText(r.text)}>Copy</button>
                      {REFINES.map((x) => <button key={x} className="secondary small-btn" disabled={!!busy} onClick={() => refine(i, x)}>{x.replace("Make it ", "")}</button>)}
                    </div>
                    <div className="row" style={{ marginTop: 4 }}>
                      <input type="text" placeholder="Or tell it what to change…" value={refineText[i] || ""} onChange={(e) => setRefineText({ ...refineText, [i]: e.target.value })} />
                      <button className="secondary small-btn" disabled={!refineText[i] || !!busy} onClick={() => refine(i, refineText[i])}>Apply</button>
                    </div>
                  </div>
                ))}
                {replies.retrieved?.length > 0 && (
                  <details><summary className="muted">Your past messages used as style examples ({replies.retrieved.length})</summary>
                    <ul>{replies.retrieved.map((t, i) => <li key={i} className="muted">{t}</li>)}</ul></details>
                )}
                <p className="muted">{replies.mode} · {(replies.latency_ms / 1000).toFixed(1)} s · ${replies.cost_usd}. Copy a reply and send it yourself.</p>
              </div>
            )}
          </div>
          <div className="row">
            <button className="secondary" onClick={() => run("Adding…", () => api(`/api/conversations/${id}/add-to-style`, { method: "POST" }))}>Add my messages here to my style</button>
            {onDeleted && <button className="secondary" onClick={() => run("Deleting…", async () => { await api(`/api/conversations/${id}`, { method: "DELETE" }); onDeleted(); })}>Delete this conversation</button>}
          </div>
        </div>
      </div>
    </>
  );
}

function Stat({ label, value, note }) {
  const missing = value === null || value === undefined;
  return (
    <div className="stat">
      <span>{label}{note && <div className="muted small">{note}</div>}</span>
      <b>{missing ? <span className="muted">not enough data</span> : value}</b>
    </div>
  );
}

function History({ api, run, busy, openId, setOpenId }) {
  const [rows, setRows] = useState([]);
  const [detail, setDetail] = useState(null);
  const load = () => run("Loading…", async () => setRows(await api("/api/conversations")));
  useEffect(() => { load(); }, []);
  useEffect(() => {
    if (!openId) { setDetail(null); return; }
    run("Opening…", async () => setDetail(await api(`/api/conversations/${openId}`)));
  }, [openId]);

  if (detail) {
    return (
      <>
        <button className="secondary" onClick={() => setOpenId(null)}>← Back to history</button>
        <p className="muted">{detail.title} · {new Date(detail.created_at).toLocaleString()} · {detail.source}</p>
        <ConversationView api={api} run={run} busy={busy} initial={detail} id={detail.id} onDeleted={() => { setOpenId(null); load(); }} />
        {detail.replies?.length > 0 && (
          <div className="card"><h2>Earlier replies</h2>
            {detail.replies.map((r) => <div key={r.id} className="muted">{r.goal} · {r.mode}: {r.replies.map((x) => x.text).join("  |  ")}</div>)}
          </div>
        )}
      </>
    );
  }
  return (
    <div className="card">
      <h2>Your analyses</h2>
      {rows.length === 0 ? <p className="muted">Nothing yet.</p> : rows.map((r) => (
        <div key={r.id} className="stat" style={{ cursor: "pointer" }} onClick={() => setOpenId(r.id)}>
          <span>{r.title || `Conversation ${r.id}`}<div className="muted small">{new Date(r.created_at).toLocaleString()} · {r.source} · {r.messages} messages</div></span>
          <span className="muted">Open →</span>
        </div>
      ))}
    </div>
  );
}

function Commitments({ api, run, busy, openConversation }) {
  const [items, setItems] = useState([]);
  const [rems, setRems] = useState([]);
  const [when, setWhen] = useState({});
  const load = () => run("Loading…", async () => {
    setItems(await api("/api/commitments?status=unconfirmed,confirmed,done"));
    setRems(await api("/api/reminders"));
  });
  useEffect(() => { load(); }, []);

  const update = (c, fields) => run("Updating…", async () => { await api(`/api/commitments/${c.id}`, { method: "PATCH", json: fields }); await load(); });
  const remind = (c) => run("Setting reminder…", async () => {
    const w = when[c.id] || "24";
    const body = w === "due" ? {} : w.includes("T") ? { at: new Date(w).toISOString() } : { hours: Number(w) };
    await api(`/api/commitments/${c.id}/reminders`, { method: "POST", json: body });
    await load();
  });

  // Conditional promises ("agar time mila to aa jaungi") are not pending until their condition holds,
  // so they get their own group instead of appearing under Pending.
  const groups = [["unconfirmed", "To review"], ["confirmed", "Pending"], ["conditional", "Conditional (depends on something)"], ["done", "Done"]];
  const inGroup = (c, g) => g === "conditional" ? c.status === "confirmed" && c.kind === "conditional"
    : g === "confirmed" ? c.status === "confirmed" && c.kind !== "conditional" : c.status === g;
  return (
    <div className="grid">
      <div>
        {groups.map(([status, title]) => (
          <div key={status} className="card">
            <h2>{title}</h2>
            {items.filter((c) => inGroup(c, status)).length === 0 && <p className="muted">Nothing here.</p>}
            {items.filter((c) => inGroup(c, status)).map((c) => (
              <div key={c.id} className="item">
                <div><span className="chip">{c.kind}</span> <b>{c.owner === "me" ? "You" : "They"}</b>: {c.action}{c.repeats > 1 && <span className="muted"> (asked {c.repeats} times)</span>}</div>
                <div className="muted">
                  From: <a href="#" onClick={(e) => { e.preventDefault(); openConversation(c.conversation_id); }}>“{c.message_text}”</a>
                  {c.due_date && <> · due {c.due_date}{c.due_date_assumed && " (date assumed)"}</>}
                </div>
                <div className="row" style={{ marginTop: 4 }}>
                  {status === "unconfirmed" && <button className="secondary small-btn" onClick={() => update(c, { status: "confirmed" })}>Confirm</button>}
                  {status !== "done" && <button className="secondary small-btn" onClick={() => update(c, { status: "done" })}>Mark done</button>}
                  <button className="secondary small-btn" onClick={() => update(c, { status: "dismissed" })}>Dismiss</button>
                  <button className="secondary small-btn" onClick={() => { const a = prompt("Edit the action", c.action); if (a) update(c, { action: a }); }}>Edit</button>
                  {status !== "done" && (
                    <>
                      <select value={when[c.id] || "24"} onChange={(e) => setWhen({ ...when, [c.id]: e.target.value })}>
                        <option value="3">Remind me in 3 hours</option><option value="24">in 24 hours</option><option value="72">in 3 days</option>
                        {c.due_date && <option value="due">on the due date</option>}
                      </select>
                      <button className="small-btn" disabled={!!busy} onClick={() => remind(c)}>Set reminder</button>
                    </>
                  )}
                </div>
              </div>
            ))}
          </div>
        ))}
      </div>
      <div className="card">
        <h2>Reminders</h2>
        <p className="muted">Only for items you confirmed. They appear at the top of Subtext when due (and as a browser notification if you allow it in Settings).</p>
        {rems.length === 0 ? <p className="muted">None.</p> : rems.map((r) => (
          <div key={r.id} className="stat">
            <span>{r.action}<div className="muted small">{new Date(r.remind_at).toLocaleString()} · {r.status}</div></span>
            {r.status === "pending" && <button className="secondary small-btn" onClick={() => run("Cancelling…", async () => { await api(`/api/reminders/${r.id}`, { method: "DELETE" }); await load(); })}>Cancel</button>}
          </div>
        ))}
      </div>
    </div>
  );
}

function Style({ api, run, busy }) {
  const [text, setText] = useState("");
  const [exportText, setExportText] = useState("");
  const [speakers, setSpeakers] = useState([]);
  const [me, setMe] = useState("");
  const [profile, setProfile] = useState(null);
  const [count, setCount] = useState(null);
  const load = () => run("Loading…", async () => {
    const r = await api("/api/style/profile");
    setProfile(r);
    setCount((await api("/api/me")).style_messages);
  });
  useEffect(() => { load(); }, []);
  const p = profile?.profile;
  return (
    <div className="grid">
      <div>
        <div className="card">
          <h2>Add your messages <span className="muted">({count ?? "…"} saved)</span></h2>
          <p className="muted">Messages you wrote yourself, one per line. 100+ works best.</p>
          <textarea value={text} onChange={(e) => setText(e.target.value)} />
          <button style={{ marginTop: 8 }} disabled={!text.trim() || !!busy} onClick={() => run("Saving…", async () => {
            await api("/api/style", { method: "POST", json: { messages: text.split("\n") } }); setText(""); await load();
          })}>Save messages</button>
        </div>
        <div className="card">
          <h2>Import from a WhatsApp export</h2>
          <p className="muted">Only your own lines are kept.</p>
          <textarea value={exportText} onChange={(e) => { setExportText(e.target.value); setSpeakers([]); }} />
          <div className="row" style={{ marginTop: 8 }}>
            {!speakers.length ? (
              <button disabled={!exportText.trim() || !!busy} onClick={() => run("Reading…", async () => { const r = await api("/api/text/speakers", { method: "POST", json: { text: exportText } }); setSpeakers(r.speakers); setMe(r.speakers[0] || ""); })}>Next</button>
            ) : (
              <>
                <select value={me} onChange={(e) => setMe(e.target.value)}>{speakers.map((s) => <option key={s}>{s}</option>)}</select>
                <button disabled={!!busy} onClick={() => run("Importing…", async () => { await api("/api/style/import-export", { method: "POST", json: { text: exportText, me_name: me } }); setExportText(""); setSpeakers([]); await load(); })}>Import my messages</button>
              </>
            )}
          </div>
        </div>
      </div>
      <div className="card">
        <h2>Your style profile</h2>
        {!p || !p.messages ? <p className="muted">Add messages to see your profile.</p> : (
          <>
            <Stat label="Typical length" value={`${p.typical_range_words[0]}–${p.typical_range_words[1]} words`} />
            <Stat label="Language" value={p.language} />
            <Stat label="Formality" value={p.formality} />
            <Stat label="Starts in lowercase" value={`${Math.round(p.starts_lowercase_share * 100)}%`} />
            <Stat label="Ends with a full stop" value={`${Math.round(p.ends_with_full_stop_share * 100)}%`} />
            <Stat label="Favourite emoji" value={p.favourite_emojis.join(" ") || "rarely uses emoji"} />
            <Stat label="Common words" value={p.common_words.join(", ")} />
            <p className="muted">Replies use this profile and your most similar past messages.</p>
          </>
        )}
        <button className="secondary" style={{ marginTop: 8 }} onClick={() => run("Clearing…", async () => { await api("/api/style", { method: "DELETE" }); await load(); })}>Delete my saved messages</button>
      </div>
    </div>
  );
}

function DueReminders({ api, openCommitments }) {
  const [due, setDue] = useState([]);
  const notified = useRef(new Set());
  useEffect(() => {
    let alive = true;
    const check = async () => {
      try {
        const rows = await api("/api/reminders/due");
        if (!alive) return;
        setDue(rows);
        if (typeof Notification !== "undefined" && Notification.permission === "granted") {
          rows.filter((r) => !notified.current.has(r.id)).forEach((r) => {
            notified.current.add(r.id);
            new Notification("Subtext reminder", { body: r.action });
          });
        }
      } catch {}
    };
    check();
    const t = setInterval(check, 60000);
    return () => { alive = false; clearInterval(t); };
  }, []);
  async function seen(r) {
    try { await api(`/api/reminders/${r.id}/seen`, { method: "POST" }); } catch {}
    setDue(due.filter((x) => x.id !== r.id));
  }
  if (!due.length) return null;
  return (
    <div className="warn">
      {due.map((r) => (
        <div key={r.id} className="row" style={{ justifyContent: "space-between" }}>
          <span>⏰ <b>Reminder:</b> {r.action}{r.message_text && <span className="muted"> — “{r.message_text}”</span>}</span>
          <span className="row">
            <button className="secondary small-btn" onClick={openCommitments}>Open</button>
            <button className="secondary small-btn" onClick={() => seen(r)}>Got it</button>
          </span>
        </div>
      ))}
    </div>
  );
}

function Settings({ api, run, busy, logout }) {
  const [perm, setPerm] = useState(typeof Notification === "undefined" ? "unsupported" : Notification.permission);
  return (
    <div className="grid">
      <div className="card">
        <h2>Reminders and sending</h2>
        <p className="muted">Subtext never sends messages for you. Copy a reply and send it in your chat app yourself.
          Reminders you set appear at the top of Subtext when they are due.</p>
        {perm === "unsupported" ? <p className="muted">This browser does not support notifications.</p> : perm === "granted" ? (
          <p>Browser notifications are <b>on</b> (while Subtext is open in a tab).</p>
        ) : (
          <button onClick={async () => setPerm(await Notification.requestPermission())}>Also show browser notifications</button>
        )}
      </div>
      <div className="card">
        <h2>Your data</h2>
        <p className="muted">Screenshots are never stored. Transcripts, replies, commitments, reminders and your style messages (with their embeddings) are kept until you delete them, or for 90 days.</p>
        <div className="row">
          <button className="danger" onClick={() => confirm("Delete all your conversations, replies, commitments, reminders and style messages?") && run("Deleting…", async () => { await api("/api/me/data", { method: "DELETE" }); alert("All your data was deleted."); })}>Delete all my data</button>
          <button className="danger" onClick={() => confirm("Delete your account and all data?") && run("Deleting…", async () => { await api("/api/me/data?delete_account=true", { method: "DELETE" }); logout(); })}>Delete my account</button>
          <button className="secondary" onClick={logout}>Log out</button>
        </div>
      </div>
    </div>
  );
}
