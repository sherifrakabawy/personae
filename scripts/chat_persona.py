#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Facebook Messenger-style chat with an Egyptian persona.

Usage:
    python chat_persona.py [1-5]

Starts a local server on http://localhost:8765 and opens the browser.
Profile generation and system prompt logic live in packages/persona_core.
"""
import asyncio
import json
import os
import pathlib
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

_monorepo = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(_monorepo))
sys.path.insert(0, str(_monorepo / "apps" / "api"))

def _load_dotenv():
    for cand in [pathlib.Path(__file__).parent / ".env", _monorepo / ".env"]:
        if cand.exists():
            with open(cand) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, _, v = line.partition("=")
                        os.environ.setdefault(k.strip(), v.strip())
            break

_load_dotenv()
_api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CUSTOM_LLM_API_KEY")
if not _api_key:
    raise RuntimeError("ANTHROPIC_API_KEY not found.")

import litellm
litellm.drop_params = True

from packages.persona_core.schema import PersonaProfile, FacebookProfile
from packages.persona_core.profiler import generate_facebook_profile
from packages.persona_core.voice import build_system_prompt

MODEL = "claude-sonnet-4-6"
PORT  = 8765

# ── Demo persona catalogue (5 diverse Egyptians) ─────────────────────────────
# These are the demo seeds for the chat script.
# In production, any PersonaProfile from sample_personas() can be used.

_DEMO_PERSONAS: dict[int, PersonaProfile] = {
    1: PersonaProfile(id=1, seed=1001, age="22", gender="female", residence="urban",
                      education="secondary", wealth_tier="low", country="eg",
                      city="Cairo (Ain Shams)", marital_status="single",
                      occupation="seamstress / tailor in a small workshop"),
    2: PersonaProfile(id=2, seed=1002, age="44", gender="male", residence="rural",
                      education="primary", wealth_tier="lower_middle", country="eg",
                      city="Minya governorate, small village",
                      marital_status="married, 4 children",
                      occupation="farmer, owns a small plot of land"),
    3: PersonaProfile(id=3, seed=1003, age="58", gender="female", residence="urban",
                      education="tertiary", wealth_tier="upper_middle", country="eg",
                      city="Alexandria", marital_status="married, 2 grown children",
                      occupation="retired school teacher, Arabic language"),
    4: PersonaProfile(id=4, seed=1004, age="29", gender="male", residence="urban",
                      education="tertiary", wealth_tier="high", country="eg",
                      city="Cairo (New Cairo)", marital_status="single",
                      occupation="senior business analyst, freelance finance consulting"),
    5: PersonaProfile(id=5, seed=1005, age="47", gender="female", residence="rural",
                      education="none", wealth_tier="low", country="eg",
                      city="Sohag governorate", marital_status="married, 5 children",
                      occupation="housewife, helps on family farm"),
}

# ── Global state ───────────────────────────────────────────────────────────────
_active_persona: PersonaProfile = None     # set in main()
_fb_profile: FacebookProfile    = None     # set in main()
_history: list = []                        # {"role": "user"|"assistant", "content": "..."}


def _chat_sync(user_message: str) -> str:
    """Send one message, get reply synchronously using persona_core system prompt."""
    _history.append({"role": "user", "content": user_message})
    sys_prompt = build_system_prompt(
        _active_persona,
        facebook_profile=_fb_profile,
        platform="facebook_messenger",
    )
    loop = asyncio.new_event_loop()
    async def _call():
        resp = await litellm.acompletion(
            model    = MODEL,
            messages = [{"role": "system", "content": sys_prompt}, *_history],
            temperature = 0.85,
            max_tokens  = 400,
            api_key  = _api_key,
        )
        return (resp.choices[0].message.content or "").strip()
    reply = loop.run_until_complete(_call())
    loop.close()
    _history.append({"role": "assistant", "content": reply})
    return reply


# ── HTML ───────────────────────────────────────────────────────────────────────

def _build_html(persona: PersonaProfile, fp: FacebookProfile) -> str:
    name_ar  = fp.full_name_ar
    name_en  = fp.full_name_en
    av_color = fp.avatar_color
    g1, g2   = fp.cover_gradient[0], fp.cover_gradient[1]
    work     = fp.about.get("work", persona.occupation or "")
    city     = fp.about.get("current_city", persona.city or "")
    initials = fp.initials()

    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<title>Messenger — {name_ar}</title>
<link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  font-family: 'Cairo', Arial, sans-serif;
  background: #f0f2f5;
  height: 100vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}}

/* ── Top nav ── */
.top-bar {{
  background: #fff;
  border-bottom: 1px solid #e4e6eb;
  padding: 0 16px;
  height: 56px;
  display: flex;
  align-items: center;
  gap: 12px;
  box-shadow: 0 2px 4px rgba(0,0,0,.06);
  flex-shrink: 0;
  z-index: 10;
}}
.fb-logo {{ font-size: 26px; font-weight: 800; color: #1877f2; letter-spacing: -1px; }}
.top-bar-title {{ font-weight: 700; font-size: 18px; color: #1c1e21; }}
.top-bar-sub {{ color: #65676b; font-size: 13px; margin-right: 4px; }}

/* ── Layout ── */
.layout {{
  display: flex;
  flex: 1;
  overflow: hidden;
}}

/* ── Sidebar ── */
.sidebar {{
  width: 320px;
  background: #fff;
  border-left: 1px solid #e4e6eb;
  display: flex;
  flex-direction: column;
  flex-shrink: 0;
}}
.sidebar-header {{
  padding: 16px;
  border-bottom: 1px solid #e4e6eb;
}}
.sidebar-title {{ font-size: 24px; font-weight: 800; }}
.sidebar-search {{
  width: 100%;
  background: #f0f2f5;
  border: none;
  border-radius: 20px;
  padding: 8px 16px;
  margin-top: 10px;
  font-family: 'Cairo', Arial, sans-serif;
  font-size: 14px;
  outline: none;
  direction: rtl;
}}
.conv-item {{
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 8px 16px;
  cursor: pointer;
  border-radius: 8px;
  margin: 2px 8px;
  background: #e7f3ff;
}}
.conv-avatar {{
  width: 56px;
  height: 56px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 20px;
  font-weight: 700;
  color: #fff;
  flex-shrink: 0;
  background: {av_color};
  position: relative;
}}
.online-dot {{
  width: 14px;
  height: 14px;
  background: #31a24c;
  border-radius: 50%;
  border: 2px solid #fff;
  position: absolute;
  bottom: 0;
  left: 0;
}}
.conv-meta {{ flex: 1; min-width: 0; }}
.conv-name {{ font-weight: 700; font-size: 15px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.conv-preview {{ font-size: 13px; color: #65676b; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

/* ── Chat window ── */
.chat-area {{
  flex: 1;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}}

/* ── Chat header ── */
.chat-header {{
  background: #fff;
  border-bottom: 1px solid #e4e6eb;
  padding: 8px 16px;
  display: flex;
  align-items: center;
  gap: 12px;
  box-shadow: 0 1px 2px rgba(0,0,0,.05);
  flex-shrink: 0;
}}
.chat-avatar {{
  width: 40px;
  height: 40px;
  border-radius: 50%;
  background: {av_color};
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 16px;
  font-weight: 700;
  color: #fff;
  position: relative;
}}
.chat-name {{ font-weight: 700; font-size: 15px; }}
.chat-status {{ font-size: 12px; color: #31a24c; font-weight: 600; }}
.header-actions {{ margin-right: auto; display: flex; gap: 4px; }}
.header-btn {{
  width: 36px; height: 36px;
  border-radius: 50%;
  border: none;
  background: #f0f2f5;
  font-size: 16px;
  cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  transition: background .15s;
}}
.header-btn:hover {{ background: #e4e6eb; }}

/* ── Messages ── */
.messages {{
  flex: 1;
  overflow-y: auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  background: #fff;
}}
.day-divider {{
  text-align: center;
  color: #65676b;
  font-size: 12px;
  margin: 12px 0;
  font-weight: 600;
}}
.msg-row {{
  display: flex;
  align-items: flex-end;
  gap: 8px;
  max-width: 75%;
}}
.msg-row.from-me {{
  align-self: flex-start;
  flex-direction: row-reverse;
}}
.msg-row.from-them {{
  align-self: flex-end;
}}
.msg-avatar {{
  width: 28px;
  height: 28px;
  border-radius: 50%;
  background: {av_color};
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 11px;
  font-weight: 700;
  color: #fff;
  flex-shrink: 0;
  margin-bottom: 2px;
}}
.bubble {{
  padding: 8px 12px;
  border-radius: 18px;
  font-size: 15px;
  line-height: 1.6;
  max-width: 100%;
  word-wrap: break-word;
  white-space: pre-wrap;
}}
.from-me .bubble {{
  background: #f0f2f5;
  color: #1c1e21;
  border-bottom-right-radius: 4px;
}}
.from-them .bubble {{
  background: #0084ff;
  color: #fff;
  border-bottom-left-radius: 4px;
}}
.msg-time {{
  font-size: 11px;
  color: #65676b;
  margin-top: 2px;
  text-align: center;
  align-self: flex-end;
  padding-bottom: 2px;
}}

/* ── Typing indicator ── */
.typing-row {{
  display: flex;
  align-items: flex-end;
  gap: 8px;
  align-self: flex-end;
}}
.typing-bubble {{
  background: #0084ff;
  border-radius: 18px;
  border-bottom-left-radius: 4px;
  padding: 12px 16px;
  display: flex;
  gap: 4px;
  align-items: center;
}}
.typing-dot {{
  width: 8px;
  height: 8px;
  background: rgba(255,255,255,0.7);
  border-radius: 50%;
  animation: bounce 1.2s infinite;
}}
.typing-dot:nth-child(2) {{ animation-delay: 0.2s; }}
.typing-dot:nth-child(3) {{ animation-delay: 0.4s; }}
@keyframes bounce {{
  0%, 80%, 100% {{ transform: translateY(0); }}
  40% {{ transform: translateY(-6px); }}
}}

/* ── Profile panel ── */
.profile-panel {{
  width: 300px;
  background: #fff;
  border-right: 1px solid #e4e6eb;
  overflow-y: auto;
  flex-shrink: 0;
}}
.pp-cover {{
  height: 120px;
  background: linear-gradient(135deg, {g1}, {g2});
  position: relative;
}}
.pp-avatar {{
  width: 80px;
  height: 80px;
  border-radius: 50%;
  background: {av_color};
  border: 3px solid #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 28px;
  font-weight: 700;
  color: #fff;
  position: absolute;
  bottom: -30px;
  right: 50%;
  transform: translateX(50%);
}}
.pp-info {{
  padding: 40px 16px 16px;
  text-align: center;
}}
.pp-name {{ font-size: 18px; font-weight: 800; }}
.pp-sub {{ color: #65676b; font-size: 13px; margin-top: 4px; }}
.pp-row {{
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 16px;
  font-size: 14px;
  color: #1c1e21;
  border-top: 1px solid #f0f2f5;
}}
.pp-icon {{ font-size: 16px; width: 20px; text-align: center; }}

/* ── Input bar ── */
.input-bar {{
  background: #fff;
  border-top: 1px solid #e4e6eb;
  padding: 10px 16px;
  display: flex;
  align-items: flex-end;
  gap: 8px;
  flex-shrink: 0;
}}
.input-actions {{ display: flex; gap: 4px; }}
.input-btn {{
  width: 36px; height: 36px;
  border-radius: 50%;
  border: none;
  background: none;
  font-size: 20px;
  cursor: pointer;
  color: #0084ff;
  display: flex; align-items: center; justify-content: center;
}}
.input-btn:hover {{ background: #f0f2f5; }}
.msg-input {{
  flex: 1;
  background: #f0f2f5;
  border: none;
  border-radius: 20px;
  padding: 9px 16px;
  font-size: 15px;
  font-family: 'Cairo', Arial, sans-serif;
  outline: none;
  resize: none;
  max-height: 120px;
  direction: rtl;
  line-height: 1.4;
}}
.send-btn {{
  width: 36px; height: 36px;
  border-radius: 50%;
  border: none;
  background: #0084ff;
  color: #fff;
  font-size: 18px;
  cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
  transition: background .15s;
}}
.send-btn:hover {{ background: #0073e6; }}
.send-btn:disabled {{ background: #bcc0c4; cursor: default; }}
</style>
</head>
<body>

<!-- Top nav -->
<div class="top-bar">
  <div class="fb-logo">Messenger</div>
  <div>
    <div class="top-bar-title">{name_ar}</div>
    <div class="top-bar-sub">{work} · {city}</div>
  </div>
</div>

<div class="layout">

  <!-- Sidebar -->
  <div class="sidebar">
    <div class="sidebar-header">
      <div class="sidebar-title">الدردشات</div>
      <input class="sidebar-search" type="text" placeholder="🔍 بحث في Messenger">
    </div>
    <div class="conv-item">
      <div class="conv-avatar">
        {initials}
        <div class="online-dot"></div>
      </div>
      <div class="conv-meta">
        <div class="conv-name">{name_ar}</div>
        <div class="conv-preview" id="sidebar-preview">متصل الآن</div>
      </div>
    </div>
  </div>

  <!-- Chat -->
  <div class="chat-area">
    <div class="chat-header">
      <div class="chat-avatar">{initials}<div class="online-dot" style="width:12px;height:12px;"></div></div>
      <div>
        <div class="chat-name">{name_ar}</div>
        <div class="chat-status">● متصل الآن</div>
      </div>
      <div class="header-actions">
        <button class="header-btn" title="مكالمة صوتية">📞</button>
        <button class="header-btn" title="مكالمة فيديو">📹</button>
        <button class="header-btn" title="معلومات" onclick="toggleProfile()">ℹ️</button>
      </div>
    </div>

    <div class="messages" id="messages">
      <div class="day-divider">اليوم</div>
      <!-- Messages injected here -->
    </div>

    <div class="input-bar">
      <div class="input-actions">
        <button class="input-btn" title="إضافة ملف">➕</button>
        <button class="input-btn" title="صورة">🖼️</button>
        <button class="input-btn" title="ملصق">😊</button>
      </div>
      <textarea class="msg-input" id="msg-input" rows="1"
        placeholder="اكتب رسالة..." dir="auto"
        onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
      <button class="send-btn" id="send-btn" onclick="sendMessage()">➤</button>
    </div>
  </div>

  <!-- Profile panel -->
  <div class="profile-panel" id="profile-panel">
    <div class="pp-cover">
      <div class="pp-avatar">{initials}</div>
    </div>
    <div class="pp-info">
      <div class="pp-name">{name_ar}</div>
      <div class="pp-sub">{name_en}</div>
    </div>
    <div class="pp-row"><span class="pp-icon">💼</span> {work}</div>
    <div class="pp-row"><span class="pp-icon">📍</span> {city}</div>
    <div class="pp-row"><span class="pp-icon">💑</span> {persona.marital_status or ''}</div>
    <div class="pp-row"><span class="pp-icon">🎓</span> {persona.education} education</div>
  </div>

</div>

<script>
const PERSONA_INITIALS = "{initials}";
const PERSONA_COLOR = "{av_color}";
let profileVisible = true;

function toggleProfile() {{
  const pp = document.getElementById('profile-panel');
  profileVisible = !profileVisible;
  pp.style.display = profileVisible ? '' : 'none';
}}

function autoResize(el) {{
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}}

function handleKey(e) {{
  if (e.key === 'Enter' && !e.shiftKey) {{
    e.preventDefault();
    sendMessage();
  }}
}}

function now() {{
  const d = new Date();
  return d.getHours().toString().padStart(2,'0') + ':' + d.getMinutes().toString().padStart(2,'0');
}}

function appendMessage(text, fromMe, time) {{
  const msgs = document.getElementById('messages');

  const row = document.createElement('div');
  row.className = 'msg-row ' + (fromMe ? 'from-me' : 'from-them');

  if (!fromMe) {{
    const av = document.createElement('div');
    av.className = 'msg-avatar';
    av.style.background = PERSONA_COLOR;
    av.textContent = PERSONA_INITIALS;
    row.appendChild(av);
  }}

  const col = document.createElement('div');
  col.style.display = 'flex';
  col.style.flexDirection = 'column';
  col.style.alignItems = fromMe ? 'flex-end' : 'flex-start';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;

  const t = document.createElement('div');
  t.className = 'msg-time';
  t.textContent = time || now();

  col.appendChild(bubble);
  col.appendChild(t);
  row.appendChild(col);
  msgs.appendChild(row);
  msgs.scrollTop = msgs.scrollHeight;

  // update sidebar preview
  document.getElementById('sidebar-preview').textContent =
    (fromMe ? 'أنت: ' : '') + text.substring(0, 40) + (text.length > 40 ? '...' : '');
}}

function showTyping() {{
  const msgs = document.getElementById('messages');
  const row = document.createElement('div');
  row.className = 'typing-row';
  row.id = 'typing-indicator';

  const av = document.createElement('div');
  av.className = 'msg-avatar';
  av.style.background = PERSONA_COLOR;
  av.textContent = PERSONA_INITIALS;

  const bubble = document.createElement('div');
  bubble.className = 'typing-bubble';
  bubble.innerHTML = '<div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>';

  row.appendChild(av);
  row.appendChild(bubble);
  msgs.appendChild(row);
  msgs.scrollTop = msgs.scrollHeight;
}}

function hideTyping() {{
  const t = document.getElementById('typing-indicator');
  if (t) t.remove();
}}

async function sendMessage() {{
  const input = document.getElementById('msg-input');
  const btn   = document.getElementById('send-btn');
  const text  = input.value.trim();
  if (!text) return;

  input.value = '';
  input.style.height = 'auto';
  btn.disabled = true;

  appendMessage(text, true);
  showTyping();

  try {{
    const resp = await fetch('/chat', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{message: text}})
    }});
    const data = await resp.json();
    hideTyping();
    appendMessage(data.reply, false);
  }} catch (e) {{
    hideTyping();
    appendMessage('⚠️ خطأ في الاتصال', false);
  }} finally {{
    btn.disabled = false;
    input.focus();
  }}
}}

// Initial greeting from persona
window.addEventListener('load', async () => {{
  showTyping();
  try {{
    const resp = await fetch('/chat', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{message: '__greeting__'}})
    }});
    const data = await resp.json();
    hideTyping();
    appendMessage(data.reply, false);
  }} catch(e) {{
    hideTyping();
  }}
  document.getElementById('msg-input').focus();
}});
</script>
</body>
</html>"""


# ── HTTP server ────────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # silence request logs

    def do_GET(self):
        html = _build_html(_active_persona, _fb_profile).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", len(html))
        self.end_headers()
        self.wfile.write(html)

    def do_POST(self):
        if urlparse(self.path).path != "/chat":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body   = json.loads(self.rfile.read(length))
        msg    = body.get("message", "")

        if msg == "__greeting__":
            greeting_prompt = "The person just opened a chat with you on Facebook Messenger. Send a natural, friendly greeting as yourself. Keep it short (1-2 sentences). Use Egyptian Arabic."
            reply = _chat_sync(greeting_prompt)
            # Remove the greeting from history so conversation starts clean
            _history.clear()
        else:
            reply = _chat_sync(msg)

        resp = json.dumps({"reply": reply}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", len(resp))
        self.end_headers()
        self.wfile.write(resp)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    global _active_persona, _fb_profile

    # Pick persona
    persona_id = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else None
    if persona_id not in _DEMO_PERSONAS:
        print("\nAvailable personas:")
        labels = {1: "Young urban woman, low income",
                  2: "Middle-aged rural man, lower-middle income",
                  3: "Older urban woman, upper-middle income",
                  4: "Young urban man, high income",
                  5: "Middle-aged rural woman, low income"}
        for pid, label in labels.items():
            print(f"  {pid}. {label}")
        choice = input("\nPick a persona (1-5): ").strip()
        persona_id = int(choice) if choice.isdigit() and int(choice) in _DEMO_PERSONAS else 1

    _active_persona = _DEMO_PERSONAS[persona_id]
    print(f"\n  Loading persona {persona_id}: {_active_persona.age} {_active_persona.gender}, "
          f"{_active_persona.city}...")
    print("  Generating character profile via persona_core.profiler (1 LLM call)...")

    loop = asyncio.new_event_loop()
    _fb_profile = loop.run_until_complete(
        generate_facebook_profile(_active_persona, api_key=_api_key, model=MODEL)
    )
    loop.close()
    print(f"  ✓ {_fb_profile.full_name_ar} ({_fb_profile.full_name_en})")

    # Start server
    server = HTTPServer(("localhost", PORT), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    url = f"http://localhost:{PORT}"
    print(f"\n  Chat open at: {url}")
    print("  Press Ctrl+C to stop.\n")
    webbrowser.open(url)

    try:
        while True:
            threading.Event().wait(1)
    except KeyboardInterrupt:
        print("\n  Shutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
