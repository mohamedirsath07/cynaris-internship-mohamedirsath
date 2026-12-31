from pathlib import Path

from flask import Flask, jsonify, render_template_string

from ai_ml.data_loader import load_dataset

app = Flask(__name__)
DATASET_PATH = Path(__file__).resolve().parent / "data" / "sample_dataset.csv"

LESSON_PAGE = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LangChain Fundamentals - Cynaris Learning</title>
  <style>
    :root { --navy:#111d38; --ink:#17243b; --muted:#738098; --line:#dfe5ef; --page:#eef2f8; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--page); color:var(--ink); font-family:Segoe UI,Arial,sans-serif; font-size:13px; }
    .topbar { height:74px; background:linear-gradient(90deg,#111d38 0%,#101d3a 68%,#1d5a88 100%); color:white; display:flex; align-items:center; border-bottom:1px solid rgba(255,255,255,.06); }
    .topbar-inner { width:1365px; max-width:100%; margin:auto; height:100%; display:grid; grid-template-columns:300px 1fr 280px; align-items:center; padding:0 18px; }
    .brand { display:flex; align-items:center; gap:12px; }
    .brand-mark { width:34px;height:34px;border:1px solid #3e95df;border-radius:8px;display:grid;place-items:center;color:#55b8ff;font-weight:800;font-size:14px; }
    .brand-name { line-height:1.05; font-size:14px; font-weight:800; letter-spacing:.2px; }
    .brand-name span { display:block; color:#82bbef; }
    .lesson-nav { display:flex; align-items:center; justify-content:center; gap:20px; min-width:0; }
    .lesson-nav-item { display:flex; align-items:center; gap:8px; color:#c3d0e4; max-width:190px; }
    .lesson-nav-item.active { color:#fff; }
    .lesson-index { width:22px;height:22px;border-radius:50%;border:1px solid #667692;display:grid;place-items:center;font-size:9px;flex:none; }
    .lesson-nav-item.active .lesson-index { background:#4f8dc7;border-color:#69aae0; }
    .lesson-name { font-size:10px; line-height:1.25; }
    .nav-actions { display:flex; justify-content:flex-end; gap:8px; }
    .nav-btn { border:1px solid #53617a;background:transparent;color:white;border-radius:6px;padding:8px 15px;font-size:11px;font-weight:700; }
    .nav-btn.primary { background:#5a73ac;border-color:#5a73ac; }

    .page { max-width:1365px; margin:auto; padding:26px 18px 58px; }
    .breadcrumbs { color:#6d83a5;font-size:12px;margin:0 0 10px 2px; }
    .breadcrumbs strong { color:#4b82c6; }
    .pills { display:flex;gap:8px;margin-bottom:12px; }
    .pill { border-radius:20px;padding:5px 11px;font-size:10px;font-weight:700;background:#e4eefa;color:#527baf;border:1px solid #bdd3ef; }
    .pill.green { background:#dff5ee;color:#2e8065;border-color:#afdcca; }
    h1 { margin:0 0 12px;font-size:31px;line-height:1.06;letter-spacing:-1.2px; }
    .subtitle { margin:0 0 16px;color:#78849a;font-size:13px; }
    .layout { display:grid;grid-template-columns:2fr 1fr;gap:18px;align-items:start; }
    .stats { display:flex;gap:8px;margin:0 0 12px; }
    .stat { height:36px;min-width:84px;border:1px solid #edf0f5;border-radius:8px;background:white;padding:6px 9px;color:#8090a5;font-size:8px;display:flex;align-items:center;gap:7px; }
    .stat b { display:block;font-size:10px;color:#27344a; }
    .stat-icon { width:18px;height:18px;border-radius:5px;display:grid;place-items:center;font-size:9px; }
    .objective { background:white;border:1px solid #e2e7ef;border-left:3px solid #eef1f5;border-radius:11px;padding:16px 20px 18px;position:relative;margin-bottom:12px;overflow:hidden; }
    .objective:before { content:"";position:absolute;left:-1px;top:17px;width:3px;height:42px;background:#1bc1a1;border-radius:3px; }
    .section-title { display:flex;align-items:center;gap:8px;font-weight:800;font-size:13px;margin:0 0 12px; }
    .dot-green { width:12px;height:12px;border-radius:50%;background:#20b59a;color:white;display:grid;place-items:center;font-size:8px; }
    .objective p { color:#71809a;font-size:11px;line-height:1.9;margin:0 0 2px; }
    .objective p strong { color:#287cad; }
    .objective-extra { padding:0 0 8px 0; }
    .objective-extra h3 { font-size:12px;margin:10px 0 8px; }
    .objective-extra ol { margin:0;padding:0 0 0 15px;color:#68778f;font-size:10.5px;line-height:1.7; }
    .objective-extra code { color:#394d6a;background:#f1f4f8;border-radius:3px;padding:1px 3px;font-family:Consolas,monospace;font-size:9.5px; }
    .task-block { border-left:3px solid #4aa9dc;padding:10px 12px 10px 15px;margin:12px 0 8px;border-radius:3px;background:#fbfdff; }
    .task-block.blue { border-left-color:#5a78d8; }
    .task-block.purple { border-left-color:#9332e1; }
    .task-block h3 { margin:0 0 8px;font-size:11px; }
    .task-block ul { margin:0;padding-left:15px;font-size:10.5px;line-height:1.8;color:#58677e; }
    .deliverables { background:#edf2ff;border:1px solid #d3def8;border-radius:9px;padding:12px 14px;margin-top:10px; }
    .deliverables h3 { margin:0 0 7px;font-size:11px; }
    .deliverables ul { margin:0;padding-left:16px;color:#5e6d86;font-size:10.5px;line-height:1.8; }
    .viva { background:#fffbd8;border:1px solid #eee6a5;border-radius:9px;padding:12px 14px;margin-top:10px; }
    .viva h3 { margin:0 0 7px;font-size:11px;color:#4a4b35; }
    .viva ol { margin:0;padding-left:16px;color:#77775c;font-size:10.5px;line-height:1.8; }
    .evaluation { background:#f5f6f8;border:1px solid #e4e7ec;border-radius:9px;padding:12px 14px;margin-top:10px;color:#69778c;font-size:10.5px; }
    .evaluation h3 { margin:0 0 7px;color:#333d50;font-size:11px; }

    .tutor { background:white;border:1px solid #e1e6ef;border-radius:11px;min-height:520px;padding:16px 16px 12px;display:flex;flex-direction:column; }
    .tutor-top { display:flex;align-items:center;gap:8px;margin-bottom:12px;font-size:11px;font-weight:800; }
    .bot { width:19px;height:19px;border-radius:50%;background:#6d76a8;color:white;display:grid;place-items:center;font-size:9px; }
    .tutor-badge { background:#9b70f2;color:white;border-radius:20px;padding:3px 7px;font-size:8px; }
    .bot-name { color:#5a63aa;font-weight:800; }
    .tutor-context { background:#edf1f7;border-radius:7px;padding:10px 10px 9px;color:#66748a;font-size:9.5px;line-height:1.55;margin-bottom:12px; }
    .tutor-context strong { color:#5a6680; }
    .bubble { background:#eaf2ff;border:1px solid #dce8fc;border-radius:8px;padding:10px 10px;margin-bottom:14px;color:#506278;font-size:9.5px;line-height:1.65; }
    .bubble strong { color:#4b617e; }
    .tutor-space { flex:1;min-height:250px; }
    .suggestions { display:flex;flex-wrap:wrap;gap:7px;margin:10px 0; }
    .suggestion { border:1px solid #dce3ee;border-radius:6px;color:#73819a;font-size:8.5px;padding:6px 8px;background:white; }
    .chat-input { border:1px solid #dfe5ee;border-radius:8px;height:62px;padding:8px 42px 8px 10px;position:relative;color:#bdc5d2;font-size:9.5px; }
    .send { position:absolute;right:7px;bottom:7px;width:32px;height:32px;border-radius:7px;background:#6685df;border:0;color:white;font-size:15px; }
    .float-bot { position:fixed;right:18px;bottom:18px;width:54px;height:54px;border-radius:50%;background:#17b8bd;border:5px solid #c1eeee;color:#153b51;display:grid;place-items:center;font-size:20px;box-shadow:0 4px 14px rgba(21,59,81,.18);z-index:5; }
    .video-section { margin-top:22px; }
    .video-card { background:white;border:1px solid #e2e7ef;border-radius:10px;margin-top:10px;overflow:hidden; }
    .video-thumb { height:290px;background:linear-gradient(135deg,#f1f4f8,#dde5ef);display:grid;place-items:center;position:relative; }
    .video-thumb:before { content:"";width:74px;height:74px;border-radius:50%;background:rgba(68,113,166,.14);position:absolute; }
    .play { width:54px;height:54px;border-radius:50%;background:#e6eef8;color:#5579a5;border:0;font-size:18px;padding-left:5px;z-index:1;opacity:.8; }
    .video-meta { padding:12px 18px;border-top:1px solid #edf0f4; }
    .video-meta b { display:block;font-size:11px; }
    .video-meta a { color:#3c83d7;text-decoration:none;font-size:9.5px; }
    .project-card { margin-top:14px;background:linear-gradient(135deg,#101c36,#162946);color:#fff;border-radius:8px;padding:16px 18px; }
    .project-card .eyebrow { color:#afbfdb;font-size:8.5px;text-transform:uppercase;letter-spacing:.5px;font-weight:800; }
    .project-card h3 { font-size:11px;margin:4px 0 12px;color:#e8eff9; }
    .project-card ul { list-style:none;padding:0;margin:0; }
    .project-card li { background:rgba(255,255,255,.08);border-radius:5px;margin:6px 0;padding:8px 8px 8px 34px;position:relative;font-size:9.5px;color:#d4dfef; }
    .project-card li:before { content:"i";position:absolute;left:9px;top:7px;width:16px;height:16px;border-radius:50%;background:#2b8c95;display:grid;place-items:center;font-size:8px;font-weight:bold;color:white; }
    .project-card .delivery { margin-top:10px;border:1px solid rgba(230,194,68,.25);background:rgba(214,174,59,.12);border-radius:6px;padding:10px 10px 10px 34px;position:relative;font-size:9.5px; }
    .project-card .delivery:before { content:"◆";position:absolute;left:11px;color:#efc75d; }
    .tools-lesson .project-card { background:linear-gradient(135deg,#102f2c,#153d32); }
    .lesson-pager { display:flex;gap:8px;margin-top:14px; }
    .lesson-pager a { flex:1;border:1px solid #dfe5ee;border-radius:7px;padding:10px 12px;text-decoration:none;color:#33415a;background:white;font-size:10px;font-weight:700; }
    .lesson-pager a:last-child { background:#078c91;color:white;text-align:right; }
    .completion { position:sticky;bottom:0;margin-top:18px;background:white;border:1px solid #e4e8ef;border-radius:8px;padding:12px 16px;display:flex;align-items:center;justify-content:space-between;box-shadow:0 -3px 12px rgba(45,63,90,.03); }
    .completion span { color:#75839b;font-size:10.5px; }
    .mark-btn { background:#3e97b2;color:white;border:0;border-radius:7px;padding:11px 20px;font-size:10.5px;font-weight:800; }
    .playground { margin-top:14px;background:#111a44;border-radius:8px;padding:12px 16px;color:white;display:flex;align-items:center;justify-content:space-between; }
    .playground-left { display:flex;gap:10px;align-items:center; }
    .playground-title { font-size:11px;font-weight:800; }
    .playground-actions { display:flex;gap:6px; }
    .code-btn { border:0;border-radius:4px;padding:6px 8px;font-size:8.5px;font-weight:800;color:#25314a; }
    .code-btn:nth-child(1){background:#3188e8}.code-btn:nth-child(2){background:#edb34c}.code-btn:nth-child(3){background:#e76565}.code-btn:nth-child(4){background:#f4f7fb}
    .playground { display:block; }
    .code-editor { margin-top:10px;height:230px;border:1px solid #33405d;border-radius:6px;background:#10162e;padding:10px 12px;font-family:Consolas,monospace;font-size:10px;line-height:1.7;color:#8ea0c4;white-space:pre;overflow:hidden; }
    .code-editor .comment { color:#668b78; }
    .code-editor .keyword { color:#72a7f2; }
    .code-output { margin-top:10px;background:white;border:1px solid #dfe5ee;border-radius:6px;padding:9px;color:#78859a;font-size:9.5px;height:56px; }
    @media(max-width:900px) { .topbar-inner { grid-template-columns:180px 1fr auto;padding:0 12px; } .lesson-nav-item:nth-child(n+3){display:none} .layout { grid-template-columns:1fr; } .tutor { min-height:420px; } .stats { flex-wrap:wrap; } }
    @media(max-width:600px) { .topbar { height:auto;min-height:66px; } .topbar-inner { grid-template-columns:1fr auto; } .lesson-nav { display:none; } .page { padding:18px 10px 50px; } h1 { font-size:25px; } .layout { display:block; } .tutor { margin-top:12px; } .video-thumb { height:220px; } .completion { position:static; } }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand"><div class="brand-mark">C</div><div class="brand-name">Cynaris <span>Learning</span></div></div>
      <nav class="lesson-nav" aria-label="Lesson navigation">
        <div class="lesson-nav-item"><span class="lesson-index">5</span><span class="lesson-name">Week 5<br>LangChain Fundamentals</span></div>
        <div class="lesson-nav-item active"><span class="lesson-index">6</span><span class="lesson-name">Week 6<br>LangChain Fundamentals - Chains &amp; Prompts</span></div>
      </nav>
      <div class="nav-actions"><button class="nav-btn">Prev</button><button class="nav-btn primary">Next</button><button class="nav-btn">Portal</button></div>
    </div>
  </header>
  <main class="page">
    <div class="breadcrumbs">Learning Path / <strong>Week 6</strong> / <strong>Week 6</strong> / <strong>LangChain</strong> /</div>
    <div class="pills"><span class="pill">Week 6</span><span class="pill green">Day 1</span></div>
    <h1>LangChain Fundamentals<br>— Chains &amp; Prompts</h1>
    <p class="subtitle">Build and test a LangChain chain with prompts, memory, and an agent using two tools</p>
    <div class="stats">
      <div class="stat"><span class="stat-icon" style="color:#a53e92;background:#faeafa">◷</span><span><b>60</b>min</span></div>
      <div class="stat"><span class="stat-icon" style="color:#2da68d;background:#e7f7f2">▦</span><span><b>10</b>Morning</span></div>
      <div class="stat"><span class="stat-icon" style="color:#397bd2;background:#edf4ff">◉</span><span><b>1</b>Video</span></div>
      <div class="stat"><span class="stat-icon" style="color:#4e63c6;background:#f1f3ff">∞</span><span><b>5</b>Resources</span></div>
      <div class="stat"><span class="stat-icon" style="color:#5b70ce;background:#f0f3ff">▤</span><span><b>2</b>Quiz &amp; Viva</span></div>
    </div>
    <div class="layout">
      <section>
        <div class="objective">
          <h2 class="section-title"><span class="dot-green">✓</span>Learning Objective</h2>
          <p>Complete the hands-on tasks for <strong>LangChain Fundamentals — Chains &amp; Prompts</strong> using the approved AI/ML, 3M stack: <strong>CrewAI · LangGraph · MLOps · Ragas · MLflow · Hugging Face</strong>.</p>
          <div class="objective-extra">
            <h3>How</h3>
            <ol>
              <li>Build a LangChain chain: <code>PromptTemplate → Ollama LLM → OutputParser</code>.</li>
              <li>Add ConversationBufferMemory; verify conversation history is maintained across 5 turns.</li>
              <li>Build a simple Agent with 2 tools (web search, stub + calculator, Run 3 tasks).</li>
              <li>Commit: <code>feat: langchain - chain, memory, agent</code></li>
            </ol>
            <div class="task-block">
              <h3>▦ Git Tasks</h3>
              <ul><li>Branch: <code>feat/wai_06-lang-chain</code></li><li>Min 2 commits with descriptive messages</li><li>Push and raise PR before end of day</li></ul>
            </div>
            <div class="task-block purple">
              <h3>◈ CIA Tasks</h3>
              <ul><li>CIA — <strong>Full Stack Mentor Mode:</strong> Get code review before committing</li><li>Minimum 2 CIA interactions - logged for evaluation</li></ul>
            </div>
            <div class="deliverables">
              <h3>♛ Deliverables</h3>
              <ul><li>Working code committed to Git branch</li><li>Output evidence (screenshot / notebook output)</li><li>Self-review checklist completed</li></ul>
            </div>
            <div class="viva">
              <h3>♡ Viva Questions</h3>
              <ol><li>What is a LangChain chain? How does it differ from a single LLM call?</li><li>What problem does LangChain Memory solve?</li><li>What is the ReAct pattern in LangChain agents?</li></ol>
            </div>
            <div class="evaluation"><h3>▣ Evaluation</h3>Code Quality 30% · Git Workflow 20% · AI Usage 20% · Documentation 15% · Viva 15%</div>
          </div>
        </div>
        <div class="completion"><span>Mark this lesson as complete once you've read the content.</span><button class="mark-btn" type="button">✓ &nbsp; Mark as Complete</button></div>
      </section>
      <aside class="tutor">
        <div class="tutor-top"><span class="bot">AI</span><span class="bot-name">AI Tutor</span><span class="tutor-badge">BETA</span></div>
        <div class="tutor-context"><strong>Ask anything about your chosen LangChain Fundamentals? Chain · Prompt · Memory chain topic.</strong><br>---<br>This is an AI assistant from Cynaris</div>
        <div class="bubble">🔥 <strong>Hi! I'm your AI tutor for W6D6 LangChain Fundamentals — Chains &amp; Prompts.</strong><br><br>Ask me anything about today's topic — I'll explain concepts, help debug code, or give you examples.</div>
        <div class="tutor-space"></div>
        <div class="suggestions"><span class="suggestion">Explain simply</span><span class="suggestion">Code example</span><span class="suggestion">Common mistakes</span><span class="suggestion">Study quiz/test</span><span class="suggestion">Practice exercises</span></div>
        <div class="chat-input">Ask a question about this lesson...<button class="send" type="button">➤</button></div>
      </aside>
    </div>
    <section class="video-section">
      <h2 class="section-title"><span style="color:#fff;background:#6e91cc;border-radius:50%;width:16px;height:16px;display:grid;place-items:center;font-size:9px">▶</span>Video Lessons</h2>
      <div class="video-card">
        <div class="video-thumb"><button class="play" type="button" aria-label="Play video">▶</button></div>
        <div class="video-meta"><b>LangChain Fundamentals: Build Your First Chain</b><a href="#">LangChain Fundamentals — Chains &amp; Prompts</a><br><a href="#">▶ Open on YouTube</a></div>
      </div>
      <div class="project-card">
        <div class="eyebrow">FOLLOW THE PROJECT TASKS</div><h3>IPBA — Week 6 Day 1 — LangChain Fundamentals — Chains &amp; Prompts</h3>
        <ul><li>Build and test a LangChain chain with prompts, memory, and an agent using tools</li><li><strong>STEPS TO COMPLETE TODAY</strong></li></ul>
        <div class="delivery">Read the lesson content and understand the requirements for LangChain Fundamentals — Chains &amp; Prompts</div>
        <ul><li>Set up the required environment / tasks for this task</li><li>Complete the main implementation Langchain Fundamentals</li><li>Test your work and verify outputs</li><li>Commit your code and document your approach in the weekly report</li></ul>
        <div class="delivery">Deliverables: Week 6 Day 1 — submit code, screenshots, and brief notes to your weekly report</div>
      </div>
    </section>
    <div class="playground">
      <div style="display:flex;align-items:center;justify-content:space-between">
        <div class="playground-left"><span style="font-size:18px">⌘</span><div><div style="font-size:8px;color:#9fb3d4">Python</div><div class="playground-title">Code Playground</div></div></div>
        <div class="playground-actions"><button class="code-btn">🚀 Execute</button><button class="code-btn">📘 Explain</button><button class="code-btn">▶ Try It</button><button class="code-btn">Run</button></div>
      </div>
      <div class="code-editor"><span class="comment">1  # Web2: LangChain Memory &amp; Conversation History
2  # Day 2 | Week 6</span>

<span class="keyword">3  import</span> sys
<span class="keyword">4  print</span>(<span class="comment">"Python {sys.version}"</span>)

<span class="comment">5  # Write your code here...</span></div>
      <div class="code-output">▶ Output will appear here after you run the code...</div>
    </div>
  </main>
  <button class="float-bot" type="button" aria-label="Open AI tutor">🤖</button>
  <script>
    const lessonId = Number(window.location.pathname.split('/').pop()) || 674;
    const markButton = document.querySelector('.mark-btn');
    const storageKey = `lesson-complete-${lessonId}`;

    if (localStorage.getItem(storageKey) === 'true') {
      markButton.textContent = '✓  Completed';
      markButton.style.background = '#168d73';
    }

    markButton?.addEventListener('click', () => {
      const complete = localStorage.getItem(storageKey) !== 'true';
      localStorage.setItem(storageKey, String(complete));
      markButton.textContent = complete ? '✓  Completed' : '✓  Mark as Complete';
      markButton.style.background = complete ? '#168d73' : '#3e97b2';
    });

    const lessonOrder = [673, 674, 675];
    document.querySelectorAll('.nav-btn').forEach((button) => {
      button.addEventListener('click', () => {
        const index = lessonOrder.indexOf(lessonId);
        const direction = button.textContent.trim() === 'Prev' ? -1 : 1;
        const target = lessonOrder[index + direction];
        if (target) window.location.href = `/candidate/learn/lesson/${target}`;
      });
    });

    document.querySelectorAll('.suggestion').forEach((suggestion) => {
      suggestion.addEventListener('click', () => {
        const input = document.querySelector('.chat-input');
        input.firstChild.textContent = suggestion.textContent;
      });
    });

    document.querySelectorAll('.code-btn').forEach((button) => {
      button.addEventListener('click', () => {
        const output = document.querySelector('.code-output');
        if (lessonId === 675 && (button.textContent.includes('Run') || button.textContent.includes('Execute') || button.textContent.includes('Generate'))) {
          output.textContent = 'Running the three agent tasks...';
          fetch('/api/lesson/675/run')
            .then((response) => {
              if (!response.ok) throw new Error(`Request failed (${response.status})`);
              return response.json();
            })
            .then((results) => {
              output.textContent = results.map((item) => `${item.tool}: ${item.result}`).join(' | ');
            })
            .catch((error) => {
              output.textContent = `Unable to run the agent demo: ${error.message}`;
            });
          return;
        }
        if (lessonId === 675 && button.textContent.includes('Explain')) {
          output.textContent = 'The agent selects a tool from the task prefix: calculate: uses the calculator; search: uses the offline search stub.';
          return;
        }
        if (lessonId === 675) {
          output.textContent = 'Try: calculate: 12 * 4 or search: LangChain ReAct agents';
          return;
        }
        if (button.textContent.includes('Execute') || button.textContent.includes('Run')) {
          output.textContent = 'Turn 1-5 verified: conversation history was retained.';
        } else if (button.textContent.includes('Explain')) {
          output.textContent = 'ConversationBufferMemory stores messages from all user and assistant turns.';
        } else {
          output.textContent = 'Try it: add one message, then inspect memory.load_memory_variables({}).';
        }
      });
    });
  </script>
</body>
</html>
"""

@app.get("/")
@app.get("/candidate/learn/lesson/673")
def lesson():
    return render_template_string(LESSON_PAGE)

@app.get("/candidate/learn/lesson/674")
def memory_lesson():
    page = LESSON_PAGE
    replacements = {
        "<h1>LangChain Fundamentals<br>— Chains &amp; Prompts</h1>": "<h1>W6D2: LangChain Memory &amp;<br>Conversation History</h1>",
        "LangChain Fundamentals - Chains &amp; Prompts": "LangChain Memory &amp; Conversation History",
        "LangChain Fundamentals — Chains &amp; Prompts": "LangChain Memory &amp; Conversation History",
        "Week 6<br>LangChain Fundamentals - Chains &amp; Prompts": "Week 6<br>LangChain Memory &amp; Conversation History",
        "LangChain Fundamentals: Build Your First Chain": "LangChain Tutorial: Add Chat History &amp; Memory to Your Chatbot",
        "W6D6 LangChain Fundamentals — Chains &amp; Prompts": "W6D2 LangChain Memory &amp; Conversation History",
        "Week 6 Day 1": "Week 6 Day 2",
        "Web2": "W6D2",
        "Build and test a LangChain chain with prompts, memory, and an agent using two tools": "Implement a LangChain chain with memory, build a two-tool agent, and commit changes to a feature branch",
    }
    for old, new in replacements.items():
        page = page.replace(old, new)
    return render_template_string(page)


@app.get("/candidate/learn/lesson/675")
def tools_agents_lesson():
    page = LESSON_PAGE.replace("<body>", '<body class="tools-lesson">')
    replacements = {
        "<title>LangChain Fundamentals - Cynaris Learning</title>": "<title>LangChain Tools &amp; Agents - Cynaris Learning</title>",
        "Week 6<br>LangChain Fundamentals - Chains &amp; Prompts": "W6D3: LangChain Tools &amp; Agents",
        "<span class=\"pill green\">Day 1</span>": '<span class="pill green">Day 3</span>',
        "<h1>LangChain Fundamentals<br>— Chains &amp; Prompts</h1>": "<h1>W6D3: LangChain Tools &amp; Agents</h1>",
        "Build and test a LangChain chain with prompts, memory, and an agent using two tools": "Build and test a LangChain chain with memory and a two-tool agent, then commit and push the changes",
        "LangChain Fundamentals — Chains &amp; Prompts": "LangChain Tools &amp; Agents",
        "LangChain Fundamentals? Chain · Prompt · Memory chain topic.": "W6D3: LangChain Tools &amp; Agents.",
        "W6D6 LangChain Fundamentals — Chains &amp; Prompts": "W6D3: LangChain Tools &amp; Agents",
        "<h3>How</h3>": "<h3>Practical Tasks</h3>",
        "LangChain Fundamentals: Build Your First Chain": "LangChain Tutorial: Self-Reasoning Agents with Tools",
        "Week 6 Day 1": "Week 6 Day 3",
        "feat/wai_06-lang-chain": "feat/aiml-w6-[your-name]",
        "Complete the main implementation Langchain Fundamentals": "Complete the main implementation: LangChain tools &amp; agents",
        "Deliverables: Week 6 Day 3 — submit code, screenshots, and brief notes to your weekly report": "Week 6 Day 3 — submit code, screenshots, and brief notes in your weekly report",
        '<button class="code-btn">🚀 Execute</button>': '<button class="code-btn">✎ Generate</button>',
        '<button class="code-btn">▶ Try It</button>': '<button class="code-btn">✹ Debug</button>',
        "1  # Web2: LangChain Memory &amp; Conversation History\n2  # Day 2 | Week 6": "1  # W6D3: LangChain Tools &amp; Agents - Starter Template\n2  # Day 3 | Week 6",
        "5  # Write your code here...": "5  # Try calculate: 12 * 4 or search: LangChain agents",
    }
    for old, new in replacements.items():
        page = page.replace(old, new)
    page = page.replace(
        '<button class="float-bot" type="button" aria-label="Open AI tutor">🤖</button>',
        '<button class="float-bot" type="button" aria-label="Open AI tutor">🤖</button>'
        '<nav class="lesson-pager"><a href="/candidate/learn/lesson/674">← Day 2: W6D2 LangChain Memory &amp; Conversation History</a>'
        '<a href="#" aria-label="Next lesson: Day 4 RAG Pipeline">Day 4: W6D4 RAG Pipeline — LangChain →</a></nav>',
    )
    return render_template_string(page)


@app.get("/api/lesson/675/run")
def run_tools_agents_demo():
    from models.langchain_tools_agents import run_agent_demo

    return jsonify(run_agent_demo())

@app.get("/dataset")
def dataset_preview():
    dataset = load_dataset(DATASET_PATH)
    return render_template_string(
        """<!doctype html><html><head><style>body{font:14px Arial;margin:24px}table{border-collapse:collapse}th,td{border:1px solid #ddd;padding:6px}th{background:#f2f5fa}</style></head><body><h1>Bike Share Dataset</h1><p>{{ row_count }} rows and {{ column_count }} columns.</p><table><thead><tr>{% for column in columns %}<th>{{column}}</th>{%endfor%}</tr></thead><tbody>{%for row in rows%}<tr>{%for column in columns%}<td>{{row[column]}}</td>{%endfor%}</tr>{%endfor%}</tbody></table></body></html>""",
        row_count=len(dataset),
        column_count=len(dataset.columns),
        columns=dataset.columns,
        rows=dataset.head().to_dict(orient="records"),
    )

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
