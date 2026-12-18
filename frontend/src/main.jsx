import React, { createContext, useContext, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Link, Navigate, NavLink, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { api } from './api';
import './styles.css';

const AppContext = createContext(null);
const useApp = () => useContext(AppContext);

const APPROVED_MODELS = new Set([
  'dcnn',
  'densenet201',
  'vgg16',
  'mobilenetv2',
  'alexnet',
  'efficientnetv2',
  'vit',
]);

const STATUS_TEXT = {
  lfs_pointer: 'Not trained',
  missing: 'Not trained',
  size_mismatch: 'File mismatch',
  checksum_mismatch: 'File mismatch',
  unverified: 'Needs verification',
  runtime_missing: 'TensorFlow needed',
  ready: 'Ready',
};

const CHAT_STORAGE_KEY = 'dermavision_chat_v1';
const CHAT_CONSENT_KEY = 'dermavision_chat_consent_v1';
const CHAT_OPEN_KEY = 'dermavision_chat_open_v1';

const pct = (n) => (Number.isFinite(n) ? (n * 100).toFixed(1) + '%' : '—');

function Icon({ name, size = 16 }) {
  const p = {
    width: size,
    height: size,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.8,
    strokeLinecap: 'round',
    strokeLinejoin: 'round',
    'aria-hidden': 'true',
  };
  if (name === 'brand') return <svg {...p}><circle cx="12" cy="12" r="8" /><path d="M12 8v8" /><path d="M8 12h8" /></svg>;
  if (name === 'menu') return <svg {...p}><line x1="3" y1="6" x2="21" y2="6" /><line x1="3" y1="12" x2="21" y2="12" /><line x1="3" y1="18" x2="21" y2="18" /></svg>;
  if (name === 'upload') return <svg {...p}><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><polyline points="17 8 12 3 7 8" /><line x1="12" y1="3" x2="12" y2="15" /></svg>;
  if (name === 'eye') return <svg {...p}><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z" /><circle cx="12" cy="12" r="3" /></svg>;
  if (name === 'eye-off') return <svg {...p}><path d="M17.94 17.94A10.9 10.9 0 0 1 12 19c-7 0-11-7-11-7a21.8 21.8 0 0 1 5.06-5.94" /><path d="M9.9 4.24A10.9 10.9 0 0 1 12 4c7 0 11 7 11 7a21.8 21.8 0 0 1-2.16 3.19" /><line x1="1" y1="1" x2="23" y2="23" /></svg>;
  if (name === 'chat') return <svg {...p}><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" /></svg>;
  if (name === 'minus') return <svg {...p}><line x1="5" y1="12" x2="19" y2="12" /></svg>;
  if (name === 'close') return <svg {...p}><line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" /></svg>;
  return null;
}

const NAV = [
  { to: '/', label: 'Classify' },
  { to: '/models', label: 'Models & Evaluation' },
  { to: '/history', label: 'History' },
];

function StatusTag({ status }) {
  const cls = status === 'ready' ? 'good' : status === 'size_mismatch' || status === 'checksum_mismatch' || status === 'unverified' ? 'warn' : '';
  return <span className={'tag ' + cls}>{STATUS_TEXT[status] || status}</span>;
}

function Loading() {
  return <div className="loading" role="status"><span className="spinner" /> Loading…</div>;
}

function Empty({ title, detail, action }) {
  return (
    <div className="empty">
      <h3>{title}</h3>
      <p>{detail}</p>
      {action}
    </div>
  );
}

function Header() {
  const app = useApp();
  const location = useLocation();
  const navigate = useNavigate();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef(null);

  useEffect(() => {
    setMobileOpen(false);
    setMenuOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    function onClick(e) {
      if (menuRef.current && !menuRef.current.contains(e.target)) setMenuOpen(false);
    }
    document.addEventListener('mousedown', onClick);
    return () => document.removeEventListener('mousedown', onClick);
  }, []);

  async function logout() {
    try {
      await api('/auth/logout', { method: 'POST' });
    } catch {
      // Proceed with local session clear
    }
    app.setUser(null);
    app.setAnalysis(null);
    app.resetChat();
    app.setChatOpen(false);
    setMenuOpen(false);
    navigate('/');
  }

  return (
    <header className="header">
      <div className="header-inner">
        <div className="header-left">
          <button
            type="button"
            className="menu-btn"
            aria-label="Menu"
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((v) => !v)}
          >
            <Icon name="menu" size={18} />
          </button>
          <Link className="brand" to="/">
            <span className="brand-mark"><Icon name="brand" size={17} /></span>
            <span>DermaVision <span>AI</span></span>
          </Link>
          <nav className="nav" aria-label="Main navigation">
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to} end={n.to === '/'} className={({ isActive }) => 'nav-link' + (isActive ? ' active' : '')}>
                {n.label}
              </NavLink>
            ))}
          </nav>
        </div>

        <div className="header-right">
          {app.user ? (
            <div className="account-wrap" ref={menuRef}>
              <button type="button" className="account-btn" aria-expanded={menuOpen} onClick={() => setMenuOpen((v) => !v)}>
                <span className="avatar">{app.user.name.slice(0, 1).toUpperCase()}</span>
                <span className="account-name">{app.user.name}</span>
              </button>
              {menuOpen && (
                <div className="account-menu">
                  <strong>{app.user.name}</strong>
                  <small>{app.user.email}</small>
                  <button type="button" className="btn secondary small full" onClick={logout}>
                    Sign out
                  </button>
                </div>
              )}
            </div>
          ) : (
            <>
              <Link className="btn secondary small" to="/login">Sign in</Link>
              <Link className="btn primary small" to="/register">Register</Link>
            </>
          )}
        </div>
      </div>

      {mobileOpen && (
        <nav className="mobile-drawer" aria-label="Mobile navigation">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.to === '/'} className={({ isActive }) => 'nav-link' + (isActive ? ' active' : '')}>
              {n.label}
            </NavLink>
          ))}
        </nav>
      )}
    </header>
  );
}

function FloatingChat() {
  const app = useApp();
  const [input, setInput] = useState('');
  const feedEndRef = useRef(null);

  const assistantOnline = Boolean(app.data?.status.assistant);

  useEffect(() => {
    if (app.chatOpen) {
      feedEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [app.chatOpen, app.chatMessages.length, app.chatBusy]);

  function handleSend(e) {
    e.preventDefault();
    const text = input.trim();
    if (!text) return;
    if (app.sendChat(text)) setInput('');
  }

  function handleSuggestion(question) {
    if (app.chatBusy || !app.user || !assistantOnline) return;
    if (!app.chatConsent) {
      setInput(question);
      return;
    }
    app.sendChat(question);
  }

  if (!app.chatOpen) {
    return (
      <button
        type="button"
        className="chat-fab"
        aria-label="Open research assistant"
        onClick={() => app.setChatOpen(true)}
      >
        <Icon name="chat" size={17} />
        <span>Assistant</span>
        {(app.chatBusy || app.chatMessages.length > 0) && <span className="chat-dot" aria-hidden="true" />}
      </button>
    );
  }

  return (
    <aside className="chat-widget" aria-label="Research assistant">
      <div className="chat-widget-head">
        <div className="chat-widget-title">
          <span className="brand-mark" style={{ width: 26, height: 26 }}><Icon name="chat" size={14} /></span>
          <div>
            <strong>Research Assistant</strong>
            <small>{assistantOnline ? 'Research & education only' : 'Offline'}</small>
          </div>
        </div>
        <div className="chat-widget-actions">
          {app.chatMessages.length > 0 && (
            <button
              type="button"
              className="btn-link"
              style={{ marginRight: 6, fontSize: 12 }}
              onClick={app.resetChat}
              disabled={app.chatBusy}
            >
              New chat
            </button>
          )}
          <button
            type="button"
            className="chat-icon-btn"
            aria-label="Minimize assistant"
            title="Minimize"
            onClick={() => app.setChatOpen(false)}
          >
            <Icon name="minus" size={15} />
          </button>
          <button
            type="button"
            className="chat-icon-btn"
            aria-label="Close assistant"
            title="Close"
            onClick={() => app.setChatOpen(false)}
          >
            <Icon name="close" size={15} />
          </button>
        </div>
      </div>

      <div className="chat-feed" aria-live="polite">
        {!assistantOnline && (
          <div className="notice warn" style={{ marginBottom: 0 }}>
            <span>The assistant is offline. Check your Gemini settings.</span>
          </div>
        )}

        {app.chatMessages.length === 0 ? (
          <div className="chat-welcome">
            <p>Ask about the 7 models, Grad-CAM, accuracy metrics, or the 1,051-image dataset.</p>
            <div className="suggestions">
              {app.topics.slice(0, 4).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  className="chip"
                  onClick={() => handleSuggestion(t.question)}
                  disabled={app.chatBusy || !app.user || !assistantOnline}
                >
                  {t.question}
                </button>
              ))}
            </div>
          </div>
        ) : (
          app.chatMessages.map((m, idx) => (
            <div key={idx} className={'msg-row ' + m.role}>
              <div className="bubble">{m.content}</div>
              {m.role === 'assistant' && m.sources && m.sources.length > 0 && (
                <div className="cite-list">
                  {m.sources.map((s) => (
                    <span key={s.id} className="cite-pill">[{s.id}] {s.name}</span>
                  ))}
                </div>
              )}
            </div>
          ))
        )}

        {app.chatBusy && (
          <div className="msg-row assistant">
            <div className="bubble">
              <span className="typing">
                <span className="typing-dots"><span /><span /><span /></span>
                Thinking…
              </span>
            </div>
          </div>
        )}
        <div ref={feedEndRef} />
      </div>

      <div className="chat-foot">
        {app.chatError && (
          <div className="notice error" role="alert" style={{ marginBottom: 8, padding: '7px 10px', fontSize: 12 }}>
            <span>{app.chatError}</span>
            {app.canRetryChat && (
              <button
                type="button"
                className="btn secondary small"
                style={{ padding: '3px 9px', fontSize: 11.5 }}
                onClick={app.retryChat}
                disabled={app.chatBusy}
              >
                Retry
              </button>
            )}
          </div>
        )}

        <form className="chat-form" onSubmit={handleSend}>
          <input
            type="text"
            value={input}
            maxLength={1000}
            aria-label="Ask a research question"
            placeholder={app.user ? 'Ask a question…' : 'Sign in to chat'}
            disabled={!app.user || !assistantOnline || app.chatBusy}
            onChange={(e) => setInput(e.target.value)}
          />
          <button
            type="submit"
            className="btn primary small"
            disabled={!input.trim() || !app.chatConsent || app.chatBusy || !app.user || !assistantOnline}
          >
            Send
          </button>
        </form>

        <div className="chat-consent">
          <label className="check">
            <input
              type="checkbox"
              checked={app.chatConsent}
              onChange={(e) => app.setChatConsent(e.target.checked)}
            />
            <span>Use Gemini (no images/personal info sent)</span>
          </label>
          {!app.user && <Link to="/login" onClick={() => app.setChatOpen(false)}>Sign in</Link>}
        </div>
      </div>
    </aside>
  );
}

function Shell() {
  const app = useApp();
  return (
    <div className="shell">
      <a className="skip" href="#main">Skip to content</a>
      <Header />
      <main id="main" className="main">
        {app.error && (
          <div className="notice error" role="alert">
            <span>Could not reach the server: {app.error}</span>
            <button type="button" className="btn secondary small" onClick={app.refresh}>Retry</button>
          </div>
        )}
        <Routes>
          <Route path="/" element={<ClassifyPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/login" element={<AuthPage />} />
          <Route path="/register" element={<AuthPage register />} />
          <Route path="/assistant" element={<Navigate replace to="/" />} />
          <Route path="/dashboard" element={<Navigate replace to="/" />} />
          <Route path="/analysis" element={<Navigate replace to="/" />} />
          <Route path="/explainability" element={<Navigate replace to="/" />} />
          <Route path="/evaluation" element={<Navigate replace to="/models" />} />
          <Route path="/dataset" element={<Navigate replace to="/models" />} />
          <Route path="/settings" element={<Navigate replace to="/" />} />
          <Route
            path="*"
            element={
              <div className="card">
                <Empty
                  title="Page not found"
                  detail="This page does not exist."
                  action={<Link className="btn primary" to="/">Back to Classify</Link>}
                />
              </div>
            }
          />
        </Routes>
      </main>
      <footer className="footer">
        <div className="footer-inner">
          <span><strong>Research &amp; educational use only.</strong> Not a medical diagnosis.</span>
          <span>
            Database: {app.data?.status.database ? 'Connected' : 'Offline'} · Assistant: {app.data?.status.assistant ? 'Ready' : 'Offline'}
          </span>
        </div>
      </footer>
      <FloatingChat />
    </div>
  );
}

function ClassifyPage() {
  const app = useApp();
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [mid, setMid] = useState('');
  const [explain, setExplain] = useState(true);
  const [save, setSave] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [drag, setDrag] = useState(false);
  const fileInput = useRef(null);

  const models = (app.data?.models || []).filter((m) => APPROVED_MODELS.has(m.id));
  const ready = models.filter((m) => m.status === 'ready');
  const selected = models.find((m) => m.id === mid);
  const gradcamOk = selected ? selected.gradcam_supported !== false : true;

  useEffect(() => {
    if (!ready.some((m) => m.id === mid)) setMid(ready[0]?.id || '');
  }, [app.data]);

  useEffect(() => {
    if (selected && selected.gradcam_supported === false && explain) setExplain(false);
  }, [mid]);

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  function pick(f) {
    setError('');
    if (!f) return;
    if (!['image/jpeg', 'image/png'].includes(f.type) && !/\.(jpg|jpeg|png)$/i.test(f.name)) {
      setError('Please choose a JPG or PNG image.');
      return;
    }
    const maxMb = app.data?.status.max_upload_mb || 8;
    if (f.size > maxMb * 1048576) {
      setError(`Image is larger than the ${maxMb} MB limit.`);
      return;
    }
    setFile(f);
    setPreview(URL.createObjectURL(f));
    app.setAnalysis(null);
  }

  function clearFile() {
    setFile(null);
    setPreview('');
    setError('');
    app.setAnalysis(null);
    if (fileInput.current) fileInput.current.value = '';
  }

  async function submit(e) {
    e.preventDefault();
    if (!file || !mid || !app.user) return;
    setBusy(true);
    setError('');
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('model_id', mid);
      form.append('explain', String(gradcamOk && explain));
      form.append('save', String(save));
      const result = await api('/predict', { method: 'POST', body: form });
      const reader = new FileReader();
      reader.onload = () => app.setAnalysis({ result, original: reader.result });
      reader.readAsDataURL(file);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Skin Lesion Classification</h1>
          <p>Upload a skin image, choose a model, and view the prediction.</p>
        </div>
      </div>

      {!app.user && (
        <div className="notice info">
          <span>
            {app.data?.status.database
              ? 'Please sign in to classify images.'
              : 'Database is offline. Sign-in and classification are currently unavailable.'}
          </span>
          {app.data?.status.database && <Link className="btn primary small" to="/login">Sign in</Link>}
        </div>
      )}

      {app.data && ready.length === 0 && (
        <div className="notice warn">
          <span>No trained models are ready yet. Train and import models to enable classification.</span>
          <Link to="/models">Check models →</Link>
        </div>
      )}

      <div className="classify-grid">
        <section className="card">
          <h2 className="card-title">Upload Image</h2>
          <form onSubmit={submit}>
            <input
              type="file"
              ref={fileInput}
              accept="image/jpeg,image/png,.jpg,.jpeg,.png"
              className="visually-hidden"
              onChange={(e) => pick(e.target.files[0])}
            />
            <button
              type="button"
              className={'drop-zone' + (drag ? ' dragging' : '')}
              onClick={() => fileInput.current.click()}
              onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }}
            >
              {preview ? (
                <img src={preview} alt="Selected lesion" />
              ) : (
                <>
                  <Icon name="upload" size={24} />
                  <strong>Choose an image</strong>
                  <small>Drag and drop or click to browse (JPG, PNG)</small>
                </>
              )}
            </button>

            <div className="drop-meta">
              <span>{file ? `${file.name} · ${(file.size / 1024).toFixed(0)} KB` : `Max ${app.data?.status.max_upload_mb || 8} MB`}</span>
              {file && <button type="button" className="btn-link" onClick={clearFile}>Remove</button>}
            </div>

            <label className="field">
              Model
              <select value={mid} onChange={(e) => setMid(e.target.value)}>
                <option value="">Select a model</option>
                {models.map((m) => (
                  <option key={m.id} value={m.id} disabled={m.status !== 'ready'}>
                    {m.name}{m.status !== 'ready' ? ` (${STATUS_TEXT[m.status] || m.status})` : ''}
                  </option>
                ))}
              </select>
            </label>

            <label className={'check' + (!gradcamOk ? ' disabled' : '')}>
              <input type="checkbox" checked={gradcamOk && explain} disabled={!gradcamOk} onChange={(e) => setExplain(e.target.checked)} />
              <span>Show Grad-CAM highlight map{!gradcamOk ? ' (not available for Vision Transformer)' : ''}</span>
            </label>

            <label className="check">
              <input type="checkbox" checked={save} onChange={(e) => setSave(e.target.checked)} />
              <span>Save result to History (image is not stored)</span>
            </label>

            {error && <div className="notice error" role="alert">{error}</div>}

            <button type="submit" className="btn primary full" style={{ marginTop: 10 }} disabled={busy || !file || !mid || !app.user}>
              {busy ? 'Analyzing…' : 'Analyze Image'}
            </button>
          </form>
        </section>

        <section className="card">
          <h2 className="card-title">Result</h2>
          {app.analysis ? (
            <ResultPanel analysis={app.analysis} />
          ) : (
            <Empty
              title="No result yet"
              detail="Upload an image and click Analyze Image to see the prediction and highlight map."
            />
          )}
        </section>
      </div>
    </>
  );
}

function ResultPanel({ analysis }) {
  const { result: r, original } = analysis;
  const [view, setView] = useState('side');
  const [opacity, setOpacity] = useState(65);
  const malignant = String(r.predicted_class).toLowerCase() === 'malignant';

  return (
    <div>
      <div className="result-top">
        <div>
          <span className={'tag ' + (malignant ? 'warn' : 'good')}>Prediction</span>
          <div className="result-class" style={{ marginTop: 6 }}>{r.predicted_class}</div>
          <div className="result-meta">{r.model_name} · {r.latency_ms} ms</div>
        </div>
      </div>

      <div className="scores">
        {Object.entries(r.scores).map(([label, score]) => (
          <div key={label}>
            <div className="score-head">
              <span>{label}</span>
              <strong>{pct(score)}</strong>
            </div>
            <div className="score-track">
              <span className={label.toLowerCase() === 'malignant' ? 'malignant' : ''} style={{ width: `${Math.max(0, Math.min(100, score * 100))}%` }} />
            </div>
          </div>
        ))}
      </div>

      {r.image_properties && (
        <div className="img-info">
          Image: {r.image_properties.width} × {r.image_properties.height} px · Brightness: {r.image_properties.mean_brightness_0_255} / 255
          {r.image_properties.laplacian_variance != null ? ` · Sharpness: ${r.image_properties.laplacian_variance}` : ''}
        </div>
      )}

      <div className="safety-note">For research and educational use only — not a medical diagnosis.</div>

      {r.heatmap ? (
        <div className="gradcam">
          <div className="gradcam-head">
            <h3>Grad-CAM Highlight Map</h3>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
              <div className="tabs">
                <button type="button" className={view === 'side' ? 'active' : ''} onClick={() => setView('side')}>Side by Side</button>
                <button type="button" className={view === 'blend' ? 'active' : ''} onClick={() => setView('blend')}>Blend</button>
              </div>
              <a className="btn secondary small" href={r.heatmap} download="gradcam-overlay.png">Download</a>
            </div>
          </div>

          {view === 'side' ? (
            <div className="two-col">
              <div className="img-box">
                <img src={original} alt="Original skin lesion" />
                <div className="img-cap">Original</div>
              </div>
              <div className="img-box">
                <img src={r.heatmap} alt="Grad-CAM highlight map" />
                <div className="img-cap">Highlight Map</div>
              </div>
            </div>
          ) : (
            <>
              <div className="blend">
                <img src={original} alt="Original skin lesion" />
                <img src={r.heatmap} style={{ opacity: opacity / 100 }} alt="Blended highlight map" />
              </div>
              <div className="slider-row">
                <span>Highlight opacity: <strong>{opacity}%</strong></span>
                <input type="range" min="0" max="100" aria-label="Highlight opacity" value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} />
              </div>
            </>
          )}
          <p className="muted" style={{ marginTop: 8 }}>Highlighted regions show where the model focused.</p>
        </div>
      ) : (
        r.explanation_status === 'unsupported_architecture' && (
          <p className="muted" style={{ marginTop: 12 }}>Grad-CAM highlight maps are not available for Vision Transformer.</p>
        )
      )}
    </div>
  );
}

function ModelsPage() {
  const { data, loading, refresh } = useApp();
  const [tab, setTab] = useState('models');
  const [filter, setFilter] = useState('all');

  if (loading && !data) return <Loading />;

  const models = (data?.models || []).filter((m) => APPROVED_MODELS.has(m.id));
  const shown = models.filter((m) => (filter === 'all' ? true : filter === 'ready' ? m.status === 'ready' : m.status !== 'ready'));
  const readyCount = models.filter((m) => m.status === 'ready').length;

  const evalData = data?.evaluation;
  const experiments = (evalData?.experiments || []).filter((r) => APPROVED_MODELS.has(r.model_id));
  const historical = (evalData?.historical || []).filter((r) =>
    APPROVED_MODELS.has(String(r.model || '').toLowerCase().replace(/[^a-z0-9]/g, ''))
  );
  const dataset = data?.dataset;

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Models &amp; Evaluation</h1>
          <p>Available models, test accuracy, and dataset status.</p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <div className="tabs">
            <button type="button" className={tab === 'models' ? 'active' : ''} onClick={() => setTab('models')}>Models ({models.length})</button>
            <button type="button" className={tab === 'compare' ? 'active' : ''} onClick={() => setTab('compare')}>Comparison</button>
            <button type="button" className={tab === 'dataset' ? 'active' : ''} onClick={() => setTab('dataset')}>Dataset</button>
          </div>
          <button type="button" className="btn secondary small" onClick={refresh}>Refresh</button>
        </div>
      </div>

      {tab === 'models' && (
        <section className="card">
          <div className="toolbar">
            <span><strong>{readyCount}</strong> of <strong>{models.length}</strong> models ready</span>
            <select aria-label="Filter models" value={filter} onChange={(e) => setFilter(e.target.value)} style={{ width: 'auto', minWidth: 130 }}>
              <option value="all">All models</option>
              <option value="ready">Ready</option>
              <option value="unavailable">Not ready</option>
            </select>
          </div>

          <div className="table-wrap" tabIndex={0}>
            <table>
              <thead>
                <tr><th>Model</th><th>Image Size</th><th>Grad-CAM</th><th>Status</th></tr>
              </thead>
              <tbody>
                {shown.map((m) => (
                  <tr key={m.id}>
                    <td><strong>{m.name}</strong></td>
                    <td>{m.input_size?.join(' × ')} px</td>
                    <td>{m.gradcam_supported ? 'Yes' : 'No'}</td>
                    <td><StatusTag status={m.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {tab === 'compare' && (
        <div className="stack">
          <section className="card">
            <h2 className="card-title">Test Results</h2>
            {experiments.length ? (
              <div className="table-wrap" tabIndex={0}>
                <table>
                  <thead>
                    <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr>
                  </thead>
                  <tbody>
                    {experiments.map((r) => (
                      <tr key={r.run_id}>
                        <td><strong>{r.model_id}</strong></td>
                        <td>{pct(r.accuracy)}</td>
                        <td>{pct(r.precision)}</td>
                        <td>{pct(r.recall)}</td>
                        <td>{pct(r.f1)}</td>
                        <td>{pct(r.roc_auc)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="muted">No trained models have been tested yet. Train the prepared 1,051-image dataset and import results to compare performance.</p>
            )}
          </section>

          {experiments.map((r) => (
            <section className="card" key={r.run_id}>
              <h2 className="card-title">{r.model_id} ({r.test_count} test images)</h2>
              <div className="two-col">
                <img className="chart" src={`/api/v1/evaluation/${encodeURIComponent(r.run_id)}/chart/confusion_matrix`} alt={`${r.model_id} confusion matrix`} />
                <img className="chart" src={`/api/v1/evaluation/${encodeURIComponent(r.run_id)}/chart/roc_curve`} alt={`${r.model_id} ROC curve`} />
              </div>
            </section>
          ))}

          <section className="card">
            <h2 className="card-title">Original Baseline Scores</h2>
            <p className="muted" style={{ marginBottom: 12 }}>Recorded in the original project CSV (not independently verified).</p>
            <div className="table-wrap" tabIndex={0}>
              <table>
                <thead><tr><th>Model</th><th>Accuracy</th></tr></thead>
                <tbody>
                  {historical.map((r) => (
                    <tr key={r.model}>
                      <td><strong>{r.model}</strong></td>
                      <td>
                        <div className="bar-cell">
                          <div className="bar-mini"><span style={{ width: `${Math.max(0, Math.min(100, r.accuracy_percent))}%` }} /></div>
                          <strong>{r.accuracy_percent.toFixed(2)}%</strong>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {tab === 'dataset' && (
        <div className="stack">
          <div className="summary-strip">
            <span>Total images: <strong>{dataset?.total?.toLocaleString() ?? '—'}</strong></span>
            <span>Duplicates: <strong>{dataset?.duplicate_groups ?? '—'}</strong></span>
            <span>Invalid files: <strong>{dataset?.invalid_images ?? '—'}</strong></span>
            <span>Status: <strong>{dataset?.training_ready ? 'Ready for training' : 'Not ready'}</strong></span>
          </div>

          <div className="two-col">
            <section className="card">
              <h2 className="card-title">Image Counts</h2>
              <img className="chart" src="/api/v1/charts/dataset" alt="Dataset counts by split" />
            </section>

            <section className="card">
              <h2 className="card-title">Split Summary</h2>
              <div className="table-wrap" tabIndex={0}>
                <table>
                  <thead><tr><th>Split</th><th>Benign</th><th>Malignant</th></tr></thead>
                  <tbody>
                    {Object.entries(dataset?.counts || {}).map(([split, c]) => (
                      <tr key={split}>
                        <td className="capitalize"><strong>{split}</strong></td>
                        <td>{c.benign}</td>
                        <td>{c.malignant}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {dataset && (
                <div className={'notice ' + (dataset.training_ready ? 'good' : 'warn')} style={{ marginTop: 14, marginBottom: 0 }}>
                  <span>
                    {dataset.training_ready
                      ? 'Clean 70/15/15 working copy ready for all 7 models (original files preserved).'
                      : 'Dataset splits are incomplete for training.'}
                  </span>
                </div>
              )}
            </section>
          </div>
        </div>
      )}
    </div>
  );
}

function HistoryPage() {
  const { user } = useApp();
  const [rows, setRows] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!user) return;
    setBusy(true);
    setError('');
    api('/predictions').then(setRows).catch((e) => setError(e.message)).finally(() => setBusy(false));
  }, [user]);

  async function remove(id) {
    if (!window.confirm('Delete this saved result?')) return;
    setError('');
    try {
      await api('/predictions/' + id, { method: 'DELETE' });
      setRows((prev) => prev.filter((r) => r.id !== id));
    } catch (e) {
      setError(e.message);
    }
  }

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>History</h1>
          <p>Your saved classification results. Uploaded images are never stored.</p>
        </div>
      </div>

      <section className="card">
        {!user ? (
          <Empty title="Sign in required" detail="Sign in to see your saved classification history." action={<Link className="btn primary" to="/login">Sign in</Link>} />
        ) : busy ? (
          <Loading />
        ) : (
          <>
            {error && <div className="notice error" role="alert">{error}</div>}
            {rows.length ? (
              <div className="table-wrap" tabIndex={0}>
                <table>
                  <thead><tr><th>Date</th><th>Model</th><th>Prediction</th><th>Confidence</th><th></th></tr></thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.id}>
                        <td>{new Date(r.created_at).toLocaleString()}</td>
                        <td><strong>{r.result.model_name}</strong></td>
                        <td className="capitalize">{r.result.predicted_class}</td>
                        <td>{r.result.scores ? Object.entries(r.result.scores).map(([k, v]) => `${k}: ${pct(v)}`).join(' · ') : '—'}</td>
                        <td><button type="button" className="btn-link danger" onClick={() => remove(r.id)}>Delete</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <Empty title="No saved results" detail="Save a classification result to view it here." action={<Link className="btn primary" to="/">Classify an image</Link>} />
            )}
          </>
        )}
      </section>
    </div>
  );
}

function AuthPage({ register = false }) {
  const app = useApp();
  const navigate = useNavigate();
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPw, setShowPw] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const minPw = app.data?.status.min_password_length ?? 6;

  async function submit(e) {
    e.preventDefault();
    setError('');
    const cleanEmail = email.trim();
    if (register && !name.trim()) {
      setError('Please enter your name.');
      return;
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(cleanEmail)) {
      setError('Please enter a valid email address.');
      return;
    }
    if (!password) {
      setError('Please enter your password.');
      return;
    }
    if (register && password.length < minPw) {
      setError(`Password must be at least ${minPw} characters.`);
      return;
    }

    setBusy(true);
    try {
      if (register) {
        await api('/auth/register', { method: 'POST', body: { name: name.trim(), email: cleanEmail, password } });
        navigate('/login');
      } else {
        app.setUser(await api('/auth/login', { method: 'POST', body: { email: cleanEmail, password } }));
        navigate('/');
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth-wrap">
      <section className="card">
        <h2 className="card-title">{register ? 'Create Account' : 'Sign In'}</h2>
        {!app.data?.status.database && (
          <div className="notice warn"><span>Database is offline. Connect MySQL to sign in.</span></div>
        )}
        <form onSubmit={submit} noValidate>
          {register && (
            <label className="field">
              Name
              <input maxLength={100} value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" />
            </label>
          )}
          <label className="field">
            Email
            <input type="email" maxLength={254} value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" />
          </label>
          <label className="field">
            Password
            <div className="pw-wrap">
              <input
                type={showPw ? 'text' : 'password'}
                maxLength={128}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete={register ? 'new-password' : 'current-password'}
              />
              <button
                type="button"
                className="pw-toggle"
                aria-label={showPw ? 'Hide password' : 'Show password'}
                onClick={() => setShowPw((v) => !v)}
              >
                <Icon name={showPw ? 'eye-off' : 'eye'} size={16} />
              </button>
            </div>
            {register && <small>At least {minPw} characters.</small>}
          </label>
          {error && <div className="notice error" role="alert">{error}</div>}
          <button type="submit" className="btn primary full" disabled={busy || !app.data?.status.database}>
            {busy ? 'Please wait…' : register ? 'Create Account' : 'Sign In'}
          </button>
        </form>
        <p className="muted" style={{ marginTop: 14, textAlign: 'center' }}>
          {register ? <>Already have an account? <Link to="/login">Sign in</Link></> : <>New here? <Link to="/register">Create an account</Link></>}
        </p>
      </section>
    </div>
  );
}

function loadSessionJson(key, fallback) {
  try {
    const raw = sessionStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function App() {
  const [data, setData] = useState(null);
  const [user, setUser] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [topics, setTopics] = useState([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  const [chatOpen, setChatOpen] = useState(() => loadSessionJson(CHAT_OPEN_KEY, false));
  const [chatMessages, setChatMessages] = useState(() => loadSessionJson(CHAT_STORAGE_KEY, []));
  const [chatConsent, setChatConsent] = useState(() => loadSessionJson(CHAT_CONSENT_KEY, true));
  const [chatBusy, setChatBusy] = useState(false);
  const [chatError, setChatError] = useState('');
  const chatEpochRef = useRef(0);
  const chatInFlightRef = useRef(false);

  const canRetryChat =
    !chatBusy &&
    chatMessages.length > 0 &&
    chatMessages[chatMessages.length - 1].role === 'user';

  useEffect(() => {
    try {
      sessionStorage.setItem(CHAT_OPEN_KEY, JSON.stringify(chatOpen));
    } catch {
      // Ignore
    }
  }, [chatOpen]);

  useEffect(() => {
    try {
      sessionStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(chatMessages));
    } catch {
      // Ignore
    }
  }, [chatMessages]);

  useEffect(() => {
    try {
      sessionStorage.setItem(CHAT_CONSENT_KEY, JSON.stringify(chatConsent));
    } catch {
      // Ignore
    }
  }, [chatConsent]);

  function resetChat() {
    chatEpochRef.current += 1;
    chatInFlightRef.current = false;
    setChatMessages([]);
    setChatError('');
    setChatBusy(false);
    try {
      sessionStorage.removeItem(CHAT_STORAGE_KEY);
    } catch {
      // Ignore
    }
  }

  function _dispatchChat(question, priorHistory) {
    const epoch = chatEpochRef.current;
    chatInFlightRef.current = true;
    setChatError('');
    setChatBusy(true);

    api('/assistant/chat', {
      method: 'POST',
      body: { message: question, history: priorHistory, consent: true },
    })
      .then((res) => {
        if (chatEpochRef.current !== epoch) return;
        setChatMessages((prev) => [
          ...prev,
          { role: 'assistant', content: res.answer, sources: res.sources || [] },
        ]);
      })
      .catch((err) => {
        if (chatEpochRef.current !== epoch) return;
        setChatError(err.message);
      })
      .finally(() => {
        chatInFlightRef.current = false;
        if (chatEpochRef.current === epoch) setChatBusy(false);
      });
  }

  function sendChat(text) {
    const clean = (text || '').trim();
    if (!clean || chatBusy || chatInFlightRef.current || !user) return false;
    if (!chatConsent) {
      setChatError('Please check the consent box below first.');
      return false;
    }

    const last = chatMessages[chatMessages.length - 1];
    // If the last message is already this unanswered user prompt (e.g. after a failed request), retry without duplicating.
    if (last && last.role === 'user' && last.content === clean) {
      const priorHistory = chatMessages.slice(0, -1).slice(-8).map((m) => ({ role: m.role, content: m.content }));
      _dispatchChat(clean, priorHistory);
      return true;
    }

    const priorHistory = chatMessages.slice(-8).map((m) => ({ role: m.role, content: m.content }));
    setChatMessages((prev) => [...prev, { role: 'user', content: clean }]);
    _dispatchChat(clean, priorHistory);
    return true;
  }

  function retryChat() {
    if (!canRetryChat || chatBusy || chatInFlightRef.current || !user) return false;
    if (!chatConsent) {
      setChatError('Please check the consent box below first.');
      return false;
    }
    const last = chatMessages[chatMessages.length - 1];
    const priorHistory = chatMessages.slice(0, -1).slice(-8).map((m) => ({ role: m.role, content: m.content }));
    _dispatchChat(last.content, priorHistory);
    return true;
  }

  async function refresh() {
    setLoading(true);
    setError('');
    try {
      const [status, models, dataset, evaluation, topicList] = await Promise.all([
        api('/status'),
        api('/models'),
        api('/datasets'),
        api('/evaluation'),
        api('/assistant/topics').catch(() => []),
      ]);
      setData({ status, models, dataset, evaluation });
      setTopics(topicList);
      if (status.database) {
        api('/auth/me')
          .then(setUser)
          .catch(() => setUser(null));
      } else {
        setUser(null);
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  return (
    <AppContext.Provider
      value={{
        data,
        user,
        setUser,
        analysis,
        setAnalysis,
        topics,
        error,
        loading,
        refresh,
        chatOpen,
        setChatOpen,
        chatMessages,
        chatConsent,
        setChatConsent,
        chatBusy,
        chatError,
        canRetryChat,
        sendChat,
        retryChat,
        resetChat,
      }}
    >
      <BrowserRouter>
        <Shell />
      </BrowserRouter>
    </AppContext.Provider>
  );
}

createRoot(document.getElementById('root')).render(<App />);
