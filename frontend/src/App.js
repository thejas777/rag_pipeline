import React, { useEffect, useState } from "react";

const API_BASE_URL = (process.env.REACT_APP_API_BASE_URL || "").replace(/\/$/, "");
const STORAGE_SESSION_KEY = "legal-rag-session-id";
const STORAGE_MESSAGES_KEY = "legal-rag-messages";

function createSessionId() {
  if (window.crypto && window.crypto.randomUUID) {
    return window.crypto.randomUUID();
  }
  return "session-" + Date.now();
}

function getApiUrl(path) {
  return API_BASE_URL ? API_BASE_URL + path : path;
}

function formatSource(citation) {
  return `${citation.title} • ${citation.locator}`;
}

function App() {
  const [sessionId, setSessionId] = useState(() => localStorage.getItem(STORAGE_SESSION_KEY) || createSessionId());
  const [messages, setMessages] = useState(() => {
    const raw = localStorage.getItem(STORAGE_MESSAGES_KEY);
    if (!raw) {
      return [];
    }
    try {
      return JSON.parse(raw);
    } catch (error) {
      return [];
    }
  });
  const [question, setQuestion] = useState("");
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [uploadSummary, setUploadSummary] = useState(null);
  const [uploadError, setUploadError] = useState("");
  const [queryError, setQueryError] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const [isQuerying, setIsQuerying] = useState(false);
  const [stats, setStats] = useState(null);
  const [health, setHealth] = useState("checking");

  useEffect(() => {
    localStorage.setItem(STORAGE_SESSION_KEY, sessionId);
  }, [sessionId]);

  useEffect(() => {
    localStorage.setItem(STORAGE_MESSAGES_KEY, JSON.stringify(messages));
  }, [messages]);

  useEffect(() => {
    void refreshBackendInfo();
  }, []);

  async function refreshBackendInfo() {
    try {
      const [healthResponse, statsResponse] = await Promise.all([
        fetch(getApiUrl("/health")),
        fetch(getApiUrl("/v1/stats")),
      ]);
      setHealth(healthResponse.ok ? "ready" : "unavailable");
      if (statsResponse.ok) {
        setStats(await statsResponse.json());
      }
    } catch (error) {
      setHealth("unavailable");
    }
  }

  async function handleUpload(event) {
    event.preventDefault();
    if (!selectedFiles.length) {
      setUploadError("Choose one or more files before uploading.");
      return;
    }

    setUploadError("");
    setUploadSummary(null);
    setIsUploading(true);

    try {
      const formData = new FormData();
      selectedFiles.forEach((file) => {
        formData.append("files", file);
      });

      const response = await fetch(getApiUrl("/v1/ingest/files"), {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Upload failed.");
      }

      setUploadSummary(data);
      setSelectedFiles([]);
      const input = document.getElementById("file-picker");
      if (input) {
        input.value = "";
      }
      await refreshBackendInfo();
    } catch (error) {
      setUploadError(error.message || "Upload failed.");
    } finally {
      setIsUploading(false);
    }
  }

  async function handleAsk(event) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      return;
    }

    const userMessage = {
      id: "user-" + Date.now(),
      role: "user",
      content: trimmed,
    };

    setMessages((current) => [...current, userMessage]);
    setQuestion("");
    setQueryError("");
    setIsQuerying(true);

    try {
      const response = await fetch(getApiUrl("/v1/query"), {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: trimmed,
          session_id: sessionId,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Query failed.");
      }

      if (data.session_id && data.session_id !== sessionId) {
        setSessionId(data.session_id);
      }

      setMessages((current) => [
        ...current,
        {
          id: "assistant-" + Date.now(),
          role: "assistant",
          content: data.answer,
          citations: data.citations || [],
        },
      ]);
      await refreshBackendInfo();
    } catch (error) {
      setQueryError(error.message || "Query failed.");
    } finally {
      setIsQuerying(false);
    }
  }

  async function handleNewSession() {
    const currentSessionId = sessionId;
    try {
      await fetch(getApiUrl(`/v1/sessions/${currentSessionId}`), {
        method: "DELETE",
      });
    } catch (error) {
    }

    const nextSessionId = createSessionId();
    setSessionId(nextSessionId);
    setMessages([]);
    setQuestion("");
    setQueryError("");
    localStorage.setItem(STORAGE_SESSION_KEY, nextSessionId);
    localStorage.setItem(STORAGE_MESSAGES_KEY, JSON.stringify([]));
    await refreshBackendInfo();
  }

  return (
    <div className="app-shell">
      <div className="ambient ambient-left" />
      <div className="ambient ambient-right" />
      <header className="hero">
        <div>
          <p className="eyebrow">Legal RAG Workspace</p>
          <h1>Upload evidence, ask questions, keep the thread alive.</h1>
          <p className="hero-copy">
            This UI talks to the FastAPI backend, uploads documents for indexing, and keeps one
            chat session memory until you start a new workspace thread.
          </p>
        </div>
        <div className="status-strip">
          <div className="status-card">
            <span>Backend</span>
            <strong>{health}</strong>
          </div>
          <div className="status-card">
            <span>Indexed chunks</span>
            <strong>{stats ? stats.vector_chunks : "..."}</strong>
          </div>
          <div className="status-card">
            <span>Active sessions</span>
            <strong>{stats ? stats.active_sessions : "..."}</strong>
          </div>
        </div>
      </header>

      <main className="workspace-grid">
        <section className="panel upload-panel">
          <div className="panel-header">
            <div>
              <p className="panel-kicker">Ingestion</p>
              <h2>Upload Files</h2>
            </div>
          </div>

          <form onSubmit={handleUpload} className="upload-form">
            <label htmlFor="file-picker" className="dropzone">
              <span className="dropzone-title">Drop files here or browse</span>
              <span className="dropzone-copy">
                Supports PDF, text, docx, csv, and image sources.
              </span>
            </label>
            <input
              id="file-picker"
              type="file"
              multiple
              onChange={(event) => setSelectedFiles(Array.from(event.target.files || []))}
            />

            <div className="file-list">
              {selectedFiles.length ? (
                selectedFiles.map((file) => (
                  <div className="file-pill" key={file.name + file.size}>
                    <span>{file.name}</span>
                    <small>{Math.ceil(file.size / 1024)} KB</small>
                  </div>
                ))
              ) : (
                <p className="muted">No files selected yet.</p>
              )}
            </div>

            <button className="primary-button" type="submit" disabled={isUploading}>
              {isUploading ? "Uploading and indexing..." : "Upload and index"}
            </button>
          </form>

          {uploadError ? <p className="error-text">{uploadError}</p> : null}

          {uploadSummary ? (
            <div className="summary-card">
              <h3>Last ingestion</h3>
              <p>Files seen: {uploadSummary.files_seen}</p>
              <p>Files indexed: {uploadSummary.files_indexed}</p>
              <p>Chunks indexed: {uploadSummary.chunks_indexed}</p>
              {uploadSummary.skipped && uploadSummary.skipped.length ? (
                <div className="skip-list">
                  {uploadSummary.skipped.map((item) => (
                    <p key={item}>{item}</p>
                  ))}
                </div>
              ) : null}
            </div>
          ) : null}
        </section>

        <section className="panel chat-panel">
          <div className="panel-header">
            <div>
              <p className="panel-kicker">Session Memory</p>
              <h2>Ask Questions</h2>
            </div>
            <button className="ghost-button" type="button" onClick={handleNewSession}>
              New session
            </button>
          </div>

          <div className="session-row">
            <span>Session ID</span>
            <code>{sessionId}</code>
          </div>

          <div className="chat-log">
            {messages.length ? (
              messages.map((message) => (
                <article
                  key={message.id}
                  className={message.role === "user" ? "message user-message" : "message assistant-message"}
                >
                  <div className="message-meta">
                    <span>{message.role === "user" ? "You" : "Assistant"}</span>
                  </div>
                  <p>{message.content}</p>
                  {message.citations && message.citations.length ? (
                    <div className="citation-list">
                      {message.citations.map((citation) => (
                        <div className="citation-card" key={citation.citation_id + citation.chunk_id}>
                          <strong>[{citation.citation_id}] {formatSource(citation)}</strong>
                          <p>{citation.excerpt}</p>
                        </div>
                      ))}
                    </div>
                  ) : null}
                </article>
              ))
            ) : (
              <div className="empty-state">
                <h3>No questions yet</h3>
                <p>Upload files, then ask a question. Replies will keep the same session memory until you reset it.</p>
              </div>
            )}
          </div>

          <form onSubmit={handleAsk} className="query-form">
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="Ask about the uploaded documents..."
              rows={4}
            />
            <div className="query-actions">
              <p className="muted">Session memory is stored in the backend for this session ID and mirrored in your browser.</p>
              <button className="primary-button" type="submit" disabled={isQuerying}>
                {isQuerying ? "Thinking..." : "Ask"}
              </button>
            </div>
          </form>

          {queryError ? <p className="error-text">{queryError}</p> : null}
        </section>
      </main>
    </div>
  );
}

export default App;

