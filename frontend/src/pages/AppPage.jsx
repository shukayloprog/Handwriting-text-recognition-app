import { useState, useEffect, useCallback } from 'react'
import Footer from '../components/Footer'
import ProtectedImage from '../components/ProtectedImage'
import HistoryModal from '../components/HistoryModal'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8080'

function formatDate(iso) {
  const d = new Date(iso)
  return d.toLocaleString('ru-RU', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })
}

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false)
  async function handleCopy() {
    await navigator.clipboard.writeText(text)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }
  return (
    <button className={`btn-copy${copied ? ' btn-copy--done' : ''}`} onClick={handleCopy} title="Копировать">
      {copied ? <span className="icon-check" /> : <span className="icon-copy" />}
    </button>
  )
}

export default function AppPage({ username, token, onLogout }) {
  const [tab, setTab] = useState('recognize')
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [selectedItem, setSelectedItem] = useState(null)

  const fetchHistory = useCallback(async () => {
    setHistoryLoading(true)
    try {
      const res = await fetch(`${API_URL}/history`, {
        headers: { Authorization: `Bearer ${token}` },
      })
      if (res.ok) setHistory(await res.json())
    } finally {
      setHistoryLoading(false)
    }
  }, [token])

  useEffect(() => {
    if (tab === 'history') fetchHistory()
  }, [tab, fetchHistory])

  function applyFile(selected) {
    if (!selected) return
    setFile(selected)
    setPreview(URL.createObjectURL(selected))
    setResult(null)
    setError(null)
  }

  function handleFileChange(e) { applyFile(e.target.files[0]) }

  function handleDragOver(e) { e.preventDefault(); setDragging(true) }
  function handleDragLeave(e) { e.preventDefault(); setDragging(false) }
  function handleDrop(e) {
    e.preventDefault()
    setDragging(false)
    applyFile(e.dataTransfer.files[0])
  }

  async function handleRecognize() {
    if (!file) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const formData = new FormData()
      formData.append('file', file)
      const res = await fetch(`${API_URL}/recognize`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
        body: formData,
      })
      if (res.status === 401) { setError('Сессия истекла, войдите снова'); onLogout(); return }
      if (!res.ok) throw new Error(`Ошибка сервера: ${res.status}`)
      const data = await res.json()
      setResult(data.text)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function handleDelete(e, id) {
    e.stopPropagation()
    await fetch(`${API_URL}/history/${id}`, {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${token}` },
    })
    setHistory(h => h.filter(i => i.id !== id))
    if (selectedItem?.id === id) setSelectedItem(null)
  }

  return (
    <div className="app-layout">
      <header className="app-header">
        <div className="app-header__logo">
          <div className="app-header__mark">HW</div>
          <span>Recognition</span>
        </div>
        <div className="app-header__user">
          <span className="app-header__username">{username}</span>
          <button className="btn btn--ghost" onClick={onLogout}>Выйти</button>
        </div>
      </header>

      <main className="app-main">
        <div className="container">
          <div className="tabs">
            <button className={`tab${tab === 'recognize' ? ' tab--active' : ''}`} onClick={() => setTab('recognize')}>
              Распознать
            </button>
            <button className={`tab${tab === 'history' ? ' tab--active' : ''}`} onClick={() => setTab('history')}>
              История {history.length > 0 && <span className="tab-badge">{history.length}</span>}
            </button>
          </div>

          {tab === 'recognize' && (
            <div className="tab-panel">
              <div
                className={`upload-area${dragging ? ' upload-area--drag' : ''}`}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
              >
                <input type="file" accept="image/*" id="file-input" onChange={handleFileChange} />
                <label htmlFor="file-input" className="upload-label">
                  {dragging ? (
                    <>
                      <div className="upload-label__icon">↓</div>
                      <span className="upload-label__title">Отпустите файл</span>
                    </>
                  ) : file ? (
                    <>
                      <div className="upload-label__icon">✓</div>
                      <span className="upload-label__title">{file.name}</span>
                    </>
                  ) : (
                    <>
                      <div className="upload-label__icon">↑</div>
                      <span className="upload-label__title">Загрузите изображение</span>
                      <span className="upload-label__sub">перетащите или нажмите для выбора</span>
                    </>
                  )}
                </label>
              </div>

              {preview && (
                <div className={`preview${loading ? ' preview--loading' : ''}`}>
                  <img src={preview} alt="Предпросмотр" />
                  {loading && (
                    <div className="preview__scanning">
                      <span className="preview__scanning-text">Распознавание...</span>
                    </div>
                  )}
                </div>
              )}

              <button className="btn btn--primary btn--lg btn--full" onClick={handleRecognize} disabled={!file || loading}>
                {loading ? <><div className="spinner spinner--sm" /> Распознаётся...</> : 'Распознать'}
              </button>

              {error && <div className="alert alert--error">{error}</div>}

              {result !== null && (
                <div className="result-card">
                  <div className="result-card__header">
                    <div className="result-card__label">Результат</div>
                    {result && <CopyButton text={result} />}
                  </div>
                  <p className="result-card__text">{result || '(текст не распознан)'}</p>
                </div>
              )}
            </div>
          )}

          {tab === 'history' && (
            <div className="history tab-panel">
              {historyLoading && (
                <div className="history__loading">
                  <div className="spinner" />
                </div>
              )}
              {!historyLoading && history.length === 0 && (
                <p className="history__empty">История пуста</p>
              )}
              {!historyLoading && history.map((item, index) => (
                <div
                  className="history-item"
                  key={item.id}
                  onClick={() => setSelectedItem(item)}
                  style={{ animationDelay: `${index * 0.07}s` }}
                >
                  {item.hasImage && (
                    <ProtectedImage
                      className="history-item__img"
                      src={`${API_URL}/history/${item.id}/image`}
                      token={token}
                      alt={item.fileName}
                    />
                  )}
                  <div className="history-item__body">
                    <div className="history-item__meta">
                      <span className="history-item__file">{item.fileName}</span>
                      <span className="history-item__date">{formatDate(item.createdAt)}</span>
                    </div>
                    <p className="history-item__text">{item.recognizedText || '(текст не распознан)'}</p>
                  </div>
                  <div className="history-item__actions" onClick={e => e.stopPropagation()}>
                    {item.recognizedText && <CopyButton text={item.recognizedText} />}
                    <button className="btn-delete" onClick={e => handleDelete(e, item.id)} title="Удалить">
                      <svg width="14" height="15" viewBox="0 0 14 15" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                        <polyline points="1,3.5 13,3.5" />
                        <path d="M3.5 3.5V13a.5.5 0 0 0 .5.5h6a.5.5 0 0 0 .5-.5V3.5" />
                        <path d="M5 3.5V2a.5.5 0 0 1 .5-.5h3a.5.5 0 0 1 .5.5v1.5" />
                        <line x1="5.5" y1="6.5" x2="5.5" y2="10.5" />
                        <line x1="8.5" y1="6.5" x2="8.5" y2="10.5" />
                      </svg>
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </main>

      {selectedItem && (
        <HistoryModal item={selectedItem} token={token} onClose={() => setSelectedItem(null)} />
      )}

      <Footer />
    </div>
  )
}
