import { useEffect, useState } from 'react'
import ProtectedImage from './ProtectedImage'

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

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8080'

function formatDate(iso) {
  const d = new Date(iso)
  return d.toLocaleString('ru-RU', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })
}

export default function HistoryModal({ item, token, onClose }) {
  useEffect(() => {
    function onKey(e) { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <button className="modal__close" onClick={onClose}>
          <span className="icon-close" />
        </button>
        <div className="modal__content">
          {item.hasImage && (
            <div className="modal__image-wrap">
              <ProtectedImage
                className="modal__image"
                src={`${API_URL}/history/${item.id}/image`}
                token={token}
                alt={item.fileName}
              />
            </div>
          )}
          <div className="modal__info">
            <div className="modal__meta">
              <span className="history-item__file">{item.fileName}</span>
              <span className="history-item__date">{formatDate(item.createdAt)}</span>
            </div>
            <div className="result-card">
              <div className="result-card__header">
                <div className="result-card__label">Результат</div>
                {item.recognizedText && <CopyButton text={item.recognizedText} />}
              </div>
              <p className="result-card__text">{item.recognizedText || '(текст не распознан)'}</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
