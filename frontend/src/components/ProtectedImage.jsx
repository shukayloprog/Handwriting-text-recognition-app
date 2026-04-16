import { useState, useEffect } from 'react'

export default function ProtectedImage({ src, token, alt, className }) {
  const [objectUrl, setObjectUrl] = useState(null)

  useEffect(() => {
    let url = null
    fetch(src, { headers: { Authorization: `Bearer ${token}` } })
      .then(r => r.ok ? r.blob() : null)
      .then(blob => {
        if (!blob) return
        url = URL.createObjectURL(blob)
        setObjectUrl(url)
      })
      .catch(() => {})
    return () => { if (url) URL.revokeObjectURL(url) }
  }, [src, token])

  if (!objectUrl) return null
  return <img src={objectUrl} alt={alt} className={className} loading="lazy" />
}
