import { useState } from 'react'
import './App.css'
import WelcomePage from './pages/WelcomePage'
import AuthPage from './pages/AuthPage'
import AppPage from './pages/AppPage'

function parseUsername(token) {
  try {
    const payload = JSON.parse(atob(token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/')))
    return payload['http://schemas.xmlsoap.org/ws/2005/05/identity/claims/name'] || payload.sub || ''
  } catch {
    return ''
  }
}

const stored = localStorage.getItem('token')

export default function App() {
  const [page, setPage] = useState(stored ? 'app' : 'welcome')
  const [authMode, setAuthMode] = useState('login')
  const [token, setToken] = useState(stored || '')
  const [username, setUsername] = useState(stored ? parseUsername(stored) : '')

  function handleSuccess(newToken, newUsername) {
    localStorage.setItem('token', newToken)
    setToken(newToken)
    setUsername(newUsername)
    setPage('app')
  }

  function handleLogout() {
    localStorage.removeItem('token')
    setToken('')
    setUsername('')
    setPage('welcome')
  }

  if (page === 'welcome') {
    return (
      <WelcomePage
        onLogin={() => { setAuthMode('login'); setPage('auth') }}
        onRegister={() => { setAuthMode('register'); setPage('auth') }}
      />
    )
  }

  if (page === 'auth') {
    return (
      <AuthPage
        mode={authMode}
        onSuccess={handleSuccess}
        onBack={() => setPage('welcome')}
        onSwitchMode={() => setAuthMode(m => m === 'login' ? 'register' : 'login')}
      />
    )
  }

  return (
    <AppPage
      username={username}
      token={token}
      onLogout={handleLogout}
    />
  )
}
