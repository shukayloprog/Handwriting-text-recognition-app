import { useState } from 'react'
import Footer from '../components/Footer'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8080'

function validatePassword(pwd) {
  if (pwd.length < 8) return 'Минимум 8 символов'
  if (/\s/.test(pwd)) return 'Пробелы недопустимы'
  if (!/[a-zA-Zа-яА-ЯёЁ]/.test(pwd)) return 'Должна быть хотя бы одна буква'
  if (!/[0-9]/.test(pwd)) return 'Должна быть хотя бы одна цифра'
  return null
}

export default function AuthPage({ mode, onSuccess, onBack, onSwitchMode }) {
  const isLogin = mode === 'login'
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [pwdError, setPwdError] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  function handlePasswordChange(e) {
    const val = e.target.value
    setPassword(val)
    if (!isLogin && val) setPwdError(validatePassword(val))
    else setPwdError(null)
  }

  async function handleSubmit(e) {
    e.preventDefault()
    setError(null)

    if (!isLogin) {
      const err = validatePassword(password)
      if (err) { setPwdError(err); return }
    }

    setLoading(true)
    try {
      const endpoint = isLogin ? '/auth/login' : '/auth/register'
      const res = await fetch(`${API_URL}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password }),
      })

      if (res.status === 401) { setError('Неверный логин или пароль'); return }
      if (res.status === 409) { setError('Пользователь уже существует'); return }
      if (!res.ok) { setError('Ошибка сервера'); return }

      const data = await res.json()
      onSuccess(data.token, data.username)
    } catch {
      setError('Нет соединения с сервером')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="auth">
      <div className="auth__card">
        <button className="auth__back" onClick={onBack}>
          <span className="icon-arrow-left" />
          Назад
        </button>

        <h2 className="auth__title">{isLogin ? 'Вход' : 'Регистрация'}</h2>
        <div className="auth__title-bar" />

        <form className="auth__form" onSubmit={handleSubmit}>
          <div className="field">
            <label className="field__label">Имя пользователя</label>
            <input
              className="field__input"
              type="text"
              value={username}
              onChange={e => setUsername(e.target.value)}
              placeholder="username"
              required
              autoFocus
            />
          </div>
          <div className="field">
            <label className="field__label">Пароль</label>
            <input
              className={`field__input${pwdError ? ' field__input--error' : ''}`}
              type="password"
              value={password}
              onChange={handlePasswordChange}
              placeholder="••••••••"
              required
            />
            {pwdError && <span className="field__hint field__hint--error">{pwdError}</span>}
            {!isLogin && !pwdError && (
              <span className="field__hint">Мин. 8 символов, буквы и цифры обязательны</span>
            )}
          </div>

          {error && <div className="auth__error">{error}</div>}

          <button className="btn btn--primary btn--full auth__submit" type="submit" disabled={loading || !!pwdError}>
            {loading ? 'Загрузка...' : isLogin ? 'Войти' : 'Зарегистрироваться'}
          </button>
        </form>

        <p className="auth__switch">
          {isLogin ? 'Нет аккаунта?' : 'Уже есть аккаунт?'}{' '}
          <button className="auth__switch-btn" onClick={onSwitchMode}>
            {isLogin ? 'Зарегистрироваться' : 'Войти'}
          </button>
        </p>
      </div>
      <Footer />
    </div>
  )
}
