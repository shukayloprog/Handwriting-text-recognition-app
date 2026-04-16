import Footer from '../components/Footer'

export default function WelcomePage({ onLogin, onRegister }) {
  return (
    <div className="welcome">
      <div className="welcome__inner">
        <h1 className="welcome__title">
          <span className="welcome__title-line">Handwriting</span>
          <span className="welcome__title-line">Recognition</span>
        </h1>

        <p className="welcome__subtitle">
          Загрузите фотографию рукописного текста —&nbsp;
          нейросеть распознает написанное на русском языке за секунды.
        </p>

        <div className="welcome__actions">
          <button className="btn btn--primary" onClick={onLogin}>
            Войти
          </button>
          <button className="btn btn--outline" onClick={onRegister}>
            Зарегистрироваться
          </button>
        </div>
      </div>

      <div className="welcome__decor" aria-hidden="true">
        <span className="welcome__decor-text">HWR</span>
      </div>

      <Footer />
    </div>
  )
}
