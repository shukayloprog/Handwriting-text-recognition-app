"""
Постобработка распознанного текста.

Стратегия:
  1. Явные замены из corrections.txt — всегда, независимо от уверенности.
  2. Автокоррекция через pyspellchecker (частотный словарь русского языка) —
     только для слов которых нет в словаре.
"""

from pathlib import Path

from spellchecker import SpellChecker

_spell = SpellChecker(language='ru')
_CORRECTIONS_PATH = Path(__file__).parent / "corrections.txt"


def _load_corrections() -> dict:
    """Читает corrections.txt: явные замены (wrong=correct) и
    пользовательский словарь (секция #words:) для spell checker."""
    corrections: dict = {}
    custom_words: list[str] = []

    if not _CORRECTIONS_PATH.exists():
        return corrections

    in_words_section = False
    with open(_CORRECTIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#words:"):
                in_words_section = True
                continue
            if line.startswith("#"):
                in_words_section = False
                continue
            if in_words_section:
                custom_words.extend(w.lower() for w in line.split() if w)
            elif "=" in line:
                wrong, correct = line.split("=", 1)
                corrections[wrong.strip().lower()] = correct.strip()

    if custom_words:
        _spell.word_frequency.load_words(custom_words)

    return corrections


_corrections = _load_corrections()


def _auto_correct(word: str) -> str:
    """Исправляет слово через частотный словарь pyspellchecker."""
    # Отделяем ведущую и хвостовую пунктуацию ("привет," → "привет" + ",")
    prefix = ""
    suffix = ""
    core = word
    while core and not core[0].isalpha():
        prefix += core[0]
        core = core[1:]
    while core and not core[-1].isalpha():
        suffix = core[-1] + suffix
        core = core[:-1]

    if not core:
        return word

    # Числа и аббревиатуры не трогаем
    if core.isdigit() or (len(core) > 1 and core.isupper()):
        return word

    w_lower = core.lower()

    # Если слово есть в словаре — не трогаем.
    # Исключение: одиночные заглавные буквы (OCR-шум) — приводим к строчным.
    if _spell.known([w_lower]):
        if len(core) == 1 and core[0].isupper():
            return prefix + w_lower + suffix
        return word

    # Ищем исправление
    correction = _spell.correction(w_lower)
    if correction is None or correction == w_lower:
        return word

    # Восстанавливаем регистр и пунктуацию.
    # Одиночные заглавные буквы — скорее всего OCR-шум (р→я), не капитализируем.
    capitalize = core[0].isupper() and len(core) > 1
    corrected = (correction[0].upper() + correction[1:]) if capitalize else correction
    return prefix + corrected + suffix


def correct_text(words: list[tuple[str, float]]) -> str:
    """
    Принимает список (слово, уверенность), возвращает исправленную строку.
    """
    result = []
    for word, _confidence in words:
        # Модель может выдать несколько слов через пробел (если нарезка плохая)
        # — обрабатываем каждый токен отдельно
        tokens = word.split()
        if not tokens:
            continue

        corrected_tokens = []
        for token in tokens:
            # 1. Явная замена — всегда (пустая строка = удалить токен)
            fixed = _corrections.get(token.lower())
            if fixed is not None:
                if fixed:
                    corrected_tokens.append(fixed)
            else:
                # 2. Автокоррекция через частотный словарь
                corrected_tokens.append(_auto_correct(token))

        result.append(" ".join(corrected_tokens))

    return " ".join(result)
