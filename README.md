# Турнир пауков в банке — автономный конвейер Shorts

Два раза в день (08:47 и 18:47 МСК) GitHub Actions:

1. **Собирает метрики** всех роликов младше 72 ч: просмотры, лайки, комментарии (Data API), досмотр и подписки (Analytics API).
2. **Учится**: через 24 ч после публикации ролик получает награду (процентиль среди прошлых), бандит обновляет оценки параметров; Claude считает голоса болельщиков в комментариях и раз в сутки делает разбор (сдвиги параметров, идеи, просьбы зрителей).
3. **Генерирует** следующий бой турнирной сетки (16 бойцов, 15 боёв ≈ неделя), параметры ролика выбирает бандит, 20% — эксперимент.
4. **Загружает** на YouTube, пишет первый комментарий с призывом голосовать.
5. **Коммитит** `data/state.json` — это память канала.

```
config/       channel.yaml (настройки) · param_space.yaml (что оптимизируется) · roster.yaml (бойцы)
src/          main.py (конвейер) · tournament.py · bandit.py · analyst.py (Claude) ·
              youtube_client.py · fight_render.py (ЗАГЛУШКА симуляции) · assets.py (кэш заготовок)
scripts/      get_refresh_token.py
data/         state.json (создаётся автоматически)
```

## Что нужно сделать вам (один раз, ~1–2 часа)

### 1. Канал
Создайте канал YouTube на отдельном аккаунте Google. Оформление: аватар, баннер, описание «Турнир пауков в банке — симуляция, 2 боя в день, голосуй в комментариях».

### 2. Google Cloud
1. https://console.cloud.google.com → новый проект.
2. **APIs & Services → Library**: включить *YouTube Data API v3* и *YouTube Analytics API*.
3. **OAuth consent screen**: тип External, добавить себя в тестовые пользователи, затем **Publish app → In production**. ⚠️ В режиме Testing refresh-токен умирает через 7 дней, и конвейер встанет.
4. **Credentials → Create credentials → OAuth client ID → Desktop app** → скачать JSON как `client_secret.json`.
5. **Аудит API**: подайте заявку на аудит YouTube API Services (форма в документации YouTube Data API). Без аудита ролики, загруженные через API, могут становиться приватными. Пока аудит не пройден — проверяйте статус роликов в Studio.

### 3. Токен
На своём компьютере:
```
pip install google-auth-oauthlib
python scripts/get_refresh_token.py client_secret.json
```
Войдите аккаунтом канала. Скрипт напечатает три значения.

### 4. Claude API
https://console.anthropic.com → API key. Без ключа конвейер работает, но голоса считает по ключевым словам и не делает разбор.

### 5. GitHub
1. Создайте **приватный** репозиторий, залейте эту папку.
2. **Settings → Secrets and variables → Actions**: `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN`, `ANTHROPIC_API_KEY`.
3. **Actions → publish-short → Run workflow** с галочкой *dry_run* — проверить, что ролик собирается (он будет в артефактах запуска).
4. Запуск без галочки — первый ролик уйдёт на канал. Дальше по расписанию.

### 6. Регулярно (5 минут в день)
- Закрепите первый комментарий бота (через API закрепить нельзя).
- Отвечайте на пару комментариев — это сильно поднимает вовлечённость.
- Раз в неделю: `python -m src.main report` (или откройте `data/state.json`) — сетка, оценки параметров, выводы Claude. Идеи из `new_option_ideas` вписывайте в `config/param_space.yaml`.

## Подключение вашей симуляции
Замените тело `render_fight` в `src/fight_render.py`, сохранив сигнатуру: на входе два бойца из `roster.yaml`, бонусы болельщиков, параметры ролика (`hook`, `duration_s`, `music`, `camera`, `ending`), на выходе mp4 9:16 и `{"winner": id, "duration": секунды}`. Модели и текстуры кладите в `cache/` через функции в `assets.py` — они кэшируются между запусками.

## Музыка
Сейчас — синтезированные заглушки. Для канала берите треки из YouTube Audio Library (без претензий по авторским правам) и кладите в `cache/music_<style>.wav`.

## Локальная проверка
```
pip install -r requirements.txt
python -m src.main run --dry-run   # ролик в out/, метрики подделываются
python -m src.main report
```
