#!/usr/bin/env python3
"""
✦ Бот натальных карт ✦
Создаёт персональную натальную карту (картинка + интерпретация)
по имени, дате, времени и городу рождения.
"""

import os
import io
import json
import math
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from datetime import datetime
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ConversationHandler,
    filters,
    ContextTypes,
)
from openai import OpenAI

try:
    from kerykeion import AstrologicalSubject
    KERYKEION_OK = True
except ImportError:
    KERYKEION_OK = False
    logging.warning("kerykeion не установлен — расчёт планет недоступен")

# ─── Логирование ──────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ─── Переменные окружения ─────────────────────────────────────────────────────
BOT_TOKEN    = os.environ["BOT_TOKEN"]
PROXYAPI_KEY = os.environ["PROXYAPI_KEY"]

ai = OpenAI(
    api_key=PROXYAPI_KEY,
    base_url="https://api.proxyapi.ru/openai/v1",
)

# ─── Состояния диалога ────────────────────────────────────────────────────────
S_NAME, S_DATE, S_TIME, S_CITY = range(4)

# ─── Астрологические константы ───────────────────────────────────────────────
SIGNS = [
    ("Ari", "Овен",     "♈", "#FF6B6B"),
    ("Tau", "Телец",    "♉", "#8BC34A"),
    ("Gem", "Близнецы", "♊", "#FFD700"),
    ("Can", "Рак",      "♋", "#87CEEB"),
    ("Leo", "Лев",      "♌", "#FF8C00"),
    ("Vir", "Дева",     "♍", "#90EE90"),
    ("Lib", "Весы",     "♎", "#FFB6C1"),
    ("Sco", "Скорпион", "♏", "#CD5C5C"),
    ("Sag", "Стрелец",  "♐", "#9400D3"),
    ("Cap", "Козерог",  "♑", "#556B2F"),
    ("Aqu", "Водолей",  "♒", "#4169E1"),
    ("Pis", "Рыбы",     "♓", "#20B2AA"),
]
SIGN_MAP = {s[0]: s for s in SIGNS}

PLANET_DATA = {
    "Sun":     ("O",  "Солнце",   "#FFD700"),
    "Moon":    ("C",  "Луна",     "#D0D0D0"),
    "Mercury": ("Me", "Меркурий", "#87CEEB"),
    "Venus":   ("Ve", "Венера",   "#FFB6C1"),
    "Mars":    ("Ma", "Марс",     "#FF5555"),
    "Jupiter": ("Ju", "Юпитер",   "#FFA500"),
    "Saturn":  ("Sa", "Сатурн",   "#A9A982"),
    "Uranus":  ("Ur", "Уран",     "#7FFFD4"),
    "Neptune": ("Ne", "Нептун",   "#6495ED"),
    "Pluto":   ("Pl", "Плутон",   "#9370DB"),
}

PLANET_SYMBOLS = {
    "Sun": "☉", "Moon": "☽", "Mercury": "☿", "Venus": "♀",
    "Mars": "♂", "Jupiter": "♃", "Saturn": "♄",
    "Uranus": "♅", "Neptune": "♆", "Pluto": "♇",
}

ASPECTS = [
    ("Соединение", 0,   8, "#FFD700", "-"),
    ("Оппозиция",  180, 8, "#FF4444", "-"),
    ("Трин",       120, 8, "#4CAF50", "--"),
    ("Квадрат",    90,  7, "#FF6B6B", "-"),
    ("Секстиль",   60,  6, "#64B5F6", "--"),
]


# ─── Геокодирование через GPT ─────────────────────────────────────────────────
def get_city_coords(city: str) -> dict | None:
    """Запрашивает координаты и часовой пояс города у GPT."""
    try:
        resp = ai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": (
                    f"Дай точные координаты и часовой пояс для города: {city}\n"
                    "Ответь ТОЛЬКО JSON, без пояснений:\n"
                    '{"lat": 55.7558, "lng": 37.6173, "tz": "Europe/Moscow", "city": "Москва"}'
                ),
            }],
            max_tokens=120,
            temperature=0,
        )
        text = resp.choices[0].message.content.strip()
        s, e = text.find("{"), text.rfind("}") + 1
        if s >= 0 and e > s:
            return json.loads(text[s:e])
    except Exception as ex:
        logger.error("Геокодирование: %s", ex)
    return None


# ─── Расчёт натальной карты ───────────────────────────────────────────────────
def calc_subject(ud: dict, lat: float, lng: float, tz_str: str):
    if not KERYKEION_OK:
        return None
    try:
        return AstrologicalSubject(
            name=ud["name"],
            year=ud["year"], month=ud["month"], day=ud["day"],
            hour=ud["hour"], minute=ud["minute"],
            lat=lat, lng=lng,
            tz_str=tz_str,
            online=False,
        )
    except TypeError:
        # Совместимость со старыми версиями kerykeion
        return AstrologicalSubject(
            name=ud["name"],
            year=ud["year"], month=ud["month"], day=ud["day"],
            hour=ud["hour"], minute=ud["minute"],
            lat=lat, lng=lng,
            tz_str=tz_str,
        )
    except Exception as ex:
        logger.error("kerykeion: %s", ex)
    return None


def extract_planets(subject) -> list:
    if subject is None:
        return []
    attrs = ["sun", "moon", "mercury", "venus", "mars",
             "jupiter", "saturn", "uranus", "neptune", "pluto"]
    result = []
    for attr in attrs:
        try:
            p = getattr(subject, attr)
            sym, ru, color = PLANET_DATA.get(p.name, ("?", p.name, "#FFF"))
            symbol = PLANET_SYMBOLS.get(p.name, sym)
            result.append({
                "name_en": p.name,
                "name_ru": ru,
                "symbol": symbol,
                "short": sym,
                "abs_pos": float(p.abs_pos),
                "sign": p.sign,
                "pos": float(p.position),
                "color": color,
                "retro": bool(getattr(p, "retrograde", False)),
            })
        except Exception as ex:
            logger.debug("Планета %s: %s", attr, ex)
    return result


def extract_houses(subject) -> list:
    if subject is None:
        return [i * 30.0 for i in range(12)]
    # Пробуем houses_list сначала
    try:
        if hasattr(subject, "houses_list") and subject.houses_list:
            return [float(h.abs_pos) for h in subject.houses_list]
    except Exception:
        pass
    # Затем именованные атрибуты
    names = [
        "first_house", "second_house", "third_house", "fourth_house",
        "fifth_house", "sixth_house", "seventh_house", "eighth_house",
        "ninth_house", "tenth_house", "eleventh_house", "twelfth_house",
    ]
    result = []
    for i, n in enumerate(names):
        try:
            result.append(float(getattr(subject, n).abs_pos))
        except Exception:
            result.append(float(i * 30))
    return result


# ─── Рисование карты ──────────────────────────────────────────────────────────
def _xy(abs_pos: float, r: float) -> tuple:
    """Астрологический угол → координаты XY.
    Овен (0°) — слева, знаки идут против часовой стрелки.
    """
    a = math.radians(180.0 - abs_pos)
    return r * math.cos(a), r * math.sin(a)


def draw_natal_chart(subject, planets: list, houses: list, info: dict) -> bytes:
    """Рисует натальную карту и возвращает PNG-байты."""
    plt.rcParams["font.family"] = "DejaVu Sans"

    BG    = "#0D1117"
    GOLD  = "#FFD700"
    SILV  = "#A0A0B0"

    fig, ax = plt.subplots(figsize=(11, 11), facecolor=BG)
    ax.set_aspect("equal")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.60, 1.60)
    ax.axis("off")

    # Радиусы
    R_OUT = 1.38
    R_ZOD = 1.18
    R_HOU = 0.95
    R_PLN = 0.79
    R_INN = 0.52

    # ── Фоновые круги ─────────────────────────────────────────────
    for r, c, lw in [(R_OUT, GOLD, 2.5), (R_ZOD, SILV, 1.2),
                     (R_HOU, "#4A5568", 1.0), (R_INN, "#4A5568", 1.0)]:
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color=c, lw=lw, zorder=5))

    # ── Зодиакальные секторы ──────────────────────────────────────
    for i, (abbr, name_ru, sym, color) in enumerate(SIGNS):
        a0, a1 = i * 30, (i + 1) * 30
        thetas = np.linspace(math.radians(180 - a0), math.radians(180 - a1), 30)
        xo = R_OUT * np.cos(thetas);  yo = R_OUT * np.sin(thetas)
        xi = R_ZOD * np.cos(thetas[::-1]); yi = R_ZOD * np.sin(thetas[::-1])
        ax.add_patch(plt.Polygon(
            list(zip(np.concatenate([xo, xi]), np.concatenate([yo, yi]))),
            facecolor=color + "28", edgecolor=color + "80", lw=0.5, zorder=2,
        ))

        # Символ знака по центру сектора
        mx, my = _xy(a0 + 15, (R_OUT + R_ZOD) / 2)
        ax.text(mx, my, sym, ha="center", va="center",
                fontsize=15, color="white", fontweight="bold", zorder=8)

        # Разделительная линия
        lx = [_xy(a0, R_ZOD)[0], _xy(a0, R_OUT)[0]]
        ly = [_xy(a0, R_ZOD)[1], _xy(a0, R_OUT)[1]]
        ax.plot(lx, ly, color=SILV + "50", lw=0.6, zorder=4)

    # ── Дома ──────────────────────────────────────────────────────
    for i, h_pos in enumerate(houses):
        is_axis = i in (0, 3, 6, 9)
        lx = [_xy(h_pos, R_INN)[0], _xy(h_pos, R_HOU)[0]]
        ly = [_xy(h_pos, R_INN)[1], _xy(h_pos, R_HOU)[1]]
        ax.plot(lx, ly,
                color=GOLD if is_axis else SILV + "55",
                lw=1.5 if is_axis else 0.7, zorder=4)

        # Номер дома
        next_pos = houses[(i + 1) % 12]
        if next_pos < h_pos:
            next_pos += 360
        mid = (h_pos + next_pos) / 2
        hx, hy = _xy(mid, (R_HOU + R_INN) / 2)
        ax.text(hx, hy, str(i + 1), ha="center", va="center",
                fontsize=7.5, color=SILV, alpha=0.8, zorder=6)

    # ── Аспекты ───────────────────────────────────────────────────
    for idx, p1 in enumerate(planets):
        for p2 in planets[idx + 1:]:
            diff = abs(p1["abs_pos"] - p2["abs_pos"])
            if diff > 180:
                diff = 360 - diff
            for _, angle, orb, color, ls in ASPECTS:
                if abs(diff - angle) <= orb:
                    x1, y1 = _xy(p1["abs_pos"], R_INN)
                    x2, y2 = _xy(p2["abs_pos"], R_INN)
                    ax.plot([x1, x2], [y1, y2],
                            color=color, lw=0.7, alpha=0.4, ls=ls, zorder=3)

    # ── Планеты ───────────────────────────────────────────────────
    placed: list[tuple[float, float]] = []
    for p in planets:
        deg = p["abs_pos"]
        r   = R_PLN
        # Простое разрешение коллизий по радиусу
        for pd, pr in placed:
            diff = abs(deg - pd)
            if diff > 180:
                diff = 360 - diff
            if diff < 9:
                r = max(r, pr + 0.10)
        placed.append((deg, r))

        px, py = _xy(deg, r)
        # Тонкая линия от кольца домов к планете
        rx, ry = _xy(deg, R_HOU)
        ax.plot([rx, px], [ry, py],
                color=p["color"] + "55", lw=0.6, zorder=5)

        # Символ + ретро
        label = p["symbol"]
        if p.get("retro"):
            label += "R"
        ax.text(px, py, label, ha="center", va="center",
                fontsize=13, color=p["color"], fontweight="bold", zorder=10)

    # ── Центральный круг с информацией ────────────────────────────
    ax.add_patch(plt.Circle((0, 0), R_INN - 0.02,
                             facecolor=BG, edgecolor="#4A5568", lw=0.8, zorder=1))
    ax.text(0,  0.22, "Натальная карта", ha="center", va="center",
            fontsize=9.5, color=GOLD, fontweight="bold", zorder=20)
    ax.text(0,  0.07, info.get("name", ""), ha="center", va="center",
            fontsize=12, color="white", fontweight="bold", zorder=20)
    ax.text(0, -0.07, info.get("date", "") + "  " + info.get("time", ""),
            ha="center", va="center", fontsize=8, color=SILV, zorder=20)
    ax.text(0, -0.19, info.get("city", ""), ha="center", va="center",
            fontsize=8, color=SILV + "AA", zorder=20)

    # ── Легенда аспектов ──────────────────────────────────────────
    lx0, ly0 = -1.50, -1.50
    ax.text(lx0, ly0 + 0.09, "Аспекты:", fontsize=7, color=SILV)
    for j, (name, _, _, color, ls) in enumerate(ASPECTS):
        xs = lx0 + j * 0.62
        ax.plot([xs, xs + 0.18], [ly0 - 0.04, ly0 - 0.04],
                color=color, lw=1.5, ls=ls)
        ax.text(xs + 0.09, ly0 - 0.14, name, fontsize=5.5,
                color=color, ha="center")

    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    buf.seek(0)
    plt.close(fig)
    return buf.read()


# ─── ИИ-интерпретация ─────────────────────────────────────────────────────────
def generate_interpretation(info: dict, planets: list) -> str:
    """Генерирует текстовую интерпретацию натальной карты."""
    lines = ""
    for p in planets:
        s = SIGN_MAP.get(p["sign"])
        sign_ru = s[1] if s else p["sign"]
        retro = " (ретроградный)" if p.get("retro") else ""
        lines += f"• {p['name_ru']}: {sign_ru} {p['pos']:.1f}°{retro}\n"

    prompt = f"""Ты опытный астролог. Составь интерпретацию натальной карты на русском языке.

Данные:
Имя: {info['name']}
Дата рождения: {info['date']} в {info['time']}
Город рождения: {info['city']}

Планетарные позиции:
{lines}

Напиши интерпретацию строго по этой структуре:

🌟 *Солнечный знак*
[2–3 предложения об основном характере и сильных сторонах]

🌙 *Лунный знак*
[2–3 предложения об эмоциональном мире, интуиции, внутреннем «я»]

⬆️ *Ключевые темы карты*
— [тема 1 с кратким пояснением]
— [тема 2 с кратким пояснением]
— [тема 3 с кратким пояснением]

🎯 *Жизненное предназначение*
[2–3 предложения о главных задачах и направлении развития]

✨ *Личное пожелание*
[1–2 тёплых, вдохновляющих предложения персонально для {info['name']}]

Тон: тёплый, конкретный, вдохновляющий. Акцент на потенциале."""

    try:
        resp = ai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=900,
            temperature=0.75,
        )
        return resp.choices[0].message.content.strip()
    except Exception as ex:
        logger.error("Интерпретация: %s", ex)
        return "Интерпретация временно недоступна. Попробуй позже /start"


# ─── Обработчики Telegram ─────────────────────────────────────────────────────
async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "✦ *Добро пожаловать в бот натальных карт!*\n\n"
        "Я составлю твою личную натальную карту — "
        "астрологический портрет на момент рождения.\n\n"
        "Ты получишь:\n"
        "🗺 Красивую схему карты\n"
        "📝 Персональную интерпретацию от ИИ-астролога\n\n"
        "Начнём! Скажи мне своё *имя*:",
        parse_mode="Markdown",
    )
    return S_NAME


async def on_name(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    name = update.message.text.strip()
    if len(name) < 2:
        await update.message.reply_text(
            "Пожалуйста, введи настоящее имя (минимум 2 буквы):"
        )
        return S_NAME
    ctx.user_data["name"] = name
    await update.message.reply_text(
        f"Прекрасно, *{name}*! ✨\n\n"
        "Теперь введи *дату рождения* в формате ДД.ММ.ГГГГ\n"
        "_Пример: 15.06.1990_",
        parse_mode="Markdown",
    )
    return S_DATE


async def on_date(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    dt = None
    for fmt in ["%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d"]:
        try:
            dt = datetime.strptime(text, fmt)
            break
        except ValueError:
            pass
    if not dt or not (1900 <= dt.year <= 2015):
        await update.message.reply_text(
            "Не могу распознать дату 😕\n"
            "Введи в формате ДД.ММ.ГГГГ, например: 15.06.1990"
        )
        return S_DATE
    ctx.user_data.update({
        "date": text, "year": dt.year, "month": dt.month, "day": dt.day
    })
    await update.message.reply_text(
        "Отлично! 📅\n\n"
        "Введи *время рождения* в формате ЧЧ:ММ\n"
        "_Пример: 14:30_\n\n"
        "_(Если время неизвестно — напиши 12:00)_",
        parse_mode="Markdown",
    )
    return S_TIME


async def on_time(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    t = None
    for fmt in ["%H:%M", "%H.%M", "%H %M"]:
        try:
            t = datetime.strptime(text, fmt)
            break
        except ValueError:
            pass
    if not t:
        await update.message.reply_text(
            "Не могу распознать время 😕\n"
            "Введи в формате ЧЧ:ММ, например: 14:30"
        )
        return S_TIME
    ctx.user_data.update({"time": text, "hour": t.hour, "minute": t.minute})
    await update.message.reply_text(
        "Почти готово! ⏰\n\n"
        "Последнее — *город рождения*:\n"
        "_Например: Москва, Санкт-Петербург, Алматы, Киев, Берлин_",
        parse_mode="Markdown",
    )
    return S_CITY


async def on_city(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    city = update.message.text.strip()
    ctx.user_data["city"] = city
    ud = ctx.user_data

    status = await update.message.reply_text("✦ Составляю твою натальную карту... ⏳")

    try:
        await status.edit_text("🌍 Определяю координаты города...")
        coords = get_city_coords(city)
        if not coords:
            await status.edit_text(
                "❌ Не удалось найти город.\n"
                "Попробуй написать название по-другому\n"
                "(или по-английски, например: Moscow):"
            )
            return S_CITY

        await status.edit_text("⭐ Рассчитываю позиции планет...")
        subject = calc_subject(ud, coords["lat"], coords["lng"], coords["tz"])
        planets  = extract_planets(subject)
        houses   = extract_houses(subject)

        info = {
            "name": ud["name"],
            "date": ud["date"],
            "time": ud["time"],
            "city": coords.get("city", city),
        }

        await status.edit_text("🎨 Рисую натальную карту...")
        png = draw_natal_chart(subject, planets, houses, info)

        await status.edit_text("✍️ Пишу интерпретацию...")
        interpretation = generate_interpretation(info, planets)

        await status.delete()

        # 1. Картинка карты
        await update.message.reply_photo(
            photo=png,
            caption=(
                f"✦ *Натальная карта {ud['name']}*\n"
                f"📅 {ud['date']} в {ud['time']}\n"
                f"📍 {info['city']}"
            ),
            parse_mode="Markdown",
        )

        # 2. Таблица планет
        if planets:
            table = "📊 *Положения планет:*\n\n"
            for p in planets:
                s = SIGN_MAP.get(p["sign"])
                sign_ru = s[1] if s else p["sign"]
                retro = " ᴿ" if p.get("retro") else ""
                table += f"{p['symbol']}  {p['name_ru']}: *{sign_ru}* {p['pos']:.0f}°{retro}\n"
            await update.message.reply_text(table, parse_mode="Markdown")

        # 3. Интерпретация
        await update.message.reply_text(
            f"✨ *Интерпретация натальной карты*\n\n{interpretation}",
            parse_mode="Markdown",
        )

        await update.message.reply_text(
            "Хочешь составить карту для кого-то ещё? Напиши /start 🔮"
        )

    except Exception as ex:
        logger.error("on_city error: %s", ex, exc_info=True)
        try:
            await status.edit_text(
                "❌ Что-то пошло не так. Попробуй ещё раз: /start"
            )
        except Exception:
            pass

    return ConversationHandler.END


async def cmd_cancel(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Создание карты отменено. Напиши /start чтобы начать заново."
    )
    return ConversationHandler.END


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🔮 *Бот натальных карт*\n\n"
        "Я создаю персональную натальную карту по:\n"
        "• Имени\n"
        "• Дате рождения\n"
        "• Времени рождения\n"
        "• Городу рождения\n\n"
        "Команды:\n"
        "/start — создать новую карту\n"
        "/cancel — отменить текущий процесс\n"
        "/help — эта справка",
        parse_mode="Markdown",
    )


# ─── Запуск ───────────────────────────────────────────────────────────────────
def main():
    app = Application.builder().token(BOT_TOKEN).build()

    conv = ConversationHandler(
        entry_points=[CommandHandler("start", cmd_start)],
        states={
            S_NAME: [MessageHandler(filters.TEXT & ~filters.COMMAND, on_name)],
            S_DATE: [MessageHandler(filters.TEXT & ~filters.COMMAND, on_date)],
            S_TIME: [MessageHandler(filters.TEXT & ~filters.COMMAND, on_time)],
            S_CITY: [MessageHandler(filters.TEXT & ~filters.COMMAND, on_city)],
        },
        fallbacks=[CommandHandler("cancel", cmd_cancel)],
    )

    app.add_handler(conv)
    app.add_handler(CommandHandler("help", cmd_help))

    logger.info("✦ Бот натальных карт запущен!")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
