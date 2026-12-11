# Method R: rule code (regular expressions, Python)

Exploratory research profiling; not a diagnostic tool. Features 1–12 (v2.3 helpers and v3.0 scales) and features 13–15. Patterns match generic Russian word stems and short generic phrases; no report text or identifiers are included. The Method C instruction is in ../instructions/.

## Метод R — код правил

### Признаки 1–12

```python
from __future__ import annotations

import re


YES, NO, UNK = "Да", "Нет", "Неизвестно"
SECTIONS = ["sec_play", "sec_language", "sec_social", "sec_rrb", "sec_other"]
RRB = ["sec_rrb", "sec_other"]

FEATURES = ["eye_contact", "response_to_name", "joint_attention", "pretend_play", "friendships",
            "movements_mannerisms", "interests", "sensory", "anxiety"]


def rx(p: str) -> re.Pattern:
    return re.compile(p, re.I)


def sentences(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


# Общая фраза «стереотипные формы поведения отсутствовали / не наблюдались …»
GLOBAL_NO_RRB = rx(r"стереотипн\w*\s+(форм\w*\s+)?поведени\w*[^.]*?(отсутств|не\s+наблюд|не\s+(были\s+)?замеч|"
                   r"не\s+выявл|не\s+обнаруж|не\s+отмеч)|(не\s+наблюдал\w*|отсутствовал\w*)\s+стереотипн")
NEG = r"(?:\bне\b|\bни\b|отсутств|\bбез\b|\bнет\b)"


class Rule:
    """Набор шаблонов признака: atypical → Да, typical → Нет; scope — в каких разделах искать;
    trigger — предложение должно упоминать признак; ignore — фрагменты, которые вырезаются до анализа."""

    def __init__(self, trigger, atypical, typical=None, scope=SECTIONS, ignore=None, clause_level=False):
        self.trigger, self.atypical, self.typical = rx(trigger), rx(atypical), rx(typical) if typical else None
        self.scope, self.ignore, self.clause_level = scope, rx(ignore) if ignore else None, clause_level

    def units(self, s: str) -> list[str]:
        if self.ignore:
            s = self.ignore.sub(" ", s)
        if not self.clause_level:
            return [s]
        return [c for c in re.split(r"[;,]|\s+но\s+|\s+а\s+", s) if c.strip()]

    def judge(self, sec: dict[str, str]) -> list[tuple[str, str]]:
        out = []
        for col in self.scope:
            for s in sentences(sec.get(col, "")):
                for u in self.units(s):
                    if not self.trigger.search(u):
                        continue
                    if self.atypical.search(u):
                        out.append((YES, s))
                    elif self.typical is not None and self.typical.search(u):
                        out.append((NO, s))
        return out


RULES: dict[str, list[Rule]] = {
    "eye_contact": [
        Rule(r"глазн\w*\s+контакт|контакт\w*\s+глаз|взгляд",
             r"слабо|не\s*устойчив|неустойчив|непостоян|нестабильн|ограничен|отсутств|кратковрем|мимол[её]т|избега|редк|"
             r"не\s+смотр|не\s+устанавл|сквозь|периферич|не\s+поднима|в\s+пол|не\s+использ",
             r"модулирован|устойчив|постоян|адекватн|гибк|хорош",
             scope=SECTIONS, ignore=r"перенос\w*\s+взгляд\w*(\s+на\s+(не[её]|игрушк\w*))?|по\s+взгляду|"
                                    r"ориентируясь[^,.]*взгляд\w*|просьб\w*\s+переносом\s+взгляда[^.]*"),
        # координация взгляда с действиями / просьбами
        Rule(r"координ\w*[^.]{0,40}взгляд|взгляд\w*[^.]{0,30}координ",
             r"отсутств|\bне\s+координ|\bбез\s+(постоянн\w*\s+)?координ|не\s+всегда|непостоян",
             r"присутств|координировал", clause_level=True),
        Rule(r"просьб\w*\s+переносом\s+взгляда", r"\bне\s+сопровожд|не\s+всегда", r"сопровожд"),
    ],
    "response_to_name": [
        Rule(r"на\s+(сво[её]\s+)?имя|по\s+имени",
             r"отсутств|не\s+появ|не\s+реагир|не\s+отклик|не\s+отзыв|не\s+оборач|"
             r"(со?|на)\s*([2-9]|втор|трет|четв|пят|шест)\w*\s+раз|после\s+(прикосн|щекотк|того|произнесени|слов)|"
             r"звала?\s+(мама|папа)|на\s+(маму|папу|голос\s+мам)|когда\s+(мама|папа|родител)|мама\s+\w*\s*позвал|"
             r"не\s+сразу|непостоян|изредка|только\s+после",
             r"с\s*1\s*-?\w*\s+раз|с\s+первого|сразу|присутствовал|появил\w*"),
    ],
    "joint_attention": [
        Rule(r"указательн\w*\s+жест|указыва\w*|указал",
             r"отсутств|не\s+использ|не\s+указ|близко\s+расположенн|без\s+(постоянн\w*\s+)?координ|"
             r"не\s+координ|прикаса|нечетк|изредка|не\s+всегда|нечаст|редко|половин|только\s+(\d|один|одн)|"
             r"в\s+одних\s+случаях|стучал",
             r"присутств|указывал|использовал", scope=SECTIONS,
             ignore=r"после\s+(указани\w*|указательн\w*)[^.]*|\+\s*указательн\w*\s+жест"),
        Rule(r"показыв\w*|показал\w*", r"\bне\s+показ|никому\s+не|не\s+привлекал",
             r"показывал\w*\s+(маме|интервьюер|предмет|игрушк)|показал\w*\s+(маме|интервьюер)"),
        Rule(r"не\s+привлекал\w*\s+внимани\w*\s+к\s+предмет", r"."),
        # ответ на совместное внимание (интерактивная игрушка)
        Rule(r"интерактивн\w*\s+игрушк|внимание\s+на\s+игрушк",
             r"после\s+(е[её]\s+)?включени|не\s+обратил|нет\s+реакци|не\s+посмотр|не\s+отреагир|"
             r"указани\w*|указательн\w*|пальц",
             r"перенос\w*\s+взгляд|по\s+взгляд|ориентируясь"),
    ],
    "pretend_play": [
        Rule(r"понарошку|символическ\w*|заместител\w*|воображ\w*|разыгр\w*",
             r"отсутств|не\s+вовлек|не\s+поддерж|не\s+всегда|убегал|только\s+по\s+подраж|не\s+использ|"
             r"однообраз|не\s+разыгр|не\s+имитир|отказ|не\s+присоедин|не\s+играл|частичн|в\s+как\w*\s*[-–]?\s*то\s+степени|"
             r"подсказк|по\s+модел|по\s+просьб|не\s+помогал|не\s+корм|не\s+пои|выкидывал|не\s+начал|не\s+было|\bнет\b",
             r"присутств|поддерживал|творческ|изобретательн|использовал\w*\s+(предмет|заместител)|"
             r"спонтанно\s+(вовлек|присоедин|игра)",
             ignore=r"[^,.]*оценить\s+не\s+удал\w*[^,.]*|функциональн\w*\s+имитаци\w*\s+присутств\w*|"
                    r"использовал\w*\s+[^.]*жест\w*[^.]*"),
    ],
    "friendships": [
        Rule(r"дружб|друз|друг\w*\s+дет|сверстник|одноклассник|одногрупп",
             r"не\s+проявл|не\s+понима|не\s+полностью|не\s+совсем|слабо|трудн|никогда\s+не\s+было|"
             r"нет\s+друз|не\s+помнит|не\s+отвечал|ограничен|не\s+дружит|избега|частичн|не\s+пытается",
             r"проявлял\w*\s+понимание|есть\s+друз|дружит|понимал\w*\s+свою\s+роль"),
    ],
    "movements_mannerisms": [
        Rule(r".", r"кружил|кружени|раскачивал\w*|раскачивани\w*\s+(на\s+стул|тел|туловищ|вперед|из\s+стороны)|(махал|взмахив|размахив)\w*\s+(кист|рук)|"
                   r"крутил\w*\s+(пальц|кист|рук)|кручени\w*\s+(перед\s+лицом\s+)?кист|шевелил\w*\s+пальц|"
                   r"на\s+цыпочк|пальцами\s+одной\s+руки|перебирал\w*\s+пальц|тряс\w*\s+(рук|кист)|"
                   r"стереотипн\w*\s+движ|характерн\w*\s+движени\w*(?![^.]*отсутств)|вытягивал\w*\s+(указательн\w*\s+)?палец|"
                   r"сжимал\w*\s+и\s+разжимал|бегал\w*\s+взад|взад[\s-]+вперед|прыгал\w*\s+на\s+месте|"
                   r"бил\w*\s+себя|битье\s+себя|ударял\w*\s+себя|барабан\w*",
             scope=SECTIONS, ignore=r"использовал\w*\s+[^.]*?жест\w*[^.]*|«[^»]*»|помахал\w*[^,.]*"),
    ],
    "interests": [
        Rule(r".", r"(повышенн|сильн|ограниченн|необычн|чрезмерн|выраженн|постоянн|особ)\w*\s+интерес|"
                   r"интерес\w*\s+к\s+(?!игрушкам\b)|заинтересован|в\s+ряд|выстраив|колес|открывал\w*\s+и\s+закрывал|"
                   r"вновь\s+и\s+вновь|снова\s+и\s+снова|повторяющ\w*|стереотипн\w*\s+(игр|повтор|действ)|ритуал|"
                   r"не\s+мог\s+оторваться|настаивал|тряс\w*\s+(предмет|игрушк)",
             scope=RRB),
        Rule(r".", r"вновь\s+и\s+вновь|снова\s+и\s+снова|выстраивал|в\s+ряд|кручени\w*\s+колес|крутил\w*\s+колес|"
                   r"смотрел\w*\s+на\s+(движени|вращени)", scope=["sec_play", "sec_language", "sec_social"]),
    ],
    "sensory": [
        # «в рот» без облизывания/покусывания не считается (инструкция v2.3, п. 4.8; в Модуле 1 ADOS-2 не учитывается)
        Rule(r".", r"нюхал|обнюх|принюх|облизыв|\bлизал|\bлиж|кусал|покусыв|грыз|губами|языком|"
                   r"рассматрив\w*\s+(вблизи|под\s+углом|боков|близко)|боковым\s+зрением|"
                   r"закрыва\w*\s+уши|уши\s+закрыв|на\s+звук|злил\w*\s+на\s+звук|звук\w*\s+(раздраж|пуга|злил)|"
                   r"тактильн|щупал|тер(ся|лась)|потерся|потерлась|смотрел\w*\s+на\s+(движени|вращени)|"
                   r"перед\s+глазами|сенсорн|звуковым\s+сопровожден|интерес\w*\s+к\s+(звук|музык)|"
                   r"проводил\w*\s+по\s+[^.]*пальц|царапал",
             r"сенсорн\w*[^.]*(отсутств|не\s+наблюд)",
             ignore=r"понюхать\s+цвет\w*|(понюхать|попить|покормить)[^,.)]*|"
                    r"в\s+рот\s+(интервьюер|мам|пап|взросл|кукл)\w*|(интервьюер|мам|пап)\w*\s+в\s+рот|рот\w*\s+кукл\w*"),
    ],
    "anxiety": [
        Rule(r".", r"тревог|тревожн|страх|испуг|боял|опасал|застыл|насторож|напуган|пугал",
             r"тревог\w*\s+(не\s+наблюд|отсутств)|без\s+(страха|тревог)|спокойн\w*\s+отнес",
             ignore=r"(не\s+боял\w*|без\s+страха|тревог\w*\s+не\s+наблюд\w*|тревог\w*\s+отсутств\w*)|"
                    # разговор об эмоциях и пересказ картинок — не наблюдаемая тревога
                    r"^.*(описыв|описать|сообща|рассказ|вопрос|понимани|разговор|адресовал)\w*.*(эмоци|чувств).*$|"
                    r"^\s*при\s+составлени\w*\s+рассказ.*$|^.*(персонаж|описа\w*\s+проявлени|смог\s+описать).*$"),
    ],
}


def extract(row: dict) -> dict:
    sec = {c: row.get(c) if isinstance(row.get(c), str) else "" for c in SECTIONS}
    out = {"report_id": row["report_id"]}
    for f in FEATURES:
        hits = [h for rule in RULES[f] for h in rule.judge(sec)]
        # общая фраза об отсутствии стереотипий → «Нет» для движений и интересов (см. инструкцию, п. 4.6–4.7)
        if f in ("movements_mannerisms", "interests"):
            for col in RRB:
                for s in sentences(sec[col]):
                    if GLOBAL_NO_RRB.search(s):
                        hits.append((NO, s))
        yes = [s for lab, s in hits if lab == YES]
        no = [s for lab, s in hits if lab == NO]
        if yes:
            out[f], ev = YES, yes[0]
        elif no:
            out[f], ev = NO, no[0]
        else:
            out[f], ev = UNK, ""
        out[f + "_evidence"] = ev
    return out


# ---------------------------------------------------------------------------------------------------------------
# Шкала инструкции v2.3: 0 / 1 / 2 / Неизвестно (реакция на имя — 0 / 1 / 2 / 3 / Неизвестно).
# Уровень «Да» → 1 или 2 по словам-подсказкам всех найденных предложений (берётся наибольший).
# Разработано и проверено только на заключениях вне валидационной выборки.
# ---------------------------------------------------------------------------------------------------------------
STRONG = {
    "eye_contact": rx(r"слабо\s*модулир|отсутств|избега|сквозь|не\s+сопровожд|не\s+поддерживал|не\s+смотр|в\s+пол"
                      r"|трудно\s+поймать|надо\s+ловить|специально|намерен|не\s+устанавлива"),
    "joint_attention": rx(r"отсутств|никому|не\s+показ|не\s+указ|не\s+обратил|после\s+(е[её]\s+)?включени|близко|прикаса"
                          r"|не\s+привлекал|нет\s+реакци|не\s+использ"),
    "pretend_play": rx(r"отсутств|не\s+вовлек|не\s+участв|не\s+умеет|убегал|не\s+играл|никак|по\s+модел|по\s+примеру"
                       r"|подсказ|по\s+просьб|не\s+воспринима|не\s+имитир|не\s+присоедин|не\s+начал|не\s+было"),
    "friendships": rx(r"нет\s+друз|никогда|не\s+проявл|не\s+понима|не\s+дружит|избега"),
    # D2: отчётливые движения кистей/пальцев, кружение, сложные движения тела — уже «2»
    "movements_mannerisms": rx(r"кист|пальц|кружил|кружени|взмах|махал|махи|тряс|цыпочк|носочк|раскачивал|ладон|дрож"),
    "interests": rx(r"сильн|постоянн|все\s+время|зациклен|плач|крик|протест|трудно\s+переключ|тяжело|настойчив|навязчив"
                    r"|значительн|дистресс|не\s+выпуска|снова\s+и\s+снова|вновь\s+и\s+вновь|на\s+протяжении"),
    "sensory": rx(r"часто|разн\w+\s+предмет|все\s+игрушки|длительно|постоянно|многократно|различн"),
    "anxiety": rx(r"выраженн|высок|всего\s+обследов|на\s+протяжении|постоянн|сильн|крайне|несколько\s+раз|заметн"),
}
WEAK_OVERRIDE = rx(r"не\s+(сильно|столь|очень)\s+выражен|слабо\s+выражен")  # «не сильно выражены» → 1 даже при «кистях»
# признаки, где несколько разных эпизодов сами по себе дают «2»
MULTI_EPISODE = {"sensory", "anxiety"}

PARENT = r"(мам|пап|отц|отец|родител|бабушк|дедушк|тет|дяд)"
NAME_SENT = rx(r"на\s+(сво[её]\s+)?имя|по\s+имени|реакци\w*\s+появил|отозвал|откликнул|отзывал|оклик|обернул")
MAIN_NAME = rx(r"реакци\w*\s+(на\s+(сво[её]\s+)?имя|появил)")
QUOTE = re.compile(r"[«\"“„]([^»\"”“]{1,60})[»\"”“]")


def _familiar_words(t: str) -> bool:
    """В кавычках не только имя: «…, на!», «…, смотри!», «Гулять», «Доча!» — отклик на знакомые слова."""
    for m in QUOTE.finditer(t):
        before = t[max(0, m.start() - 25):m.start()].lower()
        if (re.search(r"(ответил|откликн|воскликн|вокализ|сказал\w*)\s*:?\s*$", before)
                and not re.search(PARENT + r"\w*\s+сказал", t[max(0, m.start() - 40):m.start()].lower())):
            continue  # в кавычках слова самого ребёнка («ответил «Что?»»), а не стимул
        rest = re.sub(r"\[(РЕБЁНОК|ИМЯ)\]|[^\w]|\d", "", m.group(1))
        if rest:
            return True
    return False


def name_level(sents: list[str]) -> tuple[str, str]:
    """Реакция на имя 0–3 (инструкция v2.3, п. 4.2). Решает главное предложение «Реакция на имя …»."""
    ss = [s for s in sents if NAME_SENT.search(s)]
    if not ss:
        return UNK, ""
    main = [s for s in ss if MAIN_NAME.search(s)]
    ev = (main or ss)[0]
    t = ev.lower()
    no_resp = re.search(r"отсутств|не\s+появил\w*(?!\s+с\s*1)|не\s+было|нет\s+реакци|не\s+реагир"
                        r"|не\s+отклик|не\s+отзыв|не\s+отозв|ни\s+на\s+один", t)
    other_stim = _familiar_words(ev) or re.search(
        r"после\s+(слов|щекот|прикосн|поцел|произнесени|долг|жест)|пел[аи]?\b|песн|цокан|щекот|прикосн|поцел"
        r"|(?<!не\s)отозвал|(?<!не\s)откликнул|обернул|отзывал\w*\s+во\s+время|знаком|при\s+слов"
        r"|поворачивал|повернул\w*[^.]*но\s+не|через\s+некоторое\s+время|физическ", t)
    no_coord = re.search(r"не\s+координир|без\s+координац|не\s+посмотрел|не\s+смотрел", t)
    m = re.search(r"(?:с|со|на)\s*(\d+|перв|втор|трет|четв|пят|шест)\w*[\s-]*(?:раз|зов|попыт|оклик|обращ)", t)
    n = None
    if m:
        w = m.group(1)
        n = int(w) if w.isdigit() else {"перв": 1, "втор": 2, "трет": 3, "четв": 4, "пят": 5, "шест": 6}[w]
    parent = re.search(PARENT, t) and ("интервьюер" not in t or no_resp)
    if other_stim or (n is not None and n >= 5) or (no_coord and not no_resp):
        return "2", ev
    if no_resp:
        return ("1" if parent and n is not None and n <= 2 else "3"), ev
    if n is None:
        return ("1" if parent else UNK), ev
    if parent:
        return ("1" if n <= 2 else "2"), ev
    return ("0" if n <= 2 else "1"), ev


# ---------------------------------------------------------------------------------------------------------------
# Шкалы инструкции v3.0: 12 признаков, уровни согласованы с пунктами ADOS-2 Модуля 1 (feature_schema.py).
# Совместное внимание разделено: указательный жест (A7), показывание (B9), инициирование (B10), реакция (B11).
# Реакции отвращения (закрывает уши и т.п.) — в повторяющемся поведении (D4), а не в сенсорике (D1).
# Общее правило: при сомнении между соседними уровнями — меньший. Разработано только на dev-заключениях.
# ---------------------------------------------------------------------------------------------------------------
V3_FEATURES = ["eye_contact", "response_to_name", "pointing", "showing", "ja_initiation", "ja_response",
               "pretend_play", "friendships", "movements_mannerisms", "interests", "sensory", "anxiety"]

INTERVIEWER_POINT = (r"после\s+(указани\w*|указательн\w*)[^.]*|\+\s*указательн\w*\s+жест\w*|"
                     r"указани\w*\s+(на\s+не[её]\s+)?пальц\w*")
POINT_SENT = rx(r"указательн\w*\s+(жест|пальц)|указыва\w*|указал\w*")
POINT_ABSENT = rx(r"указательн\w*\s+жест\w*\s+(\w+\s+)?(отсутств|не\s+(использ|показ|наблюд))|не\s+указыва|не\s+указал|"
                  r"не\s+использует\s+указательн|указательн\w*\s+жест\w*\s+не\s+")
POINT_CLOSE = rx(r"близко|прикаса|касаясь|дотрагива")
POINT_NOCOORD = rx(r"без\s+(постоянн\w*\s+)?координ|не\s+координ|координаци\w*\s+(со\s+взглядом\s+)?отсутств|"
                   r"не\s+сочетал|не\s+сопровожд|без\s+(переноса\s+)?взгляд")
POINT_COORD = rx(r"координ\w*\s+(со?\s+)?взгляд|переключ\w*\s+взгляд|перенос\w*\s+взгляд|смотр\w*\s+то\s+на|"
                 r"с\s+координаци|координируя\s+взгляд")
POINT_PARTIAL = rx(r"(один|1)\s+раз|нестабильн|непостоян|не\s+всегда|половин|слабо\s*модулир|нечетк|нечётк|редко|изредка|"
                   r"(два|2)\s+раза|только\s+на\s+человек|на\s+себя")


def _sents(sec: dict, cols=SECTIONS) -> list[str]:
    return [s for c in cols for s in sentences(sec[c])]


def pointing_level(ss: list[str]) -> tuple[str, str]:
    """A7: 0 — указывает с координацией взгляда; 1 — ограниченно; 2 — только близко/касаясь без взгляда; 3 — нет."""
    best, ev = None, ""
    for s in ss:
        u = re.sub(INTERVIEWER_POINT, " ", s, flags=re.I)
        u = re.sub(r"показывал\w*\s+указательн\w*", "указывал", u, flags=re.I)
        if not POINT_SENT.search(u):
            continue
        if POINT_ABSENT.search(u):
            lev = 3
        elif POINT_CLOSE.search(u):
            lev = 1 if POINT_COORD.search(u) and not POINT_NOCOORD.search(u) else 2
        elif POINT_NOCOORD.search(u) or POINT_PARTIAL.search(u):
            lev = 1
        elif re.search(r"указательн\w*\s+жест\w*\s+(присутств|использ)|указывал|указал|указательным\s+(жестом|пальцем)",
                       u, re.I):
            lev = 0
        else:
            continue
        if best is None or lev > best:
            best, ev = lev, s
    return (UNK, "") if best is None else (str(best), ev)


SHOW_SENT = rx(r"показыв\w*|показал\w*")
SHOW_NOT = rx(r"(не|ни)\s+показ|никому\s+(\w+\s+)?не\s+показ|показыва\w*\s+(\w+\s+)?(только\s+)?при\s+(необходим|помощ|нужд)|"
              r"не\s+показал")
SHOW_PART = rx(r"непоследовательн|(один|1)\s+раз|в\s+одном\s+случае|редко|изредка|не\s+координ|без\s+координ|"
               r"не\s+сопровожд")
SHOW_YES = rx(r"показ\w*\s+(\w+\s+){0,3}(маме|папе|отцу|интервьюер\w*|родител\w*|всем|бабушк\w*|брат\w*|сестр\w*)")
SHOW_IGNORE = (r"показыва\w*\s+(так\s+)?(радость|страх|удовольств|недовольств|эмоци)\w*|показыва\w*\s+указательн\w*[^,.]*|"
               r"показ\w*\s+на\s+[^,.]*|показ\w*\s+жест\w*[^,.]*|показ\w*\s+взгляд\w*|показ\w*\s+действи\w*[^,.]*")


def showing_level(ss: list[str]) -> tuple[str, str]:
    """B9: 0 — показывает со взглядом; 1 — непоследовательно / один раз; 2 — не показывает."""
    best, ev = None, ""
    for s in ss:
        u = re.sub(SHOW_IGNORE, " ", s, flags=re.I)
        if not SHOW_SENT.search(u) or re.search(r"демонстрац", u, re.I):
            continue
        if SHOW_NOT.search(u):
            lev = 2
        elif SHOW_PART.search(u):
            lev = 1
        elif SHOW_YES.search(u) or re.search(r"предмет\w*\s+(и\s+игрушк\w*\s+)?показыва", u, re.I):
            lev = 0
        else:
            continue
        if best is None or lev > best:
            best, ev = lev, s
    return (UNK, "") if best is None else (str(best), ev)


JAI_NOT = rx(r"не\s+привлек\w*\s+(\w+\s+){0,3}внимани\w*|внимани\w*\s+(\w+\s+){0,3}не\s+привлека|"
             r"пыта\w*\s+(\w+\s+)?сам\w*\s+достать|сам\w*\s+пыта\w*\s+достать|ничь[её]\s+внимани\w*\s+не\s+привлек|"
             r"никак\s+не\s+привлека")
JAI_YES = rx(r"привлек\w*\s+(\w+\s+){0,4}внимани\w*\s+[^.]*(к\s+(предмет|игрушк|объект|час|сво\w*\s+интерес|интересующ|"
             r"материал)|на\s+(интересующ|предмет|игрушк))|внимани\w*\s+[^.]{0,40}к\s+[^.]*вне\s+(е[её]|его|их)?\s*досягаем")
JAI_PART = rx(r"иногда|половин|чаще\s+пыта|(один|1)\s+раз|без\s+координ|не\s+координ|не\s+сопровожд|косвенно|изредка|редк|"
              r"непостоян")


JAI_EFFECTIVE = rx(r"эффективно\s+использовал\w*[^.]*(инициатив|внимани)|инициатив\w*\s+(соответствовал\w*\s+контекст|"
                   r"проявлял\w*\s+с\s+помощью)")
JAI_ATTEMPT = rx(r"(пытал\w*|предпринимал\w*\s+(некоторые\s+)?попытки)\s+(\w+\s+){0,2}(привлечь|получить)\s+(\w+\s+){0,3}"
                 r"внимани|привлекал\w*\s+внимани\w*\s+(мамы|папы|родител|интервьюер)\w*(?![^.]*(когда|только)[^.]*прос)|"
                 r"проявляет\s+инициатив|нечасто\s+привлекал|частые\s+попытки\s+привлечь")
JAI_RARE = rx(r"редки\w*\s+попытк|только\s+когда\s+что[\s-]+то\s+прос|в\s+основном\s+во\s+время\s+просьб")
JAI_LIMITED = rx(r"инициатив\w*\s+(\w+\s+){0,2}(отсутств|не\s+проявл|ограничен|лишены|не\s+соответств|были\s+скудн|скудн|"
                 r"ограничивал|связаны\s+с\s+област)|инициатив\w*\s+не\s+было")


def ja_initiation_level(ss: list[str]) -> tuple[str, str]:
    """B10: 0 — привлекает внимание к далёким предметам со взглядом; 1 — без координации / разово; 2 — не привлекает."""
    best, ev = None, ""
    for s in ss:
        if JAI_YES.search(s) and not re.search(r"\bне\s+привлек", s, re.I):
            lev = 1 if JAI_PART.search(s) else 0
        elif JAI_NOT.search(s) and re.search(r"предмет|досягаем|игрушк|час|достать|жестами", s, re.I):
            lev = 2
        else:
            continue
        if best is None or lev > best:
            best, ev = lev, s
    if best is not None and best < 2:
        return str(best), ev
    # инструкция 3.1: иначе — по описанию социальных инициатив (конец раздела «Социальное взаимодействие»)
    for s in ss:
        if JAI_EFFECTIVE.search(s):
            return ("1" if re.search(r"ограничен", s, re.I) else "0"), s
    for s in ss:
        if JAI_ATTEMPT.search(s) and not JAI_RARE.search(s):
            return "1", s
    for s in ss:
        if JAI_LIMITED.search(s) or JAI_RARE.search(s):
            return "2", s
    return (UNK, "") if best is None else (str(best), ev)


JAR_SENT = rx(r"интерактивн\w*\s+игрушк|обратил\w*\s+внимани\w*\s+на\s+(собач|игрушк)")


def ja_response_level(ss: list[str]) -> tuple[str, str]:
    """B11: 0 — по взгляду взрослого; 1 — после указания; 2 — после включения; 3 — не посмотрел и после включения."""
    for s in ss:
        if not JAR_SENT.search(s):
            continue
        t = s.lower()
        # инструкция 3.2: указал любой взрослый (в т.ч. родитель) и ребёнок посмотрел → 1
        if (re.search(r"(мам|пап|бабушк|родител)\w*\s+указал\w*[^.]*(посмотрел|обратил\w*\s+внимание)"
                      r"|обратил\w*\s+внимание[^.]*(мам|пап|бабушк|родител)\w*\s+указал", t)
                and not re.search(r"не\s+(посмотрел|обратил)", t)):
            return "1", s
        if re.search(r"оценить\s+не\s+(удал|получ)", t):
            return UNK, s
        if re.search(r"не\s+обратил\w*[^.]*даже|даже\s+после\s+(е[её]\s+)?включ[^.]*не\s+", t):
            return "3", s
        if re.search(r"после\s+(е[её]\s+|игрушк\w*\s+)?(включ|попытк\w*\s+(е[её]\s+)?включ)|\+\s*включ|не\s+обратил", t):
            return "2", s
        if re.search(r"указани|указательн|пальц", t):
            return "1", s
        if re.search(r"перенос\w*\s+взгляд|по\s+взгляд|ориентируясь|ориентаци\w*\s+взгляд|поворот\w*\s+(голов|взгляд)|"
                     r"демонстративн|после\s+(слов|«|\")|сразу", t):
            return "0", s
    return UNK, ""


PP_CREATIVE = rx(r"независим\w*\s+(объект|персонаж)|как\s+с\s+одушевл|одушевленн\w*\s+существ|творческ\w*\s+и\s+с\s+фантаз|"
                 r"с\s+фантазией|самостоятельно\s+развивал|сам\s+развивал|спонтанн\w*\s+творческ")
PP_CREATIVE_NEG = rx(r"не\s+обращал|не\s+относ|не\s+воспринима|не\s+(было|была)\s+творческ|творческ\w*[^.]*не\s+было|"
                     r"не\s+использова\w*\s+(е[её]\s+)?в\s+качестве\s+независим|не\s+взаимодейств\w*\s+в\s+качестве")
PP_PARTIAL = rx(r"редко\s+(самостоятельно|спонтанно)|не\s+всегда\s+поддерж|в\s+как\w*[\s-]*то\s+степени|частичн|ничего\s+не\s+придумывал|"
                r"спонтанно\s+вовлека\w*\s+в\s+процесс|творческ\w*[^.]*редк|свои\s+игры\s+не\s+предлагал")
PP_MODEL = rx(r"по\s+модел|по\s+примеру|подража|по\s+подсказк|после\s+подсказк|по\s+просьб|рука\s+в\s+руке|"
              r"в\s+руке\s+с\s+интервью|после\s+демонстрац|после\s+(вербальн\w*|визуальн\w*)\s+подсказ|"
              r"только\s+по\s+подраж|"
              r"за\s+интервьюером\s+(\w+\s+)?повтор|творческ\w*[^.]*не\s+было")
PP_MODEL_NEG = rx(r"по\s+модел\w*\s+(ничего\s+)?не\s+|ничего\s+не\s+повтор|не\s+повторял\w*\s+(действи|за)")
PP_ABSENT = rx(r"понарошку[^.]*отсутств|не\s+умеет\s+играть|имитаци\w*\s+отсутств|"
               r"не\s+вовлека|не\s+поддержива|не\s+участв|не\s+присоедин|убегал|не\s+повтор|никакие\s+действия|"
               r"не\s+играл|не\s+разыгр|отсутствует")
PP_TOPIC = rx(r"понарошку|символическ|заместител|воображ|разыгр|имитаци|кукл|малыш|празднован|купани|корм|пои[лт]|"
              r"творческ|рассказ\w*\s+с\s+предмет")


def pretend_level(ss: list[str]) -> tuple[str, str]:
    """C2 (М3–4: C1): 0 — спонтанно, кукла как персонаж / творчески; 1 — ограниченно; 2 — только по модели; 3 — нет."""
    topical = [s for s in ss if PP_TOPIC.search(s)]
    if not topical:
        return UNK, ""
    for s in topical:
        if PP_CREATIVE.search(s) and not PP_CREATIVE_NEG.search(s) and not PP_PARTIAL.search(s):
            return "0", s
    for s in topical:
        if PP_PARTIAL.search(s):
            return "1", s
    for s in topical:
        if PP_MODEL.search(s) and not PP_MODEL_NEG.search(s):
            return "2", s
    for s in topical:
        if PP_ABSENT.search(s):
            return "3", s
    for s in topical:
        if re.search(r"понарошку|кормил\w*\s+кукл|поил\w*\s+кукл|укладыва\w*\s+(кукл|малыш|спать)", s, re.I):
            return "1", s
    return UNK, ""


FR_SENT = rx(r"дружб|друз|друг\w*\s+дет|сверстник|одноклассник|одногрупп|социальн\w*\s+(отношени|феномен)|"
             r"сво\w*\s+рол\w*\s+в\s+(них|эт\w*\s+отношени|отношени)")
FR_LEVELS = [
    (rx(r"не\s+(полностью|совсем)"), "1"),
    (rx(r"(слаб\w*|некотор\w*|определенн\w*|определённ\w*)\s+понимани|(слабо|частично)\s+(\w+\s+)?проявля"), "2"),
    (rx(r"не\s+проявля\w*\s+понимани|не\s+понима|нет\s+друз|друз\w*\s+(у\s+\w+\s+)?нет|никогда\s+не\s+было|не\s+дружит"), "3"),
    (rx(r"(проявля\w*|выража\w*)\s+понимани|понима\w*\s+сво\w*\s+рол|могла?\s+определить"), "0"),
]


def friendship_level(ss: list[str]) -> tuple[str, str]:
    """М3 B6 / М4 B7: 0 — понимает виды отношений и свою роль; 1 — не полностью; 2 — немного, роль не понимает; 3 — нет."""
    found = [s for s in ss if FR_SENT.search(s) and re.search(r"понима|осозна|рол[ьиея]|нет\s+друз|друз\w*\s+(у\s+\w+\s+)?нет|"
                                                          r"не\s+было|не\s+дружит", s, re.I)]
    for pat, lev in FR_LEVELS:
        for s in found:
            if pat.search(s):
                return lev, s
    return UNK, ""


MV_FREQ = rx(r"\bчаст(о|ое|ые)\b|постоянно|все\s+время|на\s+протяжении|в\s+нескольких|(?<!не\s)мешал|отвлека\w*\s+на\s+стереотип")
MV_MILD = rx(r"цыпочк|носочк|раскачивал|дрож|бег\w*\s+по\s+кругу|подпрыг|пружин|притопт|прыгал\w*\s+на\s+месте")
MV_CLEAR = rx(r"кист|пальц|кружил|кружени|взмах|махал|махи|тряс\w*\s+(рук|кист)|ладон")
SN_HIT = rx(r"нюхал|обнюх|принюх|облизыв|\bлизал|\bлиж|покусыв|кусал\w*\s+(мяч|предмет|игрушк|кубик)|грыз|губами|языком|"
            r"рассматрив\w*\s+(вблизи|под\s+углом|боков|близко)|боковым\s+зрением|периферическ|"
            r"тактильн|щупал|ощупыв|тер(ся|лась)|потерся|потерлась|смотрел\w*\s+на\s+(движени|вращени)|"
            r"перед\s+глазами|сенсорн\w*\s+интерес|прислушив|прикладыва\w*\s+к\s+уху|разглядыва|оральн|"
            r"подносил\w*\s+к\s+(лицу|щек)")
OWN_FINGERS = rx(r"(смотрел|рассматрив|разглядыв)\w*\s+(\w+\s+)?(на\s+)?(сво\w*\s+)?(вытянут\w*\s+)?(пальц|ладон)")
MV_RARE = rx(r"изредка|иногда|время\s+от\s+времени|редко")
AVERSION = rx(r"закрыва\w*\s+уши|уши\s+закрыв|закрыл\w*\s+уши|зажимал\w*\s+ух|брезг")
IN_STRONG3 = rx(r"плач|плак|крич|крик|истерик|протест|сильн\w*\s+сопротивл|дистресс|агресси|не\s+выпуска|"
                r"бился|бил\w*\s+головой|тяжело[^.]*переключ")
IN_STRONG2 = rx(r"\bчасто\b|постоянно|все\s+время|на\s+протяжении|снова\s+и\s+снова|вновь\s+и\s+вновь|большую\s+часть|"
                r"не\s+реагировал\w*\s+на\s+запрет|трудно|сложно|зациклен|настойчив|навязчив|стереотипн\w*\s+(игр|повтор)|"
                r"перенаправ")
TAKE_AWAY = rx(r"(при\s+попытк\w*\s+(\w+\s+){0,2}(забрать|отобрать|убрать|взять|спрятать)|(когда|если)\s+(\w+\s+){0,2}"
               r"(забира|убира|отбира)|при\s+(прекращени|изъяти|просьб\w*\s+отдать))[^.]*(плак|плач|крич|крик|истерик|бил|бьет)")
OBJECT = rx(r"игрушк|машин|предмет|кубик|мяч|пузыр|венчик|автобус|лягушк|ручк")


NOT_DESCRIBED = "не описано (инструкция 3.1: признаки 9–12 при отсутствии описания → 0)"


def _levels_rrb(f: str, sec: dict, base: dict) -> tuple[str, str]:
    """D2 / D4 / D1 по найденным предложениям правил наличия трудности."""
    hits = [s for rule in RULES[f] for lab, s in rule.judge(sec) if lab == YES]
    if f == "sensory":
        hits = [s for s in hits if not (AVERSION.search(s) and not SN_HIT.search(AVERSION.sub(" ", s)))]
        hits += [s for s in _sents(sec) if SN_HIT.search(s) and s not in hits]
        hits = [s for s in hits if not (OWN_FINGERS.search(s) and not SN_HIT.search(OWN_FINGERS.sub(" ", s)))]
        hits = [s for s in hits if not re.search(r"имитаци|представил|понюхать|понюхал\w*\s+(цвет|его|е[её])|"
                                                 r"при\s+недовольств|агресс|укус\w*\s+(интервьюер|мам|пап)|щипал", s, re.I)]
        if not hits:
            return "0", base[f + "_evidence"] or NOT_DESCRIBED
    if f == "interests":
        hits += [s for s in _sents(sec) if AVERSION.search(s) and s not in hits]
    if f == "movements_mannerisms":
        hits += [s for s in _sents(sec) if OWN_FINGERS.search(s) and s not in hits]
        hits += [s for s in _sents(sec, RRB) if re.search(r"движени\w*\s+(\w+\s+)?(ладон|кист|пальц)", s, re.I)
                 and not re.search(r"жест", s, re.I) and s not in hits]
    if not hits:
        return "0", base[f + "_evidence"] or NOT_DESCRIBED
    if f == "movements_mannerisms":
        strong = [s for s in hits if STRONG[f].search(s) and not WEAK_OVERRIDE.search(s) and not MV_RARE.search(s)
                  and not (MV_MILD.search(s) and not MV_CLEAR.search(s))]
        freq = [s for s in strong if MV_FREQ.search(s)]
        if freq:
            return "3", freq[0]
        return ("2", strong[0]) if strong else ("1", hits[0])
    if f == "interests":
        hits = [s for s in hits if not re.search(r"тревог|страх|испуг|раздражительн|капризн", s, re.I)]
        if not hits:
            return "0", base[f + "_evidence"] or NOT_DESCRIBED
        h3 = [s for s in hits if IN_STRONG3.search(s) and not AVERSION.search(s)]
        h3 += [s for s in _sents(sec) if TAKE_AWAY.search(s) and OBJECT.search(s) and s not in h3]
        if h3:
            return "3", h3[0]
        h2 = [s for s in hits if IN_STRONG2.search(s)]
        if h2 or len(set(hits)) >= 3:
            return "2", (h2 or hits)[0]
        return "1", hits[0]
    # sensory
    if [s for s in hits if re.search(r"в\s+нескольких|(?<!не\s)мешал", s, re.I)]:
        return "3", hits[0]
    strong = [s for s in hits if STRONG[f].search(s)]
    if strong or len(set(hits)) >= 2:
        return "2", (strong or hits)[0]
    return "1", hits[0]


def extract_scaled(row: dict) -> dict:
    """12 признаков по шкалам инструкции v3.1 + наличие трудности (Да/Нет/Неизвестно) из extract() для прозрачности."""
    sec = {c: row.get(c) if isinstance(row.get(c), str) else "" for c in SECTIONS}
    base = extract(row)
    ss = _sents(sec)
    out = {"report_id": row["report_id"]}
    for f in FEATURES:
        out[f + "_presence"] = base[f]
    level_fn = {"pointing": pointing_level, "showing": showing_level, "ja_initiation": ja_initiation_level,
                "ja_response": ja_response_level, "pretend_play": pretend_level, "friendships": friendship_level,
                "response_to_name": name_level}
    for f in V3_FEATURES:
        if f in level_fn:
            lab, ev = level_fn[f](ss)
        elif f == "eye_contact":
            lab = {YES: "2", NO: "0"}.get(base[f], UNK)  # инструкция v2.4+: только 0 / 2
            ev = base[f + "_evidence"]
        elif f in ("movements_mannerisms", "interests", "sensory"):
            lab, ev = _levels_rrb(f, sec, base)
        else:  # anxiety, E3: 0–2
            if base[f] == NO:
                lab, ev = "0", base[f + "_evidence"]
            elif base[f] == UNK:
                lab, ev = "0", NOT_DESCRIBED  # инструкция 3.1: не описано → 0
            else:
                hits = [s for rule in RULES[f] for lab_, s in rule.judge(sec) if lab_ == YES]
                strong = [s for s in hits if STRONG[f].search(s) and not MV_RARE.search(s)]
                lab = "2" if strong or len(set(hits)) >= 2 else "1"
                ev = (strong or hits)[0]
        out[f], out[f + "_evidence"] = lab, ev
    return out
```

### Признаки 13–15

```python
import re


SECTIONS = ["sec_play", "sec_language", "sec_social", "sec_rrb", "sec_other"]
UNK = "Неизвестно"


def rx(p: str) -> re.Pattern:
    return re.compile(p, re.I)


def sents(row: dict) -> list[str]:
    out = []
    for c in SECTIONS:
        t = row.get(c)
        if isinstance(t, str):
            out += [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+|(?<=[а-яё])\.(?=[А-ЯЁ])", t) if x.strip()]
    return out


SOFT = rx(r"несколько|немного|слегка|чуть|иногда|изредка|временами|не\s+очень|недостат\w*|в\s+какой-то|в\s+некотор|"
          r"в\s+одних\s+случаях")
INT = rx(r"интонац|монотон|тембр")
INT_BAD = rx(r"монотон|однообраз|странн|необычн|преувелич|уплощ|механическ|неадекват|в\s+точности|копиру|"
             r"недостат|огранич|скудн|постоянны|не\s+(варьир|разнообраз)|мало\s+вари")
INT_OK = rx(r"нормальн|вариабельн|варьир|разнообразн|адекватн|соответств|обычн")
INT_NA = rx(r"невозможн|не\s+удал|не\s+получ|сложно\s+оцен|нельзя")


def intonation(ss: list[str]) -> tuple[str, str]:
    bad, ok = [], []
    for s in ss:
        if not INT.search(s) or INT_NA.search(s):
            continue
        if INT_BAD.search(s):
            bad.append(("1" if SOFT.search(s) else "2", s))
        elif INT_OK.search(s):
            ok.append(s)
    if bad:
        return max(bad, key=lambda x: x[0])
    return ("0", ok[0]) if ok else (UNK, "")


ENJ = rx(r"раздел\w*[^.]{0,40}(удовольств|радост)|(удовольств|радост)\w*[^.]{0,50}раздел|(удовольстви|радост)\w*\s+(ни\s+с\s+кем\s+)?не\s+делил")
ENJ_NEG = rx(r"\bне\s+(раздел|делил)|ни\s+с\s+кем|отсутств|не\s+пытал\w*\s+раздел")
ENJ_PART = rx(r"иногда|изредка|непостоянно|не\s+(всегда|часто|постоянно)|частично|редко|в\s+(некоторой|какой-то)|"
              r"один\s+раз|1\s+раз|единожды|в\s+одном|эпизод|не\s+во\s+всех|временами")


# другая формулировка (чаще модули 2–4): «выражал … удовольствие от взаимодействия / действий интервьюера»
ENJ_EXPR = rx(r"(выража|проявля)\w*[^.]{0,50}удовольств\w*[^.]{0,30}(взаимодейств|действи\w*\s+интервь)")
ENJ_EXPR_PART = rx(r"некотор\w*\s+степен|мало|слабо|какой-то|иногда|редко|в\s+одном")
INTERVIEWER = r"интервьюер|окружающ|специалист|с\s+другими|со\s+всеми|взрослыми"
PARENT = rx(r"мам|пап|родител|бабуш|дедуш|тет|тёт|нян|сестр|брат|отц")
ENJ_NONE_AT_ALL = rx(r"(практически|почти|совсем|вообще)\s+не\s+(проявля|выража|испытыва)\w*[^.]{0,20}удовольств")
NO_TOYS = rx(r"игрушк\w*[^.]{0,20}(практически\s+|почти\s+|совсем\s+)?не\s+(интересов|заинтересов)|"
             r"не\s+(интересовал|заинтересовал)\w*[^.]{0,15}игрушк")


def shared_enjoyment(ss: list[str]) -> tuple[str, str]:
    """B5: ориентир — интервьюер; только с родителями → 2; «не разделял» → 2 (меньший уровень)."""
    neg, parent = None, None
    for s in ss:
        if ENJ.search(s):
            if ENJ_NEG.search(s):
                before = s[:ENJ_NEG.search(s).start()]
                if re.search(r"раздел", before, re.I) and re.search(INTERVIEWER, before, re.I):
                    return "1", s  # разделял с интервьюером, в остальном — нет
                neg = neg or ("2", s)
                continue
            to_int = re.search(INTERVIEWER, s, re.I)
            if PARENT.search(s) and not to_int:
                parent = parent or ("2", s)
                continue
            return ("1" if ENJ_PART.search(s) or re.search(r"реже", s, re.I) else "0"), s
        if ENJ_EXPR.search(s):
            if re.search(r"\bне\s+(выража|проявля)", s, re.I):
                neg = neg or ("2", s)
            else:
                return ("1" if ENJ_EXPR_PART.search(s) else "0"), s
    if parent:
        return parent
    if neg or any(ENJ_NONE_AT_ALL.search(s) for s in ss):
        none = [s for s in ss if ENJ_NONE_AT_ALL.search(s)]
        if none and any(NO_TOYS.search(s) for s in ss):
            return "3", none[0]
        return neg or ("2", none[0])
    return UNK, ""


GEST = rx(r"жест")
G_NONE = rx(r"(?<!указательный )(?<!указательные )\bжест(ы|ов)?\b[^.,]{0,25}(не\s+использ|отсутств|не\s+наблюд)|"
            r"не\s+использ\w*[^.,]{0,40}\bжест(?!ами)")
G_OTHER_NONE = rx(r"друг\w*\s+жест\w*[^.]*(не\s|отсутств)|не\s+использ\w*\s+друг\w*\s+жест")
G_KINDS = {k: rx(v) for k, v in {
    "wave": r"(?<![а-яё])помаха(л|ла)|маха(л|ла)[^.]{0,25}(пока|привет)|жест\w*[^.]{0,25}(пока|привет)",
    "clap": r"хлопа\w*[^.]{0,20}молодец|жест\w*[^.]{0,30}хлоп",
    "nod": r"(?<![а-яё])(по)?кива(л|ла|ет|ни\w*)(?![а-яё])|(?<![а-яё])(по)?(качал|мотал|качает)\w*\s+голов",
    "blow": r"жест\w*[^.]{0,30}(?<![а-яё])ду(л|ла|ть|ет)(?![а-яё])",
    "give": r"жест\w*[^.]{0,30}(дай(?!\s+пять)|просил\w*\s+ладон)|сжимал\w*[^.]{0,20}ладон",
    "shrug": r"пожима\w*\s+плеч|пожал\w*\s+плеч",
    "kiss": r"воздушн\w*\s+поцел",
    "quiet": r"жест\w*[^.]{0,20}тихо",
    "five": r"дай\s+пять|«класс»|пальц\w*\s+вверх",
    "armsup": r"жест\w*[^.]{0,25}(тяну\w*\s+руки|поднима\w*\s+руки)",
}.items()}
NOT_SPONT = rx(r"по\s+(просьбе|подсказке)|после\s+просьбы")
ONCE = rx(r"один\s+раз|1\s+раз|единожды|однажды|по\s+одному\s+разу|редко|изредка")
DEMO = rx(r"демонстрац")
# «Использовал … жест(ы): …» с любым жестом, не указательным и не «тянулся / тянул / отталкивал»
G_LIST = rx(r"использ\w*[^.:]{0,60}\bжест(ы|ов)?\b[^.:]{0,20}[:\-–]\s*(.+)")
G_SKIP = rx(r"указательн|тяну|отталк|улыб|смея|топа|бил\b|плака")
NEG_USE = rx(r"\bне\s+(маха|кива|хлоп|использ|качал|пожим)")


def gestures(ss: list[str]) -> tuple[str, str]:
    kinds, once, evid, demo, none, other_none = set(), False, "", "", "", ""
    for s in ss:
        if G_OTHER_NONE.search(s):
            other_none = other_none or s
        elif G_NONE.search(s) and not DEMO.search(s):
            none = none or s
        if DEMO.search(s) and GEST.search(s):
            demo = demo or s
            continue
        found = {k for k, r in G_KINDS.items() if r.search(s)}
        m = G_LIST.search(s)
        if m:
            items = [x for x in re.split(r",|;|\s+и\s+", m.group(2)) if re.search(r"[а-яё]{3}", x, re.I)]
            items = [x for x in items if not G_SKIP.search(x) and not re.match(r"\s*(когда|если|чтобы|при|что)\b", x, re.I)]
            if not found and items:
                found = {"other1"}
                if m.group(1) and len(items) >= 2 and "жест:" not in s.lower():
                    found.add("other2")
        if not found or NEG_USE.search(s):
            continue
        if NOT_SPONT.search(s) and "спонтанн" not in s.lower():
            continue
        once |= bool(ONCE.search(s))
        kinds |= found
        evid = evid or s
    if len(kinds - {"armsup"}) >= 2:
        return ("1" if once else "0"), evid
    if kinds:
        return "1", evid
    if demo and not NEG_USE.search(demo):
        return "1", demo
    if none or other_none:
        return "2", none or other_none
    return UNK, ""


FUNCS = {"intonation": intonation, "gestures": gestures, "shared_enjoyment": shared_enjoyment}
```
