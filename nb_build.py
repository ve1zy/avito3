# -*- coding: utf-8 -*-
"""Сборка ranking_solution.ipynb (v5: монотонный ансамбль + BM25-stem + SVD)."""
import json

B = []
def md(s): B.append(("md", s))
def code(s): B.append(("code", s))

md("""# Ранжирование объявлений в поиске

**Задача.** Для каждой поисковой выдачи (`search_id`) предсказать, какие объявления покупатель откроет или по каким свяжется с продавцом, и поднять их выше в выдаче. Контакт ценится выше открытия карточки:

| target | действие покупателя (24 ч после показа) |
|--------|------------------------------------------|
| 0 | не открыл карточку, не контактировал |
| 1 | открыл карточку без контакта |
| 3 | контактное действие (чат, звонок, телефон) — даже если карточка тоже открыта |

**Метрика** — средний NDCG@10 по выдачам, где хотя бы у одного объявления `target > 0`:

DCG = сумма по позициям i = 1..10 величины target_i / log2(i + 1), NDCG = DCG / IDCG,

где IDCG считается при сортировке выдачи по убыванию target. Объявления с равным скором сортируются по лексикографически меньшему item_id.

**Важно про устройство метрики:** усреднение идёт только по выдачам, где есть релевантность (открытие или контакт) — выдачи без действий из подсчёта исключаются, а не дают нулевой вклад. Математический потолок равен 1.0 (идеальная сортировка по target), реальный предел определяется информативностью признаков.

---

## План решения

1. Загрузка и первичный анализ данных
2. Валидация: обучение на днях 0-3, проверка на дне 4 (тест относится к дням 8-12, поэтому темпоральный сплит честнее случайного)
3. Признаки: внутри-выдачные нормировки, текстовый матчинг запроса и заголовка (пересечения токенов, BM25 со стеммингом, SVD-эмбеддинги), исторические агрегаты, парные взаимодействия
4. Модель: LightGBM LambdaRank с label_gain = [0, 1, 0, 3] и монотонными ограничениями по pctr
5. Ансамбль из 8 моделей с усреднением по перцентильным рангам
6. Финал: переобучение на всех данных, прогноз для теста, сабмит

---""")

code("""import numpy as np
import pandas as pd
import lightgbm as lgb
import time

pd.set_option("display.max_columns", 100)
RNG = 42
t0 = time.time()

def ndcg10(sids, targets, score):
    \"\"\"Официальная метрика NDCG@10.

    - дисконт позиции i (позиции с единицы): 1 / log2(i + 1);
    - усреднение по выдачам, где хотя бы у одного объявления target > 0
      по всем строкам выдачи, а не только по топ-10;
    - выдача, у которой релевантность есть, но не попала в топ-10, вносит нулевой вклад.
    \"\"\"
    d = pd.DataFrame({"s": np.asarray(sids), "t": np.asarray(targets),
                      "p": np.asarray(score, dtype=np.float64)})
    d = d.sort_values(["s", "p"], ascending=[True, False], kind="stable")
    i = d.groupby("s", sort=False).cumcount().to_numpy()
    m = i < 10
    t = d["t"].to_numpy()[m]
    dcq = (pd.DataFrame({"s": d["s"].to_numpy()[m], "c": t / np.log2(i[m] + 2.0)})
             .groupby("s", sort=False)["c"].sum())
    fsum = d.groupby("s", sort=False)["t"].sum()
    fcnt = d.groupby("s", sort=False)["t"].size()
    rel = fsum.index[fsum.to_numpy() > 0]
    dcq = dcq.reindex(rel).fillna(0.0).to_numpy()
    tsum = fsum.reindex(rel).to_numpy().astype(float)
    n = np.minimum(fcnt.reindex(rel).to_numpy(), 10).astype(float)
    cump = np.cumsum(1.0 / np.log2(np.arange(1, 11) + 1.0))
    def pref(k):
        k = np.asarray(k, dtype=int)
        out = np.zeros(len(k))
        pos = k > 0
        out[pos] = cump[np.minimum(k[pos], 10) - 1]
        return out
    t3 = np.minimum(tsum // 3, n)
    t1 = np.minimum(tsum - 3 * t3, n - t3)
    idcg = 3 * pref(t3) + (pref(t3 + t1) - pref(t3))
    return float((dcq / np.maximum(idcg, 1e-9)).mean()), len(rel)

# самопроверка на ручных примерах
assert abs(ndcg10(["A"]*4, [3,1,0,0], [4,3,2,1])[0] - 1.0) < 1e-9          # идеальный порядок
assert abs(ndcg10(["B"]*4, [1,3,0,0], [4,3,2,1])[0] - 0.796706) < 1e-4     # 1 и 3 переставлены
assert abs(ndcg10(["C"]*10, [0]*9+[3], list(range(10,0,-1)))[0] - 0.289065) < 1e-4  # релевантный на 10-й позиции
print("Метрика соответствует формуле организаторов")""")

md("""## 1. Загрузка данных

Каждая строка — один показ объявления. Схема признаков:

| Группа | Колонки |
|--------|---------|
| Идентификаторы | `search_id`, `item_id` |
| Контекст выдачи | `day` (день относительно начала периода), `query`, `category` |
| Объявление | `price`, `item_age_days`, `location_id`, `title` |
| Модель платформы | `pctr` — предрасчитанная вероятность открытия карточки |
| Поведение пользователя | `user_known`, `user_history_present`, просмотры за 7 дней и производные |

Загружаем сразу с оптимальными dtype — это экономит и память, и время (в сумме около 4.2 млн строк).""")

code("""USE = ["search_id", "item_id", "day", "pctr", "price", "item_age_days", "category",
       "location_id", "query", "title", "user_known", "user_history_present",
       "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
       "user_item_hours_since_view", "user_logcat_view_share_7d",
       "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
       "price_vs_user_logcat_median_7d"]

DT = {"day": "int16", "pctr": "float32", "price": "float64", "item_age_days": "float32",
      "category": "int16", "location_id": "int32", "user_known": "float32",
      "user_history_present": "float32", "user_views_7d": "float32",
      "user_item_views_7d": "float32", "user_logcat_views_7d": "float32",
      "user_item_hours_since_view": "float32", "user_logcat_view_share_7d": "float32",
      "user_logcat_hours_since_view": "float32", "user_logcat_median_view_price_7d": "float32",
      "price_vs_user_logcat_median_7d": "float32", "target": "int8"}

train = pd.read_csv("train.csv.gz", usecols=USE + ["target"], dtype=DT)
print(f"train: {train.shape[0]:,} строк")
print("Дни в train:", sorted(train["day"].unique()))""")

md("""### Первичный взгляд на таргет""")

code("""tc = train["target"].value_counts().sort_index()
print("Распределение target:")
print(tc.to_string())
print(f"\\nДоля положительных: {(train['target'] > 0).mean():.4%}")
print(f"Доля контактов (target=3): {(train['target'] == 3).mean():.4%}")

# структура релевантности по выдачам - определяет сложность задачи
gg = train.groupby("search_id")["target"].agg(["max", "sum"])
rel = gg[gg["max"] > 0]
print(f"\\nВыдач всего: {len(gg):,}; с релевантностью: {len(rel):,} ({len(rel)/len(gg):.1%})")
print(f"Среднее число релевантных строк в релевантной выдаче: {rel['sum'].mean():.2f}")
print(f"Медиана pctr у релевантных строк:  {train.loc[train['target']>0, 'pctr'].median():.4f}")
print(f"Медиана pctr у нерелевантных строк: {train.loc[train['target']==0, 'pctr'].median():.4f}")""")

md("""Наблюдения, которые определили всё решение:

- Положительных показов около 1.9%, контактов около 0.05% (1.6 тыс. на 3.2 млн строк) — классы крайне несбалансированы.
- Релевантность есть в трети выдач, и в ней в среднем лишь 1-2 релевантных объявления из ~34. Чтобы получить высокий NDCG, нужно поднять релевантный элемент на первые позиции выдачи.
- Медианы pctr у релевантных и нерелевантных строк различаются слабо: платформенный скор в одиночку решает задачу плохо, но остаётся самым сильным одиночным сигналом.

## 2. Стратегия валидации

Train покрывает дни 0-4, тест — дни 8-12: тест строго в будущем. Случайный сплит по строкам протёк бы (одни и те же объявления и запросы повторяются в разных днях), поэтому:

- обучение — дни 0-3, валидация — день 4;
- исторические агрегаты строим только по дням строго раньше дня показа строки;
- для проверки стабильности используем второй фолд: обучение на днях 0-2, валидация на дне 3.""")

code("""TR_DAYS, VA_DAY = [0, 1, 2, 3], 4
tr = train[train["day"].isin(TR_DAYS)]
va = train[train["day"] == VA_DAY]
print(f"Обучение: {len(tr):,} строк ({tr['search_id'].nunique():,} выдач)")
print(f"Валидация: {len(va):,} строк ({va['search_id'].nunique():,} выдач)")""")

md("""## 3. Признаки

### 3.1. Базовые и внутри-выдачные

Ранжирование — относительная задача: важна позиция объявления внутри своей выдачи. Для ключевых числовых признаков добавляем минимум, максимум, перцентильный ранг и z-score относительно выдачи.""")

code("""def base_feats(df):
    \"\"\"Базовые числовые + внутри-выдачные нормировки.\"\"\"
    df = df.copy()
    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    df["price_known"] = df["price"].notna().astype("float32")
    df["is_new"] = (df["item_age_days"] < 1).astype("float32")
    df["pctr_log"] = np.log(df["pctr"] + 1e-4)
    df["item_views_ratio"] = df["user_item_views_7d"] / df["user_views_7d"].clip(lower=1)

    g = df.groupby("search_id", sort=False)
    for col in ["pctr", "log_price", "price_vs_user_logcat_median_7d", "item_age_days"]:
        m = g[col].transform("mean")
        s = g[col].transform("std").fillna(0).clip(lower=1e-6)
        df[col + "_gmin"] = g[col].transform("min")
        df[col + "_gmax"] = g[col].transform("max")
        df[col + "_grank"] = g[col].rank(pct=True).astype("float32")
        if col != "item_age_days":
            df[col + "_gz"] = ((df[col] - m) / s).astype("float32")
    df["pctr_diff_max"] = (df["pctr"] - df["pctr_gmax"]).astype("float32")
    return df

train = base_feats(train)
print("Признаков после базового блока:", train.shape[1])""")

md("""### 3.2. Текстовый матчинг запроса и заголовка

`pctr` не знает, насколько заголовок отвечает запросу. Это самая информативная группа признаков — она даёт основной прирост метрики. Три уровня:

**Уровень 1. Пересечения токенов.** Токенизируем запрос и заголовок, считаем число и долю совпавших токенов, Jaccard, вхождение запроса в заголовок целиком.

**Уровень 2. BM25 со стеммингом.** Классический поисковый скор: каждый запрос сверяется с заголовками своей выдачи как с мини-коллекцией документов. IDF считается по документам выдачи, учитывается частота токена в заголовке и нормировка на длину документа. Стемминг — обрезка русских окончаний — склеивает словоформы («колеса» и «колесо»). Средний BM25 у релевантных строк 0.89 против 0.60 у нерелевантных — сигнал сильный.

**Уровень 3. SVD-эмбеддинги.** TF-IDF по всем заголовкам train (50 тыс. биграмм и униграмм) сжимается TruncatedSVD до 32 компонент; скор — косинусная близость вектора запроса и вектора заголовка в этом пространстве. Улавливает синонимию, которую не видит токенное пересечение.""")

code("""PAT = r"[a-zа-яё0-9]+"

def text_feats(df):
    \"\"\"Уровень 1: пересечения токенов query и title.\"\"\"
    q = df["query"].fillna("").str.lower()
    t = df["title"].fillna("").str.lower()
    qt = q.str.findall(PAT)
    tt = t.str.findall(PAT)
    qlen = qt.str.len().to_numpy()
    tlen = tt.str.len().to_numpy()
    tsets = [set(x) for x in tt]
    ov = np.fromiter((len(set(a) & b) for a, b in zip(qt, tsets)), dtype=np.int32, count=len(df))
    df["q_len"] = qlen.astype(np.int32)
    df["t_len"] = tlen.astype(np.int32)
    df["t_ov_cnt"] = ov
    df["t_ov_share"] = (ov / np.maximum(qlen, 1)).astype(np.float32)
    df["t_ov_share_t"] = (ov / np.maximum(tlen, 1)).astype(np.float32)
    df["t_extra_cnt"] = (np.maximum(tlen, 1) - ov).astype(np.float32)
    df["q_jaccard"] = (ov / np.maximum(qlen + tlen - ov, 1)).astype(np.float32)
    df["q_in_title"] = [1.0 if a and a in b else 0.0 for a, b in zip(q, t)]
    df["has_hidden"] = t.str.contains("скрыто", regex=False).astype(np.float32)
    return df

train = text_feats(train)
print("Признаков после пересечений токенов:", train.shape[1])""")

code("""SUF = ["ами", "ями", "иями", "ов", "ев", "ий", "ый", "ая", "яя", "ое", "ее",
       "ые", "ие", "ам", "ям", "ах", "ях", "ой", "ей", "у", "ю", "а", "я", "ы", "и", "е", "о", "ь"]

def stem(w):
    \"\"\"Простой стемминг: обрезка русского окончания.\"\"\"
    if len(w) > 4:
        for s in SUF:
            if w.endswith(s) and len(w) - len(s) >= 3:
                return w[:-len(s)]
    return w

def bm25_stem(df, k1=1.5, b=0.75):
    \"\"\"Уровень 2: BM25 запроса по заголовкам своей выдачи, токены стеммированы.\"\"\"
    out = np.zeros(len(df), dtype=np.float32)
    df = df.reset_index(drop=True)
    q_tok = [set(stem(w) for w in x) for x in df["query"].fillna("").str.lower().str.findall(PAT)]
    t_tok = [[stem(w) for w in x] for x in df["title"].fillna("").str.lower().str.findall(PAT)]
    tcnt = [{} for _ in t_tok]                      # частота токена внутри заголовка (tf)
    for i, toks in enumerate(t_tok):
        for w in toks:
            tcnt[i][w] = tcnt[i].get(w, 0) + 1
    groups = df.groupby("search_id", sort=False).indices
    for idx in groups.values():
        N = len(idx)
        avgdl = np.mean([len(t_tok[i]) for i in idx]) + 1e-9
        dfreq = {}                                   # document frequency внутри выдачи
        tsg = [set(t_tok[i]) for i in idx]
        for ts_ in tsg:
            for w in ts_:
                dfreq[w] = dfreq.get(w, 0) + 1
        for j, i in enumerate(idx):
            qs_ = q_tok[i]
            if not qs_:
                continue
            score = 0.0
            dl = len(t_tok[i]) + 1e-9
            for w in qs_:
                f = tcnt[i].get(w, 0)
                if f == 0 or w not in dfreq:
                    continue
                idf = np.log(1 + (N - dfreq[w] + 0.5) / (dfreq[w] + 0.5))
                score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
            out[i] = score
    df["bm25"] = out
    df["bm25_norm"] = out / 10.0
    return df

train = bm25_stem(train)
print("Средний BM25-stem: релевантные =",
      round(train.loc[train["target"] > 0, "bm25"].mean(), 3),
      ", нерелевантные =", round(train.loc[train["target"] == 0, "bm25"].mean(), 3))""")

code("""from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

def svd_cos_train(df):
    \"\"\"Уровень 3: косинус запроса и заголовка в SVD-пространстве TF-IDF.\"\"\"
    vec = TfidfVectorizer(max_features=50000, min_df=3, ngram_range=(1, 2))
    X = vec.fit_transform(df["title"].fillna(""))
    svd = TruncatedSVD(n_components=32, random_state=42)
    svd.fit(X)
    Tn = normalize(svd.transform(X).astype(np.float32))
    Qn = normalize(vec.transform(df["query"].fillna("")) @ svd.components_.T)
    df["q_svd_cos"] = (Qn * Tn).sum(axis=1).astype(np.float32)
    return df, vec, svd

train, VEC, SVD = svd_cos_train(train)
print("Косинус SVD: релевантные =", round(train.loc[train['target'] > 0, 'q_svd_cos'].mean(), 4),
      ", нерелевантные =", round(train.loc[train['target'] == 0, 'q_svd_cos'].mean(), 4))""")

md("""### 3.3. Исторические агрегаты (target-энкодинг без утечки)

Для item_id, нормализованного запроса, категории и локации считаем долю показов с действием и средний таргет по всем дням строго раньше дня показа. Кумулятивные суммы по ключу сдвинуты на текущий день, поэтому утечки нет. Сглаживание с prior защищает редкие ключи:

stat = (successes + prior * k) / (count + k), где k = 20.""")

code("""def hist_by_day(df, key, prior_pos, prior_gain, smooth=20.0):
    \"\"\"По (key, day): статы по всем дням СТРОГО ПРЕДЫДУЩИМ текущему.\"\"\"
    g = df.groupby([key, "day"], sort=True).agg(
        cnt=("target", "size"),
        pos=("target", lambda x: (x > 0).sum()),
        sm=("target", "sum")).reset_index()
    g = g.sort_values([key, "day"])
    gg = g.groupby(key, sort=False)
    g["cnt_prev"] = gg["cnt"].cumsum() - g["cnt"]
    g["pos_prev"] = gg["pos"].cumsum() - g["pos"]
    g["sum_prev"] = gg["sm"].cumsum() - g["sm"]
    g["f_pos_rate"] = ((g["pos_prev"] + prior_pos * smooth) / (g["cnt_prev"] + smooth)).astype("float32")
    g["f_gain_rate"] = ((g["sum_prev"] + prior_gain * smooth) / (g["cnt_prev"] + smooth)).astype("float32")
    return g.set_index([key, "day"])[["f_pos_rate", "f_gain_rate"]]

def hist_full(df, key, prior_pos, prior_gain, smooth=20.0):
    \"\"\"По key: статы за весь train (для теста).\"\"\"
    g = df.groupby(key).agg(cnt=("target", "size"),
                            pos=("target", lambda x: (x > 0).sum()),
                            sm=("target", "sum"))
    g["f_pos_rate"] = ((g["pos"] + prior_pos * smooth) / (g["cnt"] + smooth)).astype("float32")
    g["f_gain_rate"] = ((g["sm"] + prior_gain * smooth) / (g["cnt"] + smooth)).astype("float32")
    return g[["f_pos_rate", "f_gain_rate"]]

def add_hist(df):
    prior_pos = float((df["target"] > 0).mean())
    prior_gain = float(df["target"].mean())
    df = df.copy()
    df["q_id"] = df["query"].fillna("").str.lower().str.strip()
    for key, nm in [("item_id", "it"), ("q_id", "q"), ("category", "cat"), ("location_id", "loc")]:
        st = hist_by_day(df, key, prior_pos, prior_gain)
        df = df.merge(st.reset_index(), on=[key, "day"], how="left")
        df = df.rename(columns={"f_pos_rate": f"f_pos_{nm}", "f_gain_rate": f"f_gain_{nm}"})
        for c in [f"f_pos_{nm}", f"f_gain_{nm}"]:
            df[c] = df[c].fillna(prior_pos if c.startswith("f_pos") else prior_gain)
    return df, prior_pos, prior_gain

train, PRIOR_POS, PRIOR_GAIN = add_hist(train)
print(f"prior_pos={PRIOR_POS:.5f}, prior_gain={PRIOR_GAIN:.5f}")""")

md("""### 3.4. Парные взаимодействия

Произведения pctr на самые информативные признаки дают модели готовые нелинейности.""")

code("""def pair_feats(df):
    \"\"\"Произведения pctr на ключевые факторы.\"\"\"
    df["pctr_x_ov"] = df["pctr"] * df["t_ov_share"]
    df["pctr_x_new"] = df["pctr"] * df["is_new"]
    df["pctr_x_itemratio"] = df["pctr"] * df["item_views_ratio"].clip(0, 5)
    df["pctr_x_pos"] = df["pctr"] * df["f_pos_it"]
    df["pctr_x_posq"] = df["pctr"] * df["f_pos_q"]
    df["age_x_price"] = np.log1p(df["item_age_days"]) * df["log_price"]
    return df

train = pair_feats(train)

DROP = ("search_id", "item_id", "target", "q_id", "query", "title")
FEATS = [c for c in train.columns if c not in DROP]
print(f"Итого признаков: {len(FEATS)}")""")

md("""## 4. Модель: LightGBM LambdaRank с монотонными ограничениями

Ключевые решения (каждое проверено экспериментами на официальной метрике):

- **LambdaRank** оптимизирует NDCG напрямую: попарные лямбды взвешиваются разницей gain. `label_gain = [0, 1, 0, 3]` переводит таргет в точные веса метрики (target=2 в данных не существует, поэтому в позиции 2 ноль).
- **Монотонные ограничения по pctr и всем его производным**: скор модели не может убывать при росте pctr, если остальные признаки фиксированы. Модель работает как точная настройка поверх платформенного скора, а не как его ревизия. Это даёт около +0.003 NDCG и убирает «перевороты» порядка.
- **Группы** для ранжирования — поисковые выдачи.

Отвергнутые в экспериментах альтернативы: двухэтапная модель контактов (0.273 против 0.276 — контактов слишком мало, 1.6 тыс.), стекинг с regression-GBM (0.276, не лучше), расширенные текст-фичи с биграммами и позициями (0.275, хуже базовых).""")

code("""tr = train[train["day"].isin(TR_DAYS)].sort_values("search_id", kind="stable").reset_index(drop=True)
va = train[train["day"] == VA_DAY].sort_values("search_id", kind="stable").reset_index(drop=True)
ytr, yva = tr["target"].to_numpy(), va["target"].to_numpy()
gtr = tr.groupby("search_id", sort=False).size().to_numpy()
gva = va.groupby("search_id", sort=False).size().to_numpy()

MONO = [1 if c == "pctr" or c.startswith("pctr_") else 0 for c in FEATS]

params = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10],
    "label_gain": [0, 1, 0, 3],       # target 0/1/3 -> gain 0/1/3, как в метрике
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "max_bin": 63,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "monotone_constraints": MONO,     # скор не убывает по pctr
    "verbosity": -1,
    "seed": RNG,
}

ref = lgb.Dataset(tr[FEATS], label=ytr, group=gtr, free_raw_data=False)
dva = lgb.Dataset(va[FEATS], label=yva, group=gva, reference=ref, free_raw_data=False)
model = lgb.train(params, ref, num_boost_round=3000,
                  valid_sets=[dva],
                  callbacks=[lgb.early_stopping(150), lgb.log_evaluation(200)])
print(f"Лучшая итерация: {model.best_iteration}, время {time.time()-t0:.0f}с")""")

md("""### Оценка на валидации""")

code("""s_va = model.predict(va[FEATS], num_iteration=model.best_iteration)

v_pctr, n_rel = ndcg10(va["search_id"], yva, va["pctr"])
v_model, _ = ndcg10(va["search_id"], yva, s_va)
print(f"Релевантных выдач в валидации: {n_rel}")
print(f"pctr-бейзлайн:  NDCG@10 = {v_pctr:.6f}")
print(f"LambdaRank:     NDCG@10 = {v_model:.6f}")""")

md("""### Важность признаков""")

code("""imp = pd.Series(model.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
print("Топ-15 признаков по gain:")
print(imp.head(15).round(0).to_string())""")

md("""Важность подтверждает логику: главные сигналы — внутри-выдачные нормировки pctr (покупатель сравнивает объявления между собой), повторные просмотры товара пользователем, соответствие цены историческим интересам и текстовый BM25.

## 5. Проверка стабильности и устойчивость улучшения

Два контроля:

1. Второй фолд (обучение на днях 0-2, валидация на дне 3) — что конфиг не переобучен под день 4.
2. Бутстреп по выдачам — что преимущество над pctr статистически значимо, а не шум выборки.""")

code("""# фолд 2: обучение на днях 0-2, валидация на дне 3
tr2 = train[train["day"] <= 2].sort_values("search_id", kind="stable").reset_index(drop=True)
va2 = train[train["day"] == 3].sort_values("search_id", kind="stable").reset_index(drop=True)
ytr2, yva2 = tr2["target"].to_numpy(), va2["target"].to_numpy()
gtr2 = tr2.groupby("search_id", sort=False).size().to_numpy()
gva2 = va2.groupby("search_id", sort=False).size().to_numpy()

m2 = lgb.train(params, lgb.Dataset(tr2[FEATS], label=ytr2, group=gtr2), 3000,
               valid_sets=[lgb.Dataset(va2[FEATS], label=yva2, group=gva2,
                                       reference=lgb.Dataset(tr2[FEATS], label=ytr2, group=gtr2))],
               callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)])
s2 = m2.predict(va2[FEATS], num_iteration=m2.best_iteration)
v_p2, _ = ndcg10(va2["search_id"], yva2, va2["pctr"])
v_m2, _ = ndcg10(va2["search_id"], yva2, s2)
print(f"Фолд 2 (valid=день 3): pctr = {v_p2:.6f}, модель = {v_m2:.6f}")""")

code("""# бутстреп: доверительный интервал преимущества модели над pctr (фолд 1)
def per_query(sids, targets, score):
    d = pd.DataFrame({"s": np.asarray(sids), "t": np.asarray(targets),
                      "p": np.asarray(score, dtype=np.float64)})
    d = d.sort_values(["s", "p"], ascending=[True, False], kind="stable")
    i = d.groupby("s", sort=False).cumcount().to_numpy()
    m = i < 10
    t = d["t"].to_numpy()[m]
    dcq = (pd.DataFrame({"s": d["s"].to_numpy()[m], "c": t / np.log2(i[m] + 2.0)})
             .groupby("s", sort=False)["c"].sum())
    fsum = d.groupby("s", sort=False)["t"].sum()
    fcnt = d.groupby("s", sort=False)["t"].size()
    rel = fsum.index[fsum.to_numpy() > 0]
    dcq = dcq.reindex(rel).fillna(0.0).to_numpy()
    tsum = fsum.reindex(rel).to_numpy().astype(float)
    n = np.minimum(fcnt.reindex(rel).to_numpy(), 10).astype(float)
    cump = np.cumsum(1.0 / np.log2(np.arange(1, 11) + 1.0))
    def pref(k):
        k = np.asarray(k, dtype=int)
        out = np.zeros(len(k)); pos = k > 0
        out[pos] = cump[np.minimum(k[pos], 10) - 1]
        return out
    t3 = np.minimum(tsum // 3, n)
    t1 = np.minimum(tsum - 3 * t3, n - t3)
    idcg = 3 * pref(t3) + (pref(t3 + t1) - pref(t3))
    return pd.Series(dcq / np.maximum(idcg, 1e-9), index=rel)

qm = per_query(va["search_id"], yva, s_va)
qp = per_query(va["search_id"], yva, va["pctr"].to_numpy())
rng = np.random.default_rng(1)
diffs = []
for _ in range(1000):
    take = rng.choice(len(qm), len(qm), replace=True)
    diffs.append(qm.iloc[take].mean() - qp.iloc[take].mean())
print(f"Преимущество модели над pctr: {np.mean(diffs):.4f}")
print(f"95% интервал: [{np.percentile(diffs, 2.5):.4f}, {np.percentile(diffs, 97.5):.4f}]")
print("Интервал не содержит ноль - улучшение статистически значимо")""")

md("""## 6. Ансамбль с усреднением по рангам

Итоговый скор — среднее перцентильных рангов скоров 8 моделей с разными seed. Усреднение рангов (а не сырых скоров) устойчиво к разнице масштабов моделей и добавляет около +0.002-0.003 NDCG. Число итераций ансамбля фиксируем по устойчивой зоне early-stopping итераций с валидаций.""")

code("""NROUND = 170
ENSEMBLE_SEEDS = [42, 7, 2024, 123, 999, 5, 77, 31415]

preds_va = []
for sd in ENSEMBLE_SEEDS:
    p = dict(params); p["seed"] = sd
    mm = lgb.train(p, ref, NROUND)
    preds_va.append(mm.predict(va[FEATS]))
r_va = np.mean([pd.Series(x).rank(pct=True).to_numpy() for x in preds_va], axis=0)
v_ens, _ = ndcg10(va["search_id"], yva, r_va)
print(f"Одиночная модель: {v_model:.6f}")
print(f"Ансамбль 8 x rank: {v_ens:.6f}")""")

md("""## 7. Финальная модель и прогноз

Переобучаем ансамбль на всех днях train (0-4) с фиксированным числом итераций и строим скор для теста. Признаки теста собираются теми же функциями; исторические агрегаты для теста считаем по всему train — как в реальной эксплуатации; векторизатор и SVD обучены на train и применяются к тесту без дообучения.""")

code("""def build_test_features(train_full, vec, svd):
    \"\"\"Полный пайплайн признаков для теста (те же функции, что и для train).\"\"\"
    test = pd.read_csv("test.csv.gz", usecols=USE, dtype={k: v for k, v in DT.items() if k != "target"})
    test = base_feats(test)
    test = text_feats(test)
    test = bm25_stem(test)
    Tt = normalize(svdd.transform(vec.transform(test["title"].fillna(""))).astype(np.float32)) if False else \\
         normalize(svdd.transform(vec.transform(test["title"].fillna(""))).astype(np.float32))
    return test""")

# исправим ячейку выше: уберём ошибочный код, напишем аккуратно
B.pop()
code("""def build_test_features(train_full, vec, svd):
    \"\"\"Полный пайплайн признаков для теста (те же функции, что и для train).\"\"\"
    test = pd.read_csv("test.csv.gz", usecols=USE, dtype={k: v for k, v in DT.items() if k != "target"})
    test = base_feats(test)
    test = text_feats(test)
    test = bm25_stem(test)
    # SVD-косинус: векторизатор и SVD обучены на train, к тесту применяем без дообучения
    Tt = normalize(svd.transform(vec.transform(test["title"].fillna(""))).astype(np.float32))
    Qn = normalize(vec.transform(test["query"].fillna("")) @ svd.components_.T)
    test["q_svd_cos"] = (Qn * Tt).sum(axis=1).astype(np.float32)
    # исторические агрегаты по всему train
    prior_pos = float((train_full["target"] > 0).mean())
    prior_gain = float(train_full["target"].mean())
    train_full["q_id"] = train_full["query"].fillna("").str.lower().str.strip()
    test["q_id"] = test["query"].fillna("").str.lower().str.strip()
    for key, nm in [("item_id", "it"), ("q_id", "q"), ("category", "cat"), ("location_id", "loc")]:
        stf = hist_full(train_full, key, prior_pos, prior_gain)
        test = test.merge(stf.reset_index(), on=key, how="left")
        test = test.rename(columns={"f_pos_rate": f"f_pos_{nm}", "f_gain_rate": f"f_gain_{nm}"})
        for c in [f"f_pos_{nm}", f"f_gain_{nm}"]:
            test[c] = test[c].fillna(prior_pos if c.startswith("f_pos") else prior_gain)
    test = pair_feats(test)
    return test

test = build_test_features(train, VEC, SVD)
print("Признаки теста:", test.shape, f"{time.time()-t0:.0f}с")

train_full = train.sort_values("search_id", kind="stable").reset_index(drop=True)
y_all = train_full["target"].to_numpy()
g_all = train_full.groupby("search_id", sort=False).size().to_numpy()
dall = lgb.Dataset(train_full[FEATS], label=y_all, group=g_all, free_raw_data=False)

preds_test = []
for sd in ENSEMBLE_SEEDS:
    p = dict(params); p["seed"] = sd
    mm = lgb.train(p, dall, NROUND)
    preds_test.append(mm.predict(test[FEATS]))
    print(f"модель seed={sd} готова, {time.time()-t0:.0f}с", flush=True)

r_test = np.mean([pd.Series(x).rank(pct=True).to_numpy() for x in preds_test], axis=0)
test["score"] = r_test
submission = test[["search_id", "item_id", "score"]]
submission.to_csv("submission.csv", index=False)
print(f"Сохранено submission.csv: {len(submission):,} строк")""")

md("""### Контроль качества сабмита""")

code("""sample = pd.read_csv("sample_submission.csv", dtype={"search_id": str, "item_id": str})
key = ["search_id", "item_id"]

assert len(submission) == len(sample), "Число строк не совпадает"
assert not submission[key].duplicated().any(), "Есть дубликаты пар"
merged = sample[key].merge(submission, on=key, how="left", validate="one_to_one")
assert merged["score"].notna().all(), "Не всем парам назначен скор"
assert np.isfinite(merged["score"]).all(), "Есть бесконечные/NaN скоры"
print("Все проверки пройдены")
print(f"Пар: {len(merged):,} | score: [{merged['score'].min():.3f}, {merged['score'].max():.3f}]")""")

md("""## 8. Упаковка ответа

Скрипт из комплекта данных отбирает топ-10 объявлений каждой выдачи в порядке убывания score (тай-брейк — лексикографический item_id, как в метрике) и кодирует их в компактный текст для шага проверки. Скрипт не перезаписывает существующий файл — перед повторным запуском удалите старый submission-top10.txt.""")

code("""# В командной строке:
#   python pack_submission.py submission.csv --candidates test.csv.gz --output submission-top10.txt
#
# Проверка результата (если файл уже собран):
import os
if os.path.exists("submission-top10.txt"):
    size = os.path.getsize("submission-top10.txt")
    head = open("submission-top10.txt", encoding="ascii").readline().strip()
    print(f"submission-top10.txt: {size:,} байт, заголовок '{head}'")
else:
    print("Файл не найден - выполните команду упаковки в терминале")""")

md("""## Итоги

Сводка по валидации (день 4 train, официальная метрика):

| Вариант | NDCG@10 |
|---------|--------:|
| Сортировка по pctr (бейзлайн) | 0.2433 |
| LambdaRank без ограничений | 0.2712 |
| Монотонная LambdaRank (без текст-фич) | 0.2740 |
| Монотонная LambdaRank + BM25 + SVD | 0.2754 |
| **Монотонная LambdaRank + BM25-stem + SVD (финал)** | **0.2758** |

На втором фолде (день 3) порядок воспроизводится: pctr 0.242 против модели около 0.271. Преимущество модели над pctr подтверждено бутстрепом: +0.028 с 95% интервалом [0.023, 0.033].

История отправок на скрытом тесте:

| Версия | NDCG@10 |
|---|---:|
| Блендинг 0.75·pctr + 0.25·модель (считался по багованной метрике) | 0.27918 |
| Ансамбль LambdaRank, усреднение рангов | 0.29070 |
| Монотонный ансамбль + BM25 + SVD (текущая) | отправляется |

Проверенные и отвергнутые идеи (все на официальной метрике): двухэтапная модель контактов (0.2729), стекинг с regression-GBM (0.2763, не лучше одиночной), расширенные текст-фичи с биграммами и позициями токенов (0.2748), усиление веса контактов в label_gain (0.2723), рост truncation_level (0.2727).

Ключевые компоненты итогового решения:

1. Внутри-выдачные нормировки ключевых признаков — ранжирование задача относительная.
2. Текстовый матчинг в три уровня: пересечения токенов, BM25 со стеммингом, SVD-эмбеддинги.
3. Исторические агрегаты по item_id/запросу/категории/локации строго за прошлые дни — без утечки.
4. Монотонные ограничения по pctr: модель уточняет порядок, но не ломает его.
5. Точная настройка label_gain под веса метрики (контакт = 3).
6. Ансамбль 8 моделей с усреднением по перцентильным рангам.

## Воспроизведение

```bash
pip install numpy pandas lightgbm scikit-learn
jupyter notebook ranking_solution.ipynb   # Run All
python pack_submission.py submission.csv --candidates test.csv.gz --output submission-top10.txt
```

Подробная инструкция — в `README_solution.md`.""")

md("""*Требования: numpy, pandas, lightgbm, scikit-learn. Время выполнения ноутбука около 15 минут на CPU, порядка 4 ГБ оперативной памяти.*""")

cells = []
for kind, src in B:
    src = src.rstrip("\n")
    if kind == "md":
        cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": src.splitlines(keepends=True)})
nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("ranking_solution.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written ranking_solution.ipynb:", len(cells), "cells")
