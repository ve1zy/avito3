# -*- coding: utf-8 -*-
"""Общий код пайплайна: официальная метрика, загрузка, признаки."""
import numpy as np, pandas as pd, lightgbm as lgb, time, gc
t0 = time.time()

def ndcg_official(sids, targets, score):
    """Официальная метрика: дисконт 1/log2(i+1), позиции с 1, усреднение по выдачам с tmax>0 по всем строкам."""
    d = pd.DataFrame({"s": np.asarray(sids), "t": np.asarray(targets), "p": np.asarray(score, dtype=np.float64)})
    d = d.sort_values(["s","p"], ascending=[True,False], kind="stable")
    i = d.groupby("s", sort=False).cumcount().to_numpy()
    m = i < 10
    t = d["t"].to_numpy()[m]; s_top = d["s"].to_numpy()[m]
    dcq = pd.DataFrame({"s": s_top, "c": t/np.log2(i[m]+2.0)}).groupby("s", sort=False)["c"].sum()
    fsum = d.groupby("s", sort=False)["t"].sum()
    fcnt = d.groupby("s", sort=False)["t"].size()
    rel_sids = fsum.index[fsum.to_numpy() > 0]
    dcq = dcq.reindex(rel_sids).fillna(0.0).to_numpy()
    tsum = fsum.reindex(rel_sids).to_numpy().astype(float)
    n = np.minimum(fcnt.reindex(rel_sids).to_numpy(), 10).astype(float)
    disc = 1.0/np.log2(np.arange(1,11)+1.0)
    cump = np.cumsum(disc)
    def pref(c):
        out = np.zeros(len(c)); mm = c.astype(int)
        for j, cc in enumerate(mm):
            if cc > 0: out[j] = cump[min(cc,10)-1]
        return out
    t3 = np.minimum(tsum//3, n); t1 = np.minimum(tsum-3*t3, n-t3)
    idcg = 3*pref(t3) + (pref(t3+t1)-pref(t3))
    return float((dcq/np.maximum(idcg,1e-9)).mean()), len(rel_sids)

USE = ["search_id","item_id","day","pctr","price","item_age_days","category","location_id",
       "query","title","user_known","user_history_present","user_views_7d","user_item_views_7d",
       "user_logcat_views_7d","user_item_hours_since_view","user_logcat_view_share_7d",
       "user_logcat_hours_since_view","user_logcat_median_view_price_7d",
       "price_vs_user_logcat_median_7d"]
DT = {"day":"int16","pctr":"float32","price":"float64","item_age_days":"float32","category":"int16",
      "location_id":"int32","user_known":"float32","user_history_present":"float32",
      "user_views_7d":"float32","user_item_views_7d":"float32","user_logcat_views_7d":"float32",
      "user_item_hours_since_view":"float32","user_logcat_view_share_7d":"float32",
      "user_logcat_hours_since_view":"float32","user_logcat_median_view_price_7d":"float32",
      "price_vs_user_logcat_median_7d":"float32","target":"int8"}
PAT = r"[a-zа-яё0-9]+"

def base_feats(df):
    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    df["price_known"] = df["price"].notna().astype("float32")
    df["is_new"] = (df["item_age_days"] < 1).astype("float32")
    df["pctr_log"] = np.log(df["pctr"] + 1e-4)
    df["item_views_ratio"] = df["user_item_views_7d"] / df["user_views_7d"].clip(lower=1)
    g = df.groupby("search_id", sort=False)
    for col in ["pctr","log_price","price_vs_user_logcat_median_7d","item_age_days"]:
        m = g[col].transform("mean"); s = g[col].transform("std").fillna(0).clip(lower=1e-6)
        df[col+"_gmin"] = g[col].transform("min")
        df[col+"_gmax"] = g[col].transform("max")
        df[col+"_grank"] = g[col].rank(pct=True).astype("float32")
        if col != "item_age_days":
            df[col+"_gz"] = ((df[col]-m)/s).astype("float32")
    df["pctr_diff_max"] = (df["pctr"]-df["pctr_gmax"]).astype("float32")
    return df

def text_feats(df):
    q = df["query"].fillna("").str.lower(); t = df["title"].fillna("").str.lower()
    qt = q.str.findall(PAT); tt = t.str.findall(PAT)
    qlen = qt.str.len().to_numpy(); tlen = tt.str.len().to_numpy()
    tsets = [set(x) for x in tt]
    ov = np.fromiter((len(set(a)&b) for a,b in zip(qt,tsets)), dtype=np.int32, count=len(df))
    df["q_len"] = qlen.astype(np.int32); df["t_len"] = tlen.astype(np.int32)
    df["t_ov_cnt"] = ov
    df["t_ov_share"] = (ov/np.maximum(qlen,1)).astype("float32")
    df["t_ov_share_t"] = (ov/np.maximum(tlen,1)).astype("float32")
    df["t_extra_cnt"] = (np.maximum(tlen,1)-ov).astype("float32")
    df["q_jaccard"] = (ov/np.maximum(qlen+tlen-ov,1)).astype("float32")
    df["q_in_title"] = [1.0 if a and a in b else 0.0 for a,b in zip(q,t)]
    df["has_hidden"] = t.str.contains("скрыто", regex=False).astype("float32")
    return df

def hist_by_day(df, key, prior_pos, prior_gain, smooth=20.0):
    g = df.groupby([key,"day"], sort=True).agg(cnt=("target","size"),
        pos=("target", lambda x:(x>0).sum()), sm=("target","sum")).reset_index()
    g = g.sort_values([key,"day"]); gg = g.groupby(key, sort=False)
    g["cnt_prev"] = gg["cnt"].cumsum()-g["cnt"]
    g["pos_prev"] = gg["pos"].cumsum()-g["pos"]
    g["sum_prev"] = gg["sm"].cumsum()-g["sm"]
    g["f_pos_rate"] = ((g["pos_prev"]+prior_pos*smooth)/(g["cnt_prev"]+smooth)).astype("float32")
    g["f_gain_rate"] = ((g["sum_prev"]+prior_gain*smooth)/(g["cnt_prev"]+smooth)).astype("float32")
    return g.set_index([key,"day"])[["f_pos_rate","f_gain_rate"]]

def hist_full(df, key, prior_pos, prior_gain, smooth=20.0):
    g = df.groupby(key).agg(cnt=("target","size"), pos=("target", lambda x:(x>0).sum()), sm=("target","sum"))
    g["f_pos_rate"] = ((g["pos"]+prior_pos*smooth)/(g["cnt"]+smooth)).astype("float32")
    g["f_gain_rate"] = ((g["sm"]+prior_gain*smooth)/(g["cnt"]+smooth)).astype("float32")
    return g[["f_pos_rate","f_gain_rate"]]

def build_train_full():
    """Полный пайплайн признаков для train."""
    train = pd.read_csv("train.csv.gz", usecols=USE+["target"], dtype=DT)
    train = base_feats(train); train = text_feats(train)
    pp = float((train["target"]>0).mean()); pg = float(train["target"].mean())
    train["q_id"] = train["query"].fillna("").str.lower().str.strip()
    for key, nm in [("item_id","it"),("q_id","q"),("category","cat"),("location_id","loc")]:
        st = hist_by_day(train, key, pp, pg)
        train = train.merge(st.reset_index(), on=[key,"day"], how="left").rename(
            columns={"f_pos_rate":f"f_pos_{nm}","f_gain_rate":f"f_gain_{nm}"})
        for c in [f"f_pos_{nm}", f"f_gain_{nm}"]:
            train[c] = train[c].fillna(pp if c.startswith("f_pos") else pg)
    train["pctr_x_ov"] = train["pctr"]*train["t_ov_share"]
    train["pctr_x_new"] = train["pctr"]*train["is_new"]
    train["pctr_x_itemratio"] = train["pctr"]*train["item_views_ratio"].clip(0,5)
    train["pctr_x_pos"] = train["pctr"]*train["f_pos_it"]
    train["pctr_x_posq"] = train["pctr"]*train["f_pos_q"]
    train["age_x_price"] = np.log1p(train["item_age_days"])*train["log_price"]
    return train

def build_test_full(train):
    """Полный пайплайн признаков для test: агрегаты по всему train."""
    test = pd.read_csv("test.csv.gz", usecols=USE, dtype={k: v for k, v in DT.items() if k != "target"})
    test = base_feats(test); test = text_feats(test)
    pp = float((train["target"]>0).mean()); pg = float(train["target"].mean())
    train["q_id"] = train["query"].fillna("").str.lower().str.strip()
    test["q_id"] = test["query"].fillna("").str.lower().str.strip()
    for key, nm in [("item_id","it"),("q_id","q"),("category","cat"),("location_id","loc")]:
        stf = hist_full(train, key, pp, pg)
        test = test.merge(stf.reset_index(), on=key, how="left").rename(
            columns={"f_pos_rate":f"f_pos_{nm}","f_gain_rate":f"f_gain_{nm}"})
        for c in [f"f_pos_{nm}", f"f_gain_{nm}"]:
            test[c] = test[c].fillna(pp if c.startswith("f_pos") else pg)
    test["pctr_x_ov"] = test["pctr"]*test["t_ov_share"]
    test["pctr_x_new"] = test["pctr"]*test["is_new"]
    test["pctr_x_itemratio"] = test["pctr"]*test["item_views_ratio"].clip(0,5)
    test["pctr_x_pos"] = test["pctr"]*test["f_pos_it"]
    test["pctr_x_posq"] = test["pctr"]*test["f_pos_q"]
    test["age_x_price"] = np.log1p(test["item_age_days"])*test["log_price"]
    return test
