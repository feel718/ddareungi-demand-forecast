"""대여소 x 일자 x 시간 패널과 예측 변수 만들기 → data/panel.parquet
- 원자료(data/hourly/*.parquet)는 '대여가 있었던' 칸만 있으므로, 대여소x일x시간 3차원 배열로 펼쳐 0을 채운다.
- 운영 중인 대여소-일만 남긴다: 그날 이전 28일 동안 대여가 1건 이상 있었던 대여소 (당일 정보를 쓰지 않음).
- 모든 시차 변수는 '전날까지' 정보만 쓴다(다음 날 예측 조건).
사용: python scripts/build_features.py  (프로젝트 폴더에서)
"""
import glob, numpy as np, pandas as pd

HOLIDAYS = pd.to_datetime([
    # 2024
    "2024-01-01", "2024-02-09", "2024-02-10", "2024-02-11", "2024-02-12", "2024-03-01", "2024-04-10",
    "2024-05-05", "2024-05-06", "2024-05-15", "2024-06-06", "2024-08-15", "2024-09-16", "2024-09-17",
    "2024-09-18", "2024-10-01", "2024-10-03", "2024-10-09", "2024-12-25",
    # 2025
    "2025-01-01", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30", "2025-03-01", "2025-03-03",
    "2025-05-05", "2025-05-06", "2025-06-03", "2025-06-06", "2025-08-15", "2025-10-03", "2025-10-05",
    "2025-10-06", "2025-10-07", "2025-10-08", "2025-10-09", "2025-12-25",
    # 2026
    "2026-01-01", "2026-02-16", "2026-02-17", "2026-02-18", "2026-03-01", "2026-03-02", "2026-05-05",
    "2026-05-24", "2026-05-25", "2026-06-03", "2026-06-06",
])
START_MODEL = pd.Timestamp("2024-02-01")   # 앞 4주는 시차 변수 계산용


def load_counts():
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/hourly/*.parquet"))])
    df = df[df.station.str.fullmatch(r"\d+")]
    return df


def load_stations():
    x = pd.read_excel("data/stations_2606.xlsx", header=None, skiprows=5)
    x = x.iloc[:, [0, 1, 2, 4, 5]]
    x.columns = ["station", "name", "gu", "lat", "lon"]
    x = x.dropna(subset=["station"])
    x["station"] = x["station"].astype(str).str.replace(r"\.0$", "", regex=True).str.lstrip("0")
    return x.drop_duplicates("station")


def main():
    df = load_counts()
    days = pd.date_range(df.date.min(), df.date.max(), freq="D")
    stations = np.sort(df.station.unique())
    S, D, H = len(stations), len(days), 24
    s_idx = pd.Index(stations).get_indexer(df.station)
    d_idx = (df.date - days[0]).dt.days.values
    C = np.zeros((S, D, H), dtype=np.float32)
    np.add.at(C, (s_idx, d_idx, df.hour.values), df.n.values)
    print("cube", C.shape, C.sum())

    def shift(a, k):  # a[:, d-k, :]
        out = np.full_like(a, np.nan)
        out[:, k:] = a[:, :-k]
        return out

    daily = C.sum(2)                                   # S x D
    csum = np.concatenate([np.zeros((S, 1)), np.cumsum(daily, 1)], 1)
    past28 = np.full((S, D), np.nan)
    past28[:, 28:] = csum[:, 28:-1] - csum[:, :-29]   # d-28..d-1 합
    active = past28 > 0

    hcs = np.concatenate([np.zeros((S, 1, H), np.float32), np.cumsum(C, 1)], 1)
    hour28 = np.full_like(C, np.nan)
    hour28[:, 28:] = (hcs[:, 28:-1] - hcs[:, :-29]) / 28  # 같은 시간 지난 28일 평균

    feats = {
        "lag_1d": shift(C, 1),
        "lag_7d": shift(C, 7),
        "mean_4w_dow": (shift(C, 7) + shift(C, 14) + shift(C, 21) + shift(C, 28)) / 4,
        "hour_mean_28d": hour28,
        "day_mean_28d": np.repeat((past28 / 28)[:, :, None], H, 2),
        "yday_total": np.repeat(np.concatenate([np.full((S, 1), np.nan), daily[:, :-1]], 1)[:, :, None], H, 2),
    }

    mask = active & (days >= START_MODEL)[None, :]
    ss, dd = np.nonzero(mask)
    n = len(ss)
    print("active station-days", n, "rows", n * H)
    ss = np.repeat(ss, H); dd = np.repeat(dd, H); hh = np.tile(np.arange(H), n)
    out = pd.DataFrame({
        "station": pd.Categorical(stations[ss]),
        "date": days[dd],
        "hour": hh.astype(np.int8),
        "y": C[ss, dd, hh],
    })
    for k, v in feats.items():
        out[k] = v[ss, dd, hh].astype(np.float32)
    del C, hcs, hour28, feats

    # 달력
    out["dow"] = out.date.dt.dayofweek.astype(np.int8)
    out["holiday"] = out.date.isin(HOLIDAYS).astype(np.int8)
    out["offday"] = ((out.dow >= 5) | (out.holiday == 1)).astype(np.int8)
    out["month"] = out.date.dt.month.astype(np.int8)

    # 날씨 (서울 108 지점, 시간 단위)
    w = pd.read_parquet("data/weather_hourly.parquet").sort_values("time")
    w["wind"] = w["wind"].ffill()
    w["rain_3h"] = w["rain"].rolling(3, min_periods=1).sum()
    w["date"] = w.time.dt.normalize(); w["hour"] = w.time.dt.hour.astype(np.int8)
    w["rain_day"] = w.groupby("date")["rain"].transform("sum")
    wcols = ["temp", "rain", "rain_3h", "rain_day", "humid", "wind", "snow_depth"]
    w[wcols] = w[wcols].astype(np.float32)
    out = out.merge(w[["date", "hour"] + wcols], on=["date", "hour"], how="left")

    # 대여소 위치
    st = load_stations().set_index("station").reindex(stations)
    codes = out["station"].cat.codes.values          # 카테고리 순서 = stations 정렬 순서
    out["gu"] = pd.Categorical(st["gu"].values[codes])
    out["lat"] = st["lat"].values[codes].astype(np.float32)
    out["lon"] = st["lon"].values[codes].astype(np.float32)
    print("위치 없는 대여소 비중", out.lat.isna().mean())
    out.to_parquet("data/panel.parquet", index=False)
    print(out.shape, out.memory_usage(deep=True).sum() / 1e9, "GB")


if __name__ == "__main__":
    main()
