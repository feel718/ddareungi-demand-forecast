"""2025-02 시간대별 이용정보 파일은 다른 자료(거치대수량)로 잘못 올라가 있어,
대여이력(OA-15182, 2025.zip 안 2502.csv)에서 대여소 x 일자 x 시간 대여건수를 직접 만든다.
사용: python scripts/rebuild_from_history.py <대여이력 csv> <YYYYMM> [--compare]
--compare: 같은 달 시간대별 파일(data/hourly/YYYYMM.parquet)과 합계를 비교만 한다.
"""
import sys, pandas as pd
src, ym = sys.argv[1], sys.argv[2]
parts = []
for ch in pd.read_csv(src, encoding="cp949", usecols=[1, 2], dtype=str, chunksize=2_000_000):
    ch.columns = ["t", "station"]
    t = pd.to_datetime(ch["t"], errors="coerce")
    g = pd.DataFrame({"date": t.dt.normalize(), "hour": t.dt.hour, "station": ch["station"].str.strip().str.lstrip("0")})
    parts.append(g.dropna().groupby(["date", "hour", "station"], as_index=False).size())
df = pd.concat(parts).groupby(["date", "hour", "station"], as_index=False)["size"].sum().rename(columns={"size": "n"})
df["hour"] = df["hour"].astype(int); df["n"] = df["n"].astype("int32")
df = df[df.date.dt.strftime("%Y%m") == ym]
if "--compare" in sys.argv:
    ref = pd.read_parquet(f"data/hourly/{ym}.parquet")
    print("대여이력 합계", df.n.sum(), "시간대별 합계", ref.n.sum())
    m = ref.merge(df, on=["date", "hour", "station"], how="outer", suffixes=("_ref", "_hist")).fillna(0)
    print("칸 단위 상관", m[["n_ref", "n_hist"]].corr().iloc[0, 1], "일치 비율", (m.n_ref == m.n_hist).mean())
else:
    df.to_parquet(f"data/hourly/{ym}.parquet", index=False); print(ym, len(df), df.n.sum())
