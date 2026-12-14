"""서울 열린데이터광장 따릉이 '이용정보(시간대별)'(OA-15245) 월별 CSV를 받아
대여소 x 일자 x 시간 대여건수로 집계해 data/hourly/YYYYMM.parquet로 저장한다.
원본 CSV(월 약 400MB)는 집계 후 지운다. 키 불필요.
사용: python scripts/collect_bike.py  (프로젝트 폴더에서)
"""
import os, sys, subprocess, pandas as pd

URL = "https://datafile.seoul.go.kr/bigfile/iot/inf/nio_download.do?&useCache=false"
REF = "https://data.seoul.go.kr/dataList/OA-15245/F/1/datasetView.do"
# 파일 목록의 seq 번호 (2026-12 기준 페이지에서 확인)
SEQ = {f"2024{m:02d}": 91 + m for m in range(1, 13)}
SEQ.update({f"2025{m:02d}": 103 + m for m in range(1, 13)})
SEQ.update({f"2026{m:02d}": 115 + m for m in range(1, 7)})

OUT = "data/hourly"; TMP = "/tmp/raw/hourly"
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)

def fetch(ym, seq):
    out = f"{OUT}/{ym}.parquet"
    if os.path.exists(out):
        return
    raw = f"{TMP}/{ym}.csv"
    for _ in range(4):
        subprocess.run(["curl", "-s", "--max-time", "1200", URL, "-H", f"Referer: {REF}",
                        "--data-urlencode", "infId=OA-15245", "--data-urlencode", "seqNo=",
                        "--data-urlencode", f"seq={seq}", "--data-urlencode", "infSeq=2",
                        "-o", raw])
        if os.path.exists(raw) and os.path.getsize(raw) > 10_000_000:
            break
    parts = []
    for enc in ("cp949", "utf-8-sig"):
        try:
            for ch in pd.read_csv(raw, encoding=enc, usecols=[0, 1, 2, 7], dtype=str, chunksize=2_000_000):
                ch.columns = ["date", "hour", "station", "n"]
                ch["n"] = pd.to_numeric(ch["n"], errors="coerce").fillna(0)
                parts.append(ch.groupby(["date", "hour", "station"], as_index=False)["n"].sum())
            break
        except UnicodeDecodeError:
            parts = []
    df = pd.concat(parts).groupby(["date", "hour", "station"], as_index=False)["n"].sum()
    df["date"] = pd.to_datetime(df["date"])
    df["hour"] = df["hour"].astype(int)
    df["station"] = df["station"].str.strip().str.lstrip("0")
    df["n"] = df["n"].astype("int32")
    df.to_parquet(out, index=False)
    os.remove(raw)
    print(ym, len(df), int(df.n.sum()), flush=True)

if __name__ == "__main__":
    yms = sys.argv[1:] or sorted(SEQ)
    for ym in yms:
        try:
            fetch(ym, SEQ[ym])
        except ValueError as e:   # 2025-02 파일은 내용이 '거치대수량' 자료로 잘못 올라가 있음
            print(ym, "열 구성이 다름, 건너뜀:", e, flush=True)
