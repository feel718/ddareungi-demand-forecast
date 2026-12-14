"""기상청 지상(ASOS) 시간자료, 서울(108) 2024-01-01 ~ 2026-06-30 수집.
환경변수 DATA_GO_KR_KEY 필요(data.go.kr 15057210 활용신청).
API는 한 번에 최대 999행·전날까지 조회 가능 → 한 달씩 요청.
"""
import os, time, requests, pandas as pd
KEY = os.environ["DATA_GO_KR_KEY"]
URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
rows = []
for start in pd.date_range("2024-01-01", "2026-06-01", freq="MS"):
    end = start + pd.offsets.MonthEnd(0)
    p = dict(serviceKey=KEY, pageNo=1, numOfRows=999, dataType="JSON", dataCd="ASOS", dateCd="HR",
             startDt=start.strftime("%Y%m%d"), startHh="00", endDt=end.strftime("%Y%m%d"), endHh="23", stnIds="108")
    for t in range(5):
        try:
            r = requests.get(URL, params=p, timeout=60); items = r.json()["response"]["body"]["items"]["item"]; break
        except Exception as e:
            time.sleep(3)
    rows += items; print(start.date(), len(items), flush=True)
w = pd.DataFrame(rows)
keep = {"tm": "time", "ta": "temp", "rn": "rain", "hm": "humid", "ws": "wind", "dsnw": "snow_depth"}
w = w[list(keep)].rename(columns=keep)
w["time"] = pd.to_datetime(w["time"])
for c in ["temp", "rain", "humid", "wind", "snow_depth"]:
    w[c] = pd.to_numeric(w[c], errors="coerce")
w[["rain", "snow_depth"]] = w[["rain", "snow_depth"]].fillna(0)  # 빈칸 = 강수/적설 없음
w[["temp", "humid", "wind"]] = w[["temp", "humid", "wind"]].interpolate(limit=3)
os.makedirs("data", exist_ok=True)
w.to_parquet("data/weather_hourly.parquet", index=False)
print(w.shape, w.isna().sum().to_dict())
