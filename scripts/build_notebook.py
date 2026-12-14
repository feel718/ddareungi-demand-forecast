"""분석 노트북(ddareungi_demand.ipynb)을 만든다.
실행(프로젝트 폴더에서): python scripts/build_notebook.py && jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=-1 ddareungi_demand.ipynb
사전 준비: scripts/collect_bike.py, scripts/collect_weather.py, scripts/build_features.py
"""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 따릉이 수요 예측: 내일 이 대여소에서 몇 대가 빌려질까
서울 열린데이터광장 따릉이 이용정보(2024-01 ~ 2026-06, 9,920만 건)와 기상청 시간 날씨로 **대여소 × 시간 단위 대여 수요**를 예측하고,
LightGBM이 무엇을 보고 예측했는지 SHAP으로 풀어 봅니다.

**순서**: 데이터 → 시간 순서로 나누기 → H1 기준선과 비교 → H2·H3 날씨 효과 → H4 대여소 유형별 차이 → H5 2025년 이용 감소 → 정리
""")
code("""
import os, json, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl
import lightgbm as lgb, shap
mpl.rcParams.update({'font.family': 'NanumBarunGothic', 'axes.unicode_minus': False, 'figure.dpi': 110,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': '#666666',
    'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8,
    'axes.axisbelow': True, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})
INK, INK2, GRAY, LGRAY = '#191919', '#666666', '#9c9c9c', '#d4d4d4'
# 색 고정: 모델 = 파랑, 기준선 = 회색 / 변수 묶음: 과거 이용 = 파랑, 달력 = 청록, 날씨 = 주황, 위치 = 노랑
CM, CB = '#257de0', '#b9b9b9'
GC = {'과거 이용': '#257de0', '달력': '#00b894', '날씨': '#f47230', '위치': '#f2a600'}
TC = {'출퇴근형': '#257de0', '여가형': '#00b894', '생활형': '#9c9c9c'}
ROOT = '../' if os.path.exists('../figures') else ''
FIG, DATA, OUT = ROOT + 'figures/', ROOT + 'data/', ROOT + 'portfolio_data/'
os.makedirs(FIG, exist_ok=True); os.makedirs(OUT, exist_ok=True)
ST = {}
def save(fig, name): fig.savefig(FIG + name, dpi=160, bbox_inches='tight', facecolor='white')
""")

md("""
## 1. 데이터
| 자료 | 출처 | 쓰임 |
|---|---|---|
| 공공자전거 이용정보(시간대별) OA-15245 | 서울 열린데이터광장 | 대여소 × 일자 × 시간 대여 건수 (예측 대상) |
| 공공자전거 대여이력 OA-15182 | 서울 열린데이터광장 | 2025년 2월 시간대별 파일이 다른 자료(거치대 수량)로 잘못 올라가 있어 대여이력으로 복원. 2025년 1월로 대조해 보니 건수 합계 차이 2건, 칸 단위 일치 99.9% |
| 공공자전거 대여소 정보 OA-13252 (2026.6 기준) | 서울 열린데이터광장 | 자치구·위경도 |
| 지상(ASOS) 시간자료, 서울(108) | 기상청(공공데이터포털 15057210) | 기온·강수·습도·풍속·적설 |

`scripts/build_features.py`가 대여가 없던 시간을 0으로 채워 **대여소 × 시간 패널**을 만듭니다.
그날 이전 28일 동안 대여가 1건이라도 있었던 대여소만 '운영 중'으로 보고 남깁니다.
""")
code("""
import pyarrow.parquet as pq, pyarrow.dataset as ds
PANEL = DATA + 'panel.parquet'
def load(cols=None, start=None, end=None, frac=None, seed=0):
    # 패널이 5,800만 행이라 필요한 열·기간만, 필요하면 표본만 조각별로 읽는다
    d = ds.dataset(PANEL); flt = None
    if start: flt = ds.field('date') >= pd.Timestamp(start)
    if end:
        e = ds.field('date') < pd.Timestamp(end); flt = e if flt is None else flt & e
    rng = np.random.default_rng(seed); parts = []
    for b in d.to_batches(columns=cols, filter=flt, batch_size=2_000_000):
        t = b.to_pandas()
        parts.append(t.sample(frac=frac, random_state=int(rng.integers(1e9))) if frac else t)
    out = pd.concat(parts, ignore_index=True)
    for c in ('station', 'gu'):
        if c in out: out[c] = out[c].astype(str).astype('category') if c == 'station' else out[c].astype('category')
    return out
base = load(['station', 'date', 'hour', 'y', 'offday', 'rain_day'])
print(f'{len(base):,}행 · 대여소 {base.station.nunique():,}곳 · {base.date.min().date()} ~ {base.date.max().date()}')
ST.update(rows=len(base), stations=int(base.station.nunique()), total_rentals=int(base.y.sum()))
load(start='2026-06-01', end='2026-06-02').head()
""")

md("""
### 수요는 어떤 모양인가
하루 대여 합계와, 쉬는 날·일하는 날의 시간별 평균 모양부터 봅니다.
""")
code("""
daily = base.groupby('date').agg(y=('y', 'sum'), rain_day=('rain_day', 'first'), offday=('offday', 'first'))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [2.2, 1]})
a = ax[0]
a.plot(daily.index, daily.y.rolling(7, center=True).mean() / 1e4, color=INK, lw=2, label='7일 평균')
a.scatter(daily.index, daily.y / 1e4, s=6, color=LGRAY, zorder=1, label='하루 대여')
r = daily[daily.rain_day >= 10]
a.scatter(r.index, r.y / 1e4, s=12, color=GC['날씨'], zorder=2, label='하루 비 10mm 이상')
a.set_title('하루 대여 건수 (만 건)'); a.legend(loc='upper left', ncol=3, bbox_to_anchor=(0, 1.0)); a.set_ylim(0, 23)
import matplotlib.dates as mdates; a.xaxis.set_major_formatter(mdates.DateFormatter('%y.%m'))
b = ax[1]
prof = base.groupby(['offday', 'hour']).y.mean().unstack(0)
b.plot(prof.index, prof[0], color=CM, lw=2); b.plot(prof.index, prof[1], color=GC['달력'], lw=2)
b.text(8.3, prof[0][8], '일하는 날', color=INK, va='bottom'); b.text(10.5, prof[1][12] + .45, '쉬는 날', color=INK)
b.set_title('대여소 1곳의 시간별 평균 대여'); b.set_xticks(range(0, 24, 3)); b.set_xlabel('시')
save(fig, 'fig1_overview.png'); plt.show()
ST['rain_drop'] = float(1 - daily[(daily.rain_day >= 10)].y.mean() / daily[(daily.rain_day == 0)].y.mean())
print('비 10mm 이상 날 평균 대여 / 비 없는 날: {:.0%} 감소'.format(ST['rain_drop']))
""")

md("""
## 2. 시간 순서로 나누기
미래를 맞히는 모델이므로 섞어서 나누지 않고 **시간 순서로** 나눕니다. 시험 기간은 모델이 한 번도 보지 못한 2026년 상반기입니다.

| 구간 | 기간 | 쓰임 |
|---|---|---|
| 학습 | 2024-02 ~ 2025-06 | 모델 학습 (행이 많아 30%만 무작위 추출) |
| 검증 | 2025-07 ~ 2025-12 | 나무 개수 정하기(조기 종료) |
| 시험 | 2026-01 ~ 2026-06 | 최종 성적 (한 번만 사용) |

**다음 날 예측 조건**: 시차 변수는 모두 '어제까지' 값만 씁니다(어제 같은 시간, 지난주 같은 시간, 최근 4주 같은 요일·시간 평균, 최근 28일 같은 시간 평균 등).
날씨는 예보가 맞았다고 가정하고 실측값을 씁니다. 실제 운영에선 예보 오차만큼 성능이 낮아집니다.
""")
code("""
NAME = {'hour': '시간', 'dow': '요일', 'holiday': '공휴일', 'offday': '쉬는 날', 'month': '월',
        'temp': '기온', 'rain': '강수(그 시간)', 'rain_3h': '강수(최근 3시간)', 'rain_day': '강수(하루 합)',
        'humid': '습도', 'wind': '풍속', 'snow_depth': '적설',
        'lag_1d': '어제 같은 시간', 'lag_7d': '지난주 같은 시간', 'mean_4w_dow': '최근 4주 같은 요일·시간 평균',
        'hour_mean_28d': '최근 28일 같은 시간 평균', 'day_mean_28d': '최근 28일 하루 평균', 'yday_total': '어제 하루 합',
        'lat': '위도', 'lon': '경도', 'gu': '자치구'}
GROUP = {**{k: '달력' for k in ['hour', 'dow', 'holiday', 'offday', 'month']},
         **{k: '날씨' for k in ['temp', 'rain', 'rain_3h', 'rain_day', 'humid', 'wind', 'snow_depth']},
         **{k: '과거 이용' for k in ['lag_1d', 'lag_7d', 'mean_4w_dow', 'hour_mean_28d', 'day_mean_28d', 'yday_total']},
         **{k: '위치' for k in ['lat', 'lon', 'gu']}}
F = list(NAME)
COLS = ['station', 'date', 'y'] + F
tr = load(COLS, end='2025-07-01', frac=0.3)
va = load(COLS, start='2025-07-01', end='2026-01-01', frac=0.1)
te = load(COLS, start='2026-01-01')
# 자치구 범주를 세 구간에서 똑같이 맞춘다
GU = sorted(set(tr.gu.dropna().astype(str)))
for x in (tr, va, te): x['gu'] = pd.Categorical(x.gu.astype(str).where(x.gu.notna()), categories=GU)
print(f'학습 {len(tr):,} · 검증 {len(va):,} · 시험 {len(te):,}행')
ST.update(n_train=len(tr), n_valid=len(va), n_test=len(te))
""")

md("""
### 모델: LightGBM (포아송 손실)
대여 건수는 0이 많고 오른쪽으로 긴 '셈 자료'라서 포아송 손실을 씁니다. 이 경우 모델 안쪽 값은 로그 단위라, SHAP 값을 `exp(값) - 1`로 바꾸면 **'수요를 몇 % 올리거나 내렸나'**로 읽을 수 있습니다.
""")
code("""
model = lgb.LGBMRegressor(objective='poisson', n_estimators=3000, learning_rate=0.08, num_leaves=127,
                          min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=0, verbose=-1)
model.fit(tr[F], tr.y, eval_set=[(va[F], va.y)], eval_metric='l1',
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)])
ST['best_iter'] = int(model.best_iteration_); print('나무 개수', model.best_iteration_)
te['pred'] = model.predict(te[F])
del tr, va
""")

md("""
## 3. H1. 모델이 단순 기준선보다 얼마나 나은가
기준선은 운영 현장에서 바로 쓸 수 있는 '어림셈'입니다.
- **지난주 같은 요일·시간** (가설에서 정한 비교 대상)
- **최근 4주 같은 요일·시간 평균** (가장 강한 어림셈)
- **어제 같은 시간**

평가 지표: 평균절대오차(MAE, 한 칸에서 평균 몇 건 틀리나), 평균제곱근오차(RMSE, 큰 오차에 더 민감), 가중 절대 백분율 오차(WAPE = 오차 합 ÷ 실제 합)
""")
code("""
y = te.y.values
def metrics(pred):
    e = y - pred
    return {'MAE': np.abs(e).mean(), 'RMSE': np.sqrt((e ** 2).mean()), 'WAPE': np.abs(e).sum() / y.sum()}
cands = {'어제 같은 시간': te.lag_1d.values, '지난주 같은 요일·시간': te.lag_7d.values,
         '최근 4주 같은 요일·시간 평균': te.mean_4w_dow.values, 'LightGBM': te.pred.values}
M = pd.DataFrame({k: metrics(v) for k, v in cands.items()}).T
M['MAE 개선율(지난주 대비)'] = 1 - M.MAE / M.loc['지난주 같은 요일·시간', 'MAE']
M['MAE 개선율(4주 평균 대비)'] = 1 - M.MAE / M.loc['최근 4주 같은 요일·시간 평균', 'MAE']
M.to_csv(OUT + 'metrics.csv')
ST.update(mae_model=M.loc['LightGBM', 'MAE'], mae_lag7=M.loc['지난주 같은 요일·시간', 'MAE'],
          mae_4w=M.loc['최근 4주 같은 요일·시간 평균', 'MAE'], mae_lag1=M.loc['어제 같은 시간', 'MAE'],
          wape_model=M.loc['LightGBM', 'WAPE'], wape_4w=M.loc['최근 4주 같은 요일·시간 평균', 'WAPE'],
          rmse_model=M.loc['LightGBM', 'RMSE'], rmse_4w=M.loc['최근 4주 같은 요일·시간 평균', 'RMSE'],
          imp_lag7=M.loc['LightGBM', 'MAE 개선율(지난주 대비)'], imp_4w=M.loc['LightGBM', 'MAE 개선율(4주 평균 대비)'])
M.round(3)
""")
code("""
# 시간대별 MAE, 비 오는 시간 따로
te['ae_m'] = np.abs(te.y - te.pred); te['ae_b'] = np.abs(te.y - te.mean_4w_dow)
byh = te.groupby('hour')[['ae_m', 'ae_b']].mean()
wet = te.rain > 0
rain_cmp = pd.DataFrame({'비 오는 시간': te[wet][['ae_m', 'ae_b']].mean(), '비 안 오는 시간': te[~wet][['ae_m', 'ae_b']].mean()}).T
rain_cmp['개선율'] = 1 - rain_cmp.ae_m / rain_cmp.ae_b
ST.update(imp_wet=float(rain_cmp.loc['비 오는 시간', '개선율']), imp_dry=float(rain_cmp.loc['비 안 오는 시간', '개선율']))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1, 1.5]})
a = ax[0]
order = ['어제 같은 시간', '지난주 같은 요일·시간', '최근 4주 같은 요일·시간 평균', 'LightGBM']
a.barh(range(4), M.loc[order, 'MAE'], color=[CB, CB, CB, CM], height=.6)
for i, k in enumerate(order):
    a.text(M.loc[k, 'MAE'] + .02, i, f"{M.loc[k, 'MAE']:.2f}건", va='center', color=INK)
a.set_yticks(range(4), order); a.set_title('시험 기간(2026년 1~6월) 평균 절대 오차'); a.set_xlabel('대여소·시간 한 칸당 평균 오차(건)')
a.set_xlim(0, M.MAE.max() * 1.25); a.grid(axis='y', visible=False)
b = ax[1]
b.plot(byh.index, byh.ae_b, color=CB, lw=2); b.plot(byh.index, byh.ae_m, color=CM, lw=2)
b.text(18.3, byh.ae_b[18], '4주 평균', color=INK, va='bottom'); b.text(18.3, byh.ae_m[18] - .05, 'LightGBM', color=INK, va='top')
b.set_title('시간대별 평균 절대 오차'); b.set_xticks(range(0, 24, 3)); b.set_xlabel('시'); b.set_ylabel('건')
save(fig, 'fig2_metrics.png'); plt.show()
rain_cmp.round(3)
""")
code("""
# 서울 전체 하루 합계와 대표 대여소 일주일
d = te.groupby('date')[['y', 'pred', 'mean_4w_dow']].sum()
ST['daily_mape_model'] = float((np.abs(d.y - d.pred) / d.y).mean()); ST['daily_mape_4w'] = float((np.abs(d.y - d.mean_4w_dow) / d.y).mean())
d.to_csv(OUT + 'test_daily.csv')
top = te.groupby('station', observed=True).y.sum().idxmax()
stn = pd.read_excel(DATA + 'stations_2606.xlsx', header=None, skiprows=5).iloc[:, [0, 1]]
stn.columns = ['station', 'name']; stn['station'] = stn.station.astype(str).str.replace(r'\\.0$', '', regex=True)
SNAME = dict(zip(stn.station, stn.name.astype(str).str.strip()))
# 비 오는 평일이 낀 주 찾기
rd = te[(te.station == top)].groupby('date').agg(r=('rain_day', 'first'), off=('offday', 'first'))
wd = rd[(rd.r >= 10) & (rd.off == 0)].index
start = (wd[0] - pd.Timedelta(days=wd[0].dayofweek)) if len(wd) else pd.Timestamp('2026-04-06')
wk = te[(te.station == top) & (te.date >= start) & (te.date < start + pd.Timedelta(days=7))].sort_values(['date', 'hour'])
wk['t'] = wk.date + pd.to_timedelta(wk.hour, 'h')
wk[['t', 'y', 'pred', 'mean_4w_dow', 'rain']].to_csv(OUT + 'station_week.csv', index=False)
ST.update(top_station=SNAME.get(str(top), str(top)), week_start=str(start.date()))
fig, ax = plt.subplots(2, 1, figsize=(13, 7.5))
a = ax[0]
a.plot(d.index, d.y / 1e4, color=INK, lw=2); a.plot(d.index, d.pred / 1e4, color=CM, lw=1.6); a.plot(d.index, d.mean_4w_dow / 1e4, color=CB, lw=1.4, ls='--')
a.set_title('서울 전체 하루 대여 (만 건): 실제 vs 예측, 2026년 1~6월')
a.legend(['실제', 'LightGBM', '4주 평균'], loc='upper left', ncol=3)
b = ax[1]
for t_ in wk.t[wk.rain > 0]: b.axvspan(t_, t_ + pd.Timedelta(hours=1), color=GC['날씨'], alpha=.15, lw=0)
l1, = b.plot(wk.t, wk.y, color=INK, lw=1.8); l2, = b.plot(wk.t, wk.pred, color=CM, lw=1.6); l3, = b.plot(wk.t, wk.mean_4w_dow, color=CB, lw=1.4, ls='--')
b.set_title(f"{ST['top_station']} 대여소, {start:%Y-%m-%d} 주간 (시간별, 주황 배경 = 비 오는 시간)")
b.legend([l1, l2, l3], ['실제', 'LightGBM', '4주 평균'], loc='upper left', ncol=3)
import matplotlib.dates as mdates
b.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d(%a)'))
save(fig, 'fig3_actual_vs_pred.png'); plt.show()
print('하루 합계 평균 절대 백분율 오차: 모델 {:.1%}, 4주 평균 {:.1%}'.format(ST['daily_mape_model'], ST['daily_mape_4w']))
""")

md("""
## 4. SHAP: 모델은 무엇을 보고 예측했나
시험 기간에서 무작위 4만 칸을 뽑아 TreeExplainer로 변수별 기여를 계산합니다.
""")
code("""
sm = te.sample(40000, random_state=1)
expl = shap.TreeExplainer(model)
sv = expl.shap_values(sm[F])
S = pd.DataFrame(sv, columns=F, index=sm.index)
imp = S.abs().mean().sort_values()
imp_df = pd.DataFrame({'변수': [NAME[k] for k in imp.index], '묶음': [GROUP[k] for k in imp.index], '평균 |SHAP|': imp.values})
imp_df.to_csv(OUT + 'shap_importance.csv', index=False)
grp = S.abs().T.groupby(pd.Series(GROUP)).sum().T.mean()
ST['group_share'] = (grp / grp.sum()).round(4).to_dict()
fig, ax = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={'width_ratios': [1.6, 1]})
a = ax[0]
a.barh(range(len(imp)), imp.values, color=[GC[GROUP[k]] for k in imp.index], height=.65)
a.set_yticks(range(len(imp)), [NAME[k] for k in imp.index]); a.grid(axis='y', visible=False)
a.set_title('변수별 영향력 (평균 |SHAP|, 로그 단위)')
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=c, label=g) for g, c in GC.items()], loc='lower right')
b = ax[1]
gs = (grp / grp.sum()).sort_values()
b.barh(range(len(gs)), gs.values * 100, color=[GC[g] for g in gs.index], height=.6)
for i, v in enumerate(gs.values): b.text(v * 100 + 1, i, f'{v:.0%}', va='center', color=INK)
b.set_yticks(range(len(gs)), gs.index); b.set_xlim(0, gs.max() * 125); b.grid(axis='y', visible=False)
b.set_title('묶음별 영향력 비중'); b.set_xlabel('%')
save(fig, 'fig4_shap_importance.png'); plt.show()
ST['weather_rank'] = [NAME[k] for k in imp[[k for k in F if GROUP[k] == '날씨']].sort_values(ascending=False).index]
print('날씨 변수 영향력 순위:', ST['weather_rank'])
""")

md("""
## 5. H2·H3. 비와 기온은 수요를 얼마나 움직이나
포아송 모델이라 SHAP 값을 `exp(SHAP) - 1`로 바꾸면 '다른 조건이 같을 때 이 변수 때문에 수요가 몇 % 달라졌나'가 됩니다.
비는 세 변수(그 시간·최근 3시간·하루 합)를 합쳐 '비 효과'로 봅니다.
""")
code("""
pct = lambda v: (np.exp(v) - 1) * 100
rain_eff = S[['rain', 'rain_3h', 'rain_day']].sum(1)
bins = [-.1, 0, 1, 3, 10, 200]; labels = ['0', '0.1~1', '1~3', '3~10', '10 이상']
rb = pd.cut(sm.rain, bins, labels=labels)
rain_tab = pd.DataFrame({'효과(%)': pct(rain_eff.groupby(rb, observed=True).mean()), '칸 수': rb.value_counts()}).reindex(labels)
rain_tab.to_csv(OUT + 'rain_effect.csv')
# 기온: 1도 구간 평균
tb = sm.temp.round()
temp_curve = pd.DataFrame({'효과(%)': pct(S.temp.groupby(tb).mean()), 'n': tb.value_counts()}).sort_index()
temp_curve = temp_curve[temp_curve.n >= 100]
temp_curve.to_csv(OUT + 'temp_effect.csv')
peak = temp_curve['효과(%)'].idxmax()
ST.update(rain_eff_10=float(rain_tab.loc['10 이상', '효과(%)']), rain_eff_1_3=float(rain_tab.loc['1~3', '효과(%)']),
          rain_eff_light=float(rain_tab.loc['0.1~1', '효과(%)']), temp_peak=float(peak),
          temp_eff_peak=float(temp_curve.loc[peak, '효과(%)']), temp_eff_min=float(temp_curve['효과(%)'].min()),
          temp_min_at=float(temp_curve['효과(%)'].idxmin()),
          temp_eff_hot=float(temp_curve.loc[temp_curve.index >= 32, '효과(%)'].mean()) if (temp_curve.index >= 32).any() else None)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
a = ax[0]
a.bar(range(len(rain_tab)), rain_tab['효과(%)'], color=GC['날씨'], width=.6)
for i, v in enumerate(rain_tab['효과(%)']): a.text(i, v + (2 if v > 0 else -2), f'{v:+.0f}%', ha='center', va='bottom' if v > 0 else 'top', color=INK)
a.set_xticks(range(len(rain_tab)), labels); a.set_xlabel('그 시간 강수량(mm)'); a.axhline(0, color=GRAY, lw=1)
a.set_title('H2. 비가 바꾼 수요 (%)'); a.set_ylim(rain_tab['효과(%)'].min() * 1.2, 25)
b = ax[1]
b.scatter(sm.temp, pct(S.temp), s=2, color=LGRAY, zorder=1)
b.plot(temp_curve.index, temp_curve['효과(%)'], color=GC['날씨'], lw=2.4, zorder=2)
b.axhline(0, color=GRAY, lw=1); b.axvline(peak, color=GRAY, lw=1, ls=':')
b.text(peak + .5, temp_curve['효과(%)'].max(), f'가장 높은 {peak:.0f}℃', color=INK)
b.set_title('H3. 기온이 바꾼 수요 (%)'); b.set_xlabel('기온(℃)'); b.set_ylim(-80, 50)
save(fig, 'fig5_weather_effect.png'); plt.show()
display(rain_tab.round(1)); print('기온 효과 정점', peak, '℃')
""")

md("""
## 6. H4. 대여소 유형마다 수요를 움직이는 요인이 다른가
학습 기간(2024-02 ~ 2025-06) 이용 모양으로 대여소를 세 유형으로 나눕니다.
- **출퇴근형**: 일하는 날 대여 중 출퇴근 시간(7~9시, 17~19시) 비중이 상위 25%
- **여가형**: (출퇴근형이 아니면서) 쉬는 날 하루 대여 ÷ 일하는 날 하루 대여 비율이 상위 25%
- **생활형**: 나머지
""")
code("""
h = base[base.date < '2025-07-01']
work = h[h.offday == 0]
commute = work[work.hour.isin([7, 8, 9, 17, 18, 19])].groupby('station', observed=True).y.sum() / work.groupby('station', observed=True).y.sum()
dd_ = h.groupby(['station', 'offday'], observed=True).y.sum() / h.groupby(['station', 'offday'], observed=True).date.nunique()
dd_ = dd_.unstack()
off_ratio = dd_[1] / dd_[0]
tp = pd.DataFrame({'commute': commute, 'off_ratio': off_ratio, 'vol': h.groupby('station', observed=True).y.sum()}).dropna()
tp = tp[tp.vol >= 500]   # 너무 한산한 대여소는 비율이 흔들려 제외
tp['type'] = '생활형'
tp.loc[tp.off_ratio >= tp.off_ratio.quantile(.75), 'type'] = '여가형'
tp.loc[tp.commute >= tp.commute.quantile(.75), 'type'] = '출퇴근형'
tp['name'] = [SNAME.get(str(s), '') for s in tp.index]
ST['type_n'] = tp.type.value_counts().to_dict()
ST['type_examples'] = {t: tp[tp.type == t].sort_values('vol', ascending=False).name.head(4).tolist() for t in TC}
tp.to_csv(OUT + 'station_types.csv')
print(ST['type_n']); print(ST['type_examples'])
""")
code("""
# (1) 실제 자료: 비 오는 시간 대여가 '평소(최근 28일 같은 시간 평균)'의 몇 %였나, (2) 모델 SHAP이 본 비 효과, (3) 비 오는 시간 모델의 과대·과소 예측
te['type'] = te.station.astype(str).map(tp.type); sm['type'] = sm.station.astype(str).map(tp.type)
day = te.hour.between(7, 21)
rows = []
for t in TC:
    m = (te.type == t) & day; wet_ = m & (te.rain > 0); dry_ = m & (te.rain == 0)
    ratio_wet = te.loc[wet_, 'y'].sum() / te.loc[wet_, 'hour_mean_28d'].sum()
    ratio_dry = te.loc[dry_, 'y'].sum() / te.loc[dry_, 'hour_mean_28d'].sum()
    ms = (sm.type == t) & sm.hour.between(7, 21) & (sm.rain > 0)
    rows.append({'유형': t, '대여소 수': int((tp.type == t).sum()),
                 '실제: 비 오는 시간 수요 변화(%)': (ratio_wet / ratio_dry - 1) * 100,
                 '모델 SHAP: 비 효과(%)': pct(rain_eff[ms].mean()),
                 '비 오는 시간 예측 ÷ 실제 − 1(%)': (te.loc[wet_, 'pred'].sum() / te.loc[wet_, 'y'].sum() - 1) * 100,
                 '맑은 시간 예측 ÷ 실제 − 1(%)': (te.loc[dry_, 'pred'].sum() / te.loc[dry_, 'y'].sum() - 1) * 100,
                 '비 오는 시간 MAE 개선율': 1 - np.abs(te.loc[wet_, 'y'] - te.loc[wet_, 'pred']).mean() / np.abs(te.loc[wet_, 'y'] - te.loc[wet_, 'mean_4w_dow']).mean()})
TE = pd.DataFrame(rows).set_index('유형'); TE.to_csv(OUT + 'type_effects.csv')
ST['type_effects'] = TE.round(4).to_dict()
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, col, ttl in zip(ax, ['실제: 비 오는 시간 수요 변화(%)', '모델 SHAP: 비 효과(%)', '비 오는 시간 예측 ÷ 실제 − 1(%)'],
                        ['실제 자료: 비 오면 수요가', '모델이 본 비 효과 (SHAP)', '비 오는 시간 모델 예측 치우침']):
    v = TE[col]
    a.bar(range(3), v, color=[TC[t] for t in TE.index], width=.6)
    for i, x in enumerate(v): a.text(i, x + (1.5 if x >= 0 else -1.5), f'{x:+.0f}%', ha='center', va='bottom' if x >= 0 else 'top', color=INK)
    a.set_xticks(range(3), TE.index); a.axhline(0, color=GRAY, lw=1); a.set_title(ttl)
    lo, hi = min(0, v.min()), max(0, v.max()); a.set_ylim(lo * 1.3 - 5, hi * 1.3 + 5); a.grid(axis='x', visible=False)
fig.suptitle('H4. 대여소 유형별 비의 영향 (2026년 1~6월, 7~21시)', x=.01, ha='left', fontweight='bold', fontsize=13)
fig.tight_layout(); save(fig, 'fig6_station_types.png'); plt.show()
TE.round(3)
""")

md("""
## 7. H5. 2025년 이용 감소는 날씨 탓이었나
2026년 1월 '날씨는 더 따뜻했는데 따릉이 이용량 15% 감소' 보도가 있었습니다. 날씨·달력만으로 **서울 전체 하루 대여**를 설명하는 작은 모델을 2024년 자료로만 학습한 뒤,
2025년과 2026년 상반기를 예측해 '날씨로 기대되는 대여'와 실제를 비교합니다. 실제가 기대보다 체계적으로 낮다면 날씨 밖의 이유(대여소·자전거 공급, 대체 수단 등)가 있다는 뜻입니다.
""")
code("""
w = pd.read_parquet(DATA + 'weather_hourly.parquet'); w['date'] = w.time.dt.normalize()
wd_ = w[w.time.dt.hour.between(7, 21)]   # 낮 시간(7~21시)
day_t = wd_.groupby('date').agg(temp=('temp', 'mean'), tmax=('temp', 'max'), humid=('humid', 'mean'), wind=('wind', 'mean'), rain_day=('rain', 'sum'))
day_t = day_t.join(w.groupby('date').agg(rain=('rain', 'sum'), snow=('snow_depth', 'max')))
hourly = pd.concat([pd.read_parquet(f) for f in sorted(__import__('glob').glob(DATA + 'hourly/*.parquet'))])
tot = hourly.groupby('date').n.sum().rename('y')
D = day_t.join(tot, how='inner'); D = D[D.index >= '2024-01-01']
D['dow'] = D.index.dayofweek; D['month'] = D.index.month; D['doy'] = D.index.dayofyear
import runpy; HOLIDAYS = runpy.run_path(ROOT + 'scripts/build_features.py')['HOLIDAYS']
D['offday'] = ((D.dow >= 5) | D.index.isin(HOLIDAYS)).astype(int)
DF = ['temp', 'tmax', 'humid', 'wind', 'rain', 'rain_day', 'snow', 'dow', 'offday', 'doy']
tr24 = D[D.index < '2025-01-01']
m5 = lgb.LGBMRegressor(objective='poisson', n_estimators=400, learning_rate=0.03, num_leaves=8, min_child_samples=10, verbose=-1, random_state=0)
m5.fit(tr24[DF].astype(float), tr24.y)
D['expect'] = m5.predict(D[DF].astype(float))
mon = D.resample('MS')[['y', 'expect']].sum(); mon['비율'] = mon.y / mon.expect - 1
mon.to_csv(OUT + 'h5_monthly.csv')
y24, y25 = D.loc['2024', 'y'].sum(), D.loc['2025', 'y'].sum()
ST.update(y2024=int(y24), y2025=int(y25), yoy=float(y25 / y24 - 1),
          gap2025=float(D.loc['2025', 'y'].sum() / D.loc['2025', 'expect'].sum() - 1),
          gap2026=float(D.loc['2026', 'y'].sum() / D.loc['2026', 'expect'].sum() - 1),
          h1_2025=float(D.loc['2025-01':'2025-06', 'y'].sum() / D.loc['2024-01':'2024-06', 'y'].sum() - 1),
          h1_2026=float(D.loc['2026-01':'2026-06', 'y'].sum() / D.loc['2025-01':'2025-06', 'y'].sum() - 1))
# 운영 대여소 수 (월별, 대여 1건 이상)
act = hourly.assign(m=hourly.date.dt.to_period('M')).groupby('m').station.nunique()
ST['stations_2024_avg'] = float(act[act.index.year == 2024].mean()); ST['stations_2025_avg'] = float(act[act.index.year == 2025].mean())
per_st = (mon.y / act.values)
ST['per_station_yoy'] = float(per_st['2025'].sum() / per_st['2024'].sum() - 1)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={'width_ratios': [1.6, 1]})
a = ax[0]
a.plot(mon.index, mon.y / 1e4, color=INK, lw=2, marker='o', ms=4); a.plot(mon.index, mon.expect / 1e4, color=GC['날씨'], lw=2, ls='--')
a.axvspan(pd.Timestamp('2024-01-01'), pd.Timestamp('2024-12-31'), color='#f2f2f2', zorder=0)
a.text(pd.Timestamp('2024-02-01'), mon.y.max() / 1e4 * 1.02, '학습(2024)', color=INK2)
a.text(mon.index[-1], mon.y.iloc[-1] / 1e4, ' 실제', color=INK, va='center'); a.text(mon.index[-1], mon.expect.iloc[-1] / 1e4, ' 날씨로 기대', color=INK, va='bottom')
a.set_title('월별 대여 (만 건): 실제 vs 2024년 기준 날씨로 기대되는 값')
b = ax[1]
mm = mon[mon.index >= '2025-01-01']
b.bar(mm.index, mm['비율'] * 100, width=20, color=[CM if v < 0 else GC['달력'] for v in mm['비율']])
b.axhline(0, color=GRAY, lw=1); b.set_title('실제가 기대보다 몇 % 적었나')
import matplotlib.dates as mdates
for x in ax: x.xaxis.set_major_formatter(mdates.DateFormatter('%y.%m'))
b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
save(fig, 'fig7_decline.png'); plt.show()
print('2025 vs 2024 연간 {:+.1%}, 2025 실제 vs 날씨 기대 {:+.1%}, 2026 상반기 {:+.1%}'.format(ST['yoy'], ST['gap2025'], ST['gap2026']))
print('운영 대여소(월평균) 2024 {:.0f} → 2025 {:.0f}, 대여소당 대여 {:+.1%}'.format(ST['stations_2024_avg'], ST['stations_2025_avg'], ST['per_station_yoy']))
""")

md("""
## 8. 정리
결과 숫자는 `portfolio_data/stats.json`에 저장하고, README와 웹 페이지가 이 값을 씁니다.
""")
code("""
def conv(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, pd.Timestamp): return str(o.date())
    return str(o)
json.dump(ST, open(OUT + 'stats.json', 'w'), ensure_ascii=False, indent=1, default=conv)
print(json.dumps(ST, ensure_ascii=False, indent=1, default=conv))
""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'ddareungi_demand.ipynb')
print('written')
