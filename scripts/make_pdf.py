"""웹 페이지(page/index.html)를 A4 PDF로 만든다. 실행: python scripts/make_pdf.py"""
import re, os
from weasyprint import HTML
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
s = open(f'{ROOT}/page/index.html', encoding='utf-8').read()
s = re.sub(r'<link[^>]+fonts\.googleapis[^>]+>', '', s)
s = s.replace('<details>', '<div>').replace('</details>', '</div>').replace('<summary>', '<h3 style="margin-top:10px">').replace('</summary>', '</h3>')
# PDF에서는 흰 바탕·고정 색으로, 두 장짜리 그림은 한 줄씩
CSS_TXT = '''
@page { size: A4; margin: 15mm 14mm; @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color: #888; } }
:root { --bg:#fff; --ink:#191919; --mut:#5f5f5f; --line:#e3e3e3; --card:#f7f8fa; --ok:#0a7d24; --warn:#b26b00; --bad:#c62828; }
body { font-family: "NanumBarunGothic", sans-serif; font-size: 9.6pt; line-height: 1.6; }
.pf { padding: 0; max-width: none; } h1 { font-size: 22pt; } .lede { font-size: 11pt; }
h2 { font-size: 13.5pt; margin: 18px 0 6px; } table { font-size: 8.8pt; } th { font-size: 8pt; }
.kv { font-size: 17pt; } .kl, .ks, .meta, .note, .foot { font-size: 8pt; } figcaption { font-size: 9pt; }
.kpis { display: flex; gap: 8px; } .kpis .card { flex: 1; }
.two { display: block; } .two figure { width: 100%; }
figure img { max-height: 105mm; object-fit: contain; }
'''
s = s.replace('</head>', f'<style>{CSS_TXT}</style></head>')   # 작성자 스타일보다 뒤에 넣어 덮어쓰기
HTML(string=s, base_url=f'{ROOT}/page/').write_pdf(f'{ROOT}/따릉이_수요예측_분석_포트폴리오.pdf')
print('PDF 완료')
