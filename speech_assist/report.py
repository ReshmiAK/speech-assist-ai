"""Printable therapy / practice report as a self-contained HTML page."""
from datetime import datetime
from html import escape

CSS = """
*{box-sizing:border-box}body{margin:0;background:#f3f4f6;color:#111827;
font:15px/1.5 'Segoe UI',system-ui,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:28px 20px 60px}
header{background:linear-gradient(135deg,#1d4ed8,#6d28d9);color:#fff;border-radius:16px;
padding:26px 30px;margin-bottom:20px}
header h1{margin:0 0 4px;font-size:26px}header p{margin:0;opacity:.85}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:20px}
.kpi{background:#fff;border-radius:14px;padding:16px 18px;box-shadow:0 1px 3px #0001}
.kpi b{display:block;font-size:30px;line-height:1.1}.kpi span{color:#6b7280;font-size:13px}
.card{background:#fff;border-radius:14px;padding:20px 24px;margin-bottom:18px;
box-shadow:0 1px 3px #0001}
.card h2{margin:0 0 14px;font-size:17px}
.row{display:grid;grid-template-columns:150px 1fr 46px;align-items:center;gap:10px;
margin:7px 0}
.row .lbl{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar{background:#e5e7eb;border-radius:99px;height:12px;overflow:hidden}
.bar i{display:block;height:100%;border-radius:99px;background:#3b82f6}
.good i{background:#16a34a}.warn i{background:#f59e0b}.bad i{background:#dc2626}
.num{text-align:right;color:#374151;font-variant-numeric:tabular-nums}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.days{display:flex;align-items:flex-end;gap:10px;height:150px;padding-top:8px}
.day{flex:1;text-align:center;font-size:12px;color:#6b7280}
.day i{display:block;margin:0 auto 4px;width:70%;max-width:46px;border-radius:6px 6px 0 0;
background:#3b82f6}.day b{display:block;color:#111827}
table{width:100%;border-collapse:collapse;font-size:14px}
th{text-align:left;color:#6b7280;font-weight:600;border-bottom:2px solid #e5e7eb;padding:6px 8px}
td{padding:7px 8px;border-bottom:1px solid #f1f5f9;vertical-align:top}
.tag{display:inline-block;padding:1px 9px;border-radius:99px;background:#fef3c7;color:#92400e;
font-size:12px}.muted{color:#9ca3af}
footer{color:#9ca3af;font-size:12px;text-align:center;margin-top:24px}
@media print{body{background:#fff}.card,.kpi{box-shadow:none;border:1px solid #e5e7eb}}
@media(max-width:700px){.kpis{grid-template-columns:1fr 1fr}.cols{grid-template-columns:1fr}}
"""


def _pct(v):
    return "n/a" if v is None else f"{v}%"


def _tone(v):
    return "good" if v is None or v >= 85 else "warn" if v >= 65 else "bad"


def _bars(items, empty="Nothing recorded yet."):
    if not items:
        return f'<p class="muted">{empty}</p>'
    top = max(c for _, c in items) or 1
    rows = []
    for label, c in items:
        rows.append(f'<div class="row"><span class="lbl">{escape(str(label))}</span>'
                    f'<div class="bar"><i style="width:{100 * c / top:.0f}%"></i></div>'
                    f'<span class="num">{c}</span></div>')
    return "".join(rows)


def build_html(p) -> str:
    log = p.read_log()
    overall, session = p.overall_fluency(), p.session_fluency()

    types = sorted(p.type_counts.items(), key=lambda x: -x[1])
    types = [(k.replace("_", " "), v) for k, v in types]

    days = ""
    trend = p.trend()[-14:]
    if trend:
        for d, v in trend:
            h = max(4, round(v * 1.3))
            days += (f'<div class="day"><b>{v}%</b><i style="height:{h}px"></i>'
                     f'{d[5:]}</div>')
        days = f'<div class="days">{days}</div>'
    else:
        days = '<p class="muted">No sessions recorded yet.</p>'

    practice = ""
    for w, n, sm in p.my_word_stats():
        if sm is None:
            practice += (f'<div class="row"><span class="lbl">{escape(w)}</span>'
                         f'<div class="bar"></div><span class="num muted">-</span></div>')
        else:
            practice += (f'<div class="row"><span class="lbl">{escape(w)} '
                         f'<span class="muted">({n}x)</span></span>'
                         f'<div class="bar {_tone(sm)}"><i style="width:{sm}%"></i></div>'
                         f'<span class="num">{sm}%</span></div>')
    practice = practice or '<p class="muted">No practice words set. Add them in Voice &amp; settings.</p>'

    recent = ""
    for r in reversed(log[-15:]):
        recent += (f'<tr><td class="muted">{escape(r["time"].replace("T", " "))}</td>'
                   f'<td><span class="tag">{escape(r["type"].replace("_", " "))}</span></td>'
                   f'<td><b>{escape(r["word"])}</b> <span class="muted">{escape(r["detail"])}</span></td>'
                   f'<td>{escape(r["sentence"])}</td></tr>')
    recent = (f'<table><tr><th>When</th><th>Type</th><th>Word</th><th>Sentence</th></tr>{recent}</table>'
              if recent else '<p class="muted">No stammers recorded yet.</p>')

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Therapy report - {escape(p.name)}</title><style>{CSS}</style></head><body><div class="wrap">
<header><h1>Therapy &amp; practice report</h1>
<p>{escape(p.name)} &middot; generated {datetime.now():%d %b %Y, %H:%M}</p></header>

<div class="kpis">
<div class="kpi"><b>{_pct(overall)}</b><span>Overall fluency</span></div>
<div class="kpi"><b>{_pct(session)}</b><span>This session</span></div>
<div class="kpi"><b>{p.stammer_total}</b><span>Stammers detected</span></div>
<div class="kpi"><b>{len(p.history)}</b><span>Days practised</span></div></div>

<div class="card"><h2>Fluency by day</h2>{days}</div>

<div class="cols">
<div class="card"><h2>Types of stammer</h2>{_bars(types)}</div>
<div class="card"><h2>Sounds that trigger it most</h2>{_bars(p.tricky_sounds(8))}</div></div>

<div class="cols">
<div class="card"><h2>Words stammered on most</h2>{_bars(p.tricky_words(10))}</div>
<div class="card"><h2>My practice words <span class="muted">(said smoothly)</span></h2>{practice}</div></div>

<div class="card"><h2>Most recent stammers</h2>{recent}</div>
<footer>Generated by Speech Assist AI. Full list of stammers is in the exported CSV.</footer>
</div></body></html>"""
