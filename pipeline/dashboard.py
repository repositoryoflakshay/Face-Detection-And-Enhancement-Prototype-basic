"""
pipeline/dashboard.py
─────────────────────
Stage 4: HTML dashboard generator
"""

import base64
import json
import logging
import webbrowser
from pathlib import Path

logger = logging.getLogger(__name__)


def _img_to_base64(path: Path) -> str:
    if not path.exists():
        return ""
    suffix  = path.suffix.lower().lstrip(".")
    mime    = "jpeg" if suffix in ("jpg", "jpeg") else suffix
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/{mime};base64,{encoded}"


def _bar(value, min_val, max_val, pass_flag: bool) -> str:
    pct   = max(0, min(100, (value - min_val) / max(max_val - min_val, 1) * 100))
    color = "#22c55e" if pass_flag else "#ef4444"
    return (
        f'<div style="background:#e5e7eb;border-radius:4px;height:6px;width:100%;margin-top:3px">'
        f'<div style="background:{color};width:{pct:.0f}%;height:100%;border-radius:4px"></div>'
        f'</div>'
    )


def _build_card(record: dict, orig_dir: Path, enhanced_dir: Path, idx: int) -> str:
    fname    = record["file"]
    q        = record.get("quality", {})
    orig_b64 = _img_to_base64(orig_dir     / fname)
    enh_b64  = _img_to_base64(enhanced_dir / fname)

    overall   = q.get("overall_pass", False)
    badge_cls = "pass" if overall else "fail"
    badge_txt = "PASS" if overall else "FAIL"

    def row(key, min_v, max_v, ref=False):
        m    = q.get(key, {})
        val  = m.get("value", "—")
        flag = m.get("pass", False)
        lbl  = m.get("label", key)
        bar  = _bar(float(val), min_v, max_v, flag) if isinstance(val, (int, float)) else ""
        dot  = "&#10003;" if flag else "&#10007;"
        clr  = "#16a34a" if flag else "#dc2626"
        # Reference metrics shown in grey
        if ref:
            dot = "&#8212;"
            clr = "#9ca3af"
        return (
            f'<tr>'
            f'<td style="padding:4px 8px;color:#6b7280;font-size:11px">{lbl}</td>'
            f'<td style="padding:4px 8px;font-size:12px;font-weight:500">{val}</td>'
            f'<td style="padding:4px 8px;color:{clr};font-size:12px">{dot}</td>'
            f'</tr>'
            f'<tr><td colspan="3" style="padding:0 8px 4px">{bar}</td></tr>'
        )

    orig_img = (
        f'<img src="{orig_b64}" style="width:100%;border-radius:6px" alt="original">'
        if orig_b64 else
        '<div style="background:#f3f4f6;height:120px;border-radius:6px;'
        'display:flex;align-items:center;justify-content:center;'
        'color:#9ca3af;font-size:11px">No original</div>'
    )
    enh_img = (
        f'<img src="{enh_b64}" style="width:100%;border-radius:6px" alt="enhanced">'
        if enh_b64 else
        '<div style="background:#f3f4f6;height:120px;border-radius:6px;'
        'display:flex;align-items:center;justify-content:center;'
        'color:#9ca3af;font-size:11px">No output</div>'
    )

    return (
        f'<div class="card" id="card-{idx}">'
        f'<div style="display:flex;justify-content:space-between;'
        f'align-items:center;margin-bottom:10px">'
        f'<span style="font-size:12px;font-weight:500;color:#374151;'
        f'overflow:hidden;text-overflow:ellipsis;white-space:nowrap;'
        f'max-width:190px" title="{fname}">{fname}</span>'
        f'<span class="badge {badge_cls}">{badge_txt}</span>'
        f'</div>'
        f'<div style="display:grid;grid-template-columns:1fr 1fr;'
        f'gap:8px;margin-bottom:10px">'
        f'<div><div style="font-size:10px;color:#9ca3af;margin-bottom:3px;'
        f'text-transform:uppercase;letter-spacing:.05em">Original</div>{orig_img}</div>'
        f'<div><div style="font-size:10px;color:#9ca3af;margin-bottom:3px;'
        f'text-transform:uppercase;letter-spacing:.05em">Enhanced</div>{enh_img}</div>'
        f'</div>'
        f'<table style="width:100%;border-collapse:collapse">'
        f'{row("output_sharpness",  0, 500)}'
        f'{row("output_brightness", 0, 255)}'
        f'{row("sharpness_gain",    0,  10)}'
        f'{row("brightness_gain",   0,   3)}'
        f'{row("noise",             0,  20)}'
        f'{row("face_conf",         0,   1)}'
        f'<tr><td colspan="3" style="padding:4px 8px 2px;'
        f'font-size:10px;color:#9ca3af;letter-spacing:.05em;'
        f'text-transform:uppercase">Reference metrics</td></tr>'
        f'{row("psnr_ref",  0, 45, ref=True)}'
        f'{row("ssim_ref",  0,  1, ref=True)}'
        f'</table>'
        f'</div>'
    )


def run(config: dict, quality_results: list):
    dash_cfg     = config["dashboard"]
    orig_dir     = Path(config["paths"]["frames_dir"])
    enhanced_dir = Path(config["paths"]["enhanced_dir"])
    report_dir   = Path(config["paths"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)

    if not quality_results:
        logger.warning("No quality results to display.")
        return

    max_display = dash_cfg.get("max_display", 100)
    records     = quality_results[:max_display]
    total       = len(quality_results)
    passed      = sum(1 for r in quality_results if r.get("quality", {}).get("overall_pass"))
    failed      = total - passed

    avg_sharp_gain = sum(
        r["quality"].get("sharpness_gain", {}).get("value", 0)
        for r in quality_results if "quality" in r
    ) / max(total, 1)

    avg_bright = sum(
        r["quality"].get("output_brightness", {}).get("value", 0)
        for r in quality_results if "quality" in r
    ) / max(total, 1)

    cards_html = "\n".join(
        _build_card(r, orig_dir, enhanced_dir, i)
        for i, r in enumerate(records)
    )

    js_data = json.dumps([
        {
            "id":             i,
            "file":           r["file"],
            "pass":           r.get("quality", {}).get("overall_pass", False),
            "sharpness":      r.get("quality", {}).get("output_sharpness",  {}).get("value", 0),
            "sharpness_gain": r.get("quality", {}).get("sharpness_gain",    {}).get("value", 0),
            "brightness":     r.get("quality", {}).get("output_brightness", {}).get("value", 0),
            "psnr":           r.get("quality", {}).get("psnr_ref",          {}).get("value", 0),
        }
        for i, r in enumerate(records)
    ])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CCTV Face Reconstruction Report</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f9fafb;color:#111827}}
  header{{background:#1e1b4b;color:white;padding:24px 32px}}
  header h1{{font-size:22px;font-weight:600}}
  header p{{font-size:13px;color:#a5b4fc;margin-top:4px}}
  .stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:16px;padding:20px 32px;background:white;border-bottom:1px solid #e5e7eb}}
  .stat{{text-align:center}}
  .stat .val{{font-size:30px;font-weight:700;color:#1e1b4b}}
  .stat .lbl{{font-size:11px;color:#6b7280;margin-top:4px;text-transform:uppercase;letter-spacing:.05em}}
  .filters{{padding:14px 32px;background:white;border-bottom:1px solid #e5e7eb;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}
  .filters label{{font-size:13px;color:#374151}}
  .filters select,.filters input{{font-size:13px;padding:5px 9px;border:1px solid #d1d5db;border-radius:6px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:18px;padding:20px 32px}}
  .card{{background:white;border:1px solid #e5e7eb;border-radius:12px;padding:14px;transition:box-shadow .15s}}
  .card:hover{{box-shadow:0 4px 12px rgba(0,0,0,.08)}}
  .card.hidden{{display:none}}
  .badge{{font-size:11px;font-weight:600;padding:2px 8px;border-radius:4px;letter-spacing:.04em}}
  .badge.pass{{background:#dcfce7;color:#15803d}}
  .badge.fail{{background:#fee2e2;color:#b91c1c}}
  footer{{text-align:center;padding:20px;color:#9ca3af;font-size:12px;border-top:1px solid #e5e7eb;margin-top:12px}}
</style>
</head>
<body>
<header>
  <h1>CCTV Face Reconstruction Report</h1>
  <p>YuNet detection &rarr; CLAHE &rarr; Real-ESRGAN x4 &rarr; GFPGAN v1.4 &mdash; {min(max_display,total)} of {total} faces</p>
</header>
<div class="stats">
  <div class="stat"><div class="val">{total}</div><div class="lbl">Total faces</div></div>
  <div class="stat"><div class="val" style="color:#15803d">{passed}</div><div class="lbl">Passed QC</div></div>
  <div class="stat"><div class="val" style="color:#b91c1c">{failed}</div><div class="lbl">Failed QC</div></div>
  <div class="stat"><div class="val">{avg_sharp_gain:.1f}x</div><div class="lbl">Avg sharpness gain</div></div>
  <div class="stat"><div class="val">{avg_bright:.0f}</div><div class="lbl">Avg brightness</div></div>
</div>
<div class="filters">
  <label>Show:
    <select id="filter-status" onchange="applyFilters()">
      <option value="all">All faces</option>
      <option value="pass">Passed only</option>
      <option value="fail">Failed only</option>
    </select>
  </label>
  <label>Sort by:
    <select id="sort-by" onchange="applyFilters()">
      <option value="default">Default</option>
      <option value="sharp-desc">Sharpness (high first)</option>
      <option value="gain-desc">Sharpness gain (high first)</option>
      <option value="bright-desc">Brightness (high first)</option>
      <option value="psnr-desc">PSNR ref (high first)</option>
    </select>
  </label>
  <label>Search: <input type="text" id="search" placeholder="filename..." oninput="applyFilters()"></label>
  <span id="count-label" style="font-size:13px;color:#6b7280;margin-left:auto"></span>
</div>
<div class="grid" id="card-grid">
{cards_html}
</div>
<footer>CCTV Face Reconstruction &mdash; Pass/fail based on output quality and improvement metrics</footer>
<script>
const cards = Array.from(document.querySelectorAll('.card'));
const data  = {js_data};
function applyFilters(){{
  const status=document.getElementById('filter-status').value;
  const sortBy=document.getElementById('sort-by').value;
  const search=document.getElementById('search').value.toLowerCase();
  const grid=document.getElementById('card-grid');
  let filtered=data.filter(d=>{{
    if(status==='pass'&&!d.pass)return false;
    if(status==='fail'&&d.pass)return false;
    if(search&&!d.file.toLowerCase().includes(search))return false;
    return true;
  }});
  if(sortBy==='sharp-desc') filtered.sort((a,b)=>b.sharpness-a.sharpness);
  if(sortBy==='gain-desc')  filtered.sort((a,b)=>b.sharpness_gain-a.sharpness_gain);
  if(sortBy==='bright-desc')filtered.sort((a,b)=>b.brightness-a.brightness);
  if(sortBy==='psnr-desc')  filtered.sort((a,b)=>b.psnr-a.psnr);
  cards.forEach(c=>c.classList.add('hidden'));
  filtered.forEach(d=>{{
    const c=document.getElementById('card-'+d.id);
    if(c){{c.classList.remove('hidden');grid.appendChild(c);}}
  }});
  document.getElementById('count-label').textContent='Showing '+filtered.length+' faces';
}}
applyFilters();
</script>
</body>
</html>"""

    out_path = report_dir / "dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    logger.info(f"Stage 4 complete: Dashboard -> {out_path}")

    if dash_cfg.get("open_browser", True):
        webbrowser.open(out_path.resolve().as_uri())
        logger.info("Dashboard opened in browser.")