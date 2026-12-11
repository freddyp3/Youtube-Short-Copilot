"""Render a clean, light-mode PNG retention graph from a ``get_retention`` result.

No network access and no plotting global state: imports Pillow lazily inside ``render_retention_png`` so
environments without image dependencies (such as the thin front proxy) never fail on import and degrade to ``None``.
"""

from __future__ import annotations

import io
import math

WIDTH, HEIGHT = 760, 390
SCALE = 2

BG = (255, 255, 255)
FRAME = (228, 231, 238)
PLOT_BG = (250, 251, 253)
GRID = (232, 236, 243)
ZONE_LINE = (210, 216, 228)
INK = (26, 34, 56)
MUTED = (103, 112, 132)
TYPICAL = (107, 114, 128)
BRAND = (249, 115, 22)
BAND_FILL = (100, 116, 139, 34)
BAND_SWATCH = (224, 230, 238)
DROP_1 = (220, 38, 38)
DROP_2 = (217, 119, 6)
VERDICT_COLOR = {"above": (21, 128, 61), "typical": (91, 100, 120), "below": (185, 28, 28)}
VERDICT_WORD = {"above": "Above", "typical": "Typical", "below": "Below"}

_FONT_REG = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_FONT_BOLD = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/SFNS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _nums(seq) -> list[float] | None:
    if not isinstance(seq, list) or len(seq) < 2:
        return None
    out: list[float] = []
    for item in seq:
        v = _num(item)
        if v is None:
            return None
        out.append(v)
    return out


def format_ts(seconds: float) -> str:
    """Format seconds as ``M:SS`` or ``M:SS.d`` (for non-whole seconds)."""
    s = max(0.0, round(float(seconds), 1))
    whole = int(math.floor(s + 1e-9))
    frac = round((s - whole) * 10)
    if frac >= 10:
        whole += 1
        frac = 0
    mins, secs = divmod(whole, 60)
    return f"{mins}:{secs:02d}" if frac == 0 else f"{mins}:{secs:02d}.{frac}"


def _font(image_font, size: int, bold: bool = False):
    for path in (_FONT_BOLD if bold else _FONT_REG):
        try:
            return image_font.truetype(path, size)
        except OSError:
            continue
    return image_font.load_default(size=size)


def _interp(xs: list[float], ys: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            span = xs[i] - xs[i - 1]
            t = (x - xs[i - 1]) / span if span > 1e-9 else 0.0
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


def _draw_dashed_polyline(draw, pts: list[tuple[float, float]], fill, width: int,
                          dash: float = 14.0, gap: float = 10.0) -> None:
    acc = 0.0
    drawing = True
    target = dash
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        seg = math.hypot(dx, dy)
        if seg < 1e-6:
            continue
        pos = 0.0
        while pos < seg - 1e-6:
            step = min(target - acc, seg - pos)
            a, b = pos / seg, (pos + step) / seg
            if drawing:
                draw.line((x0 + dx * a, y0 + dy * a, x0 + dx * b, y0 + dy * b), fill=fill, width=width)
            pos += step
            acc += step
            if acc >= target - 1e-6:
                drawing = not drawing
                acc = 0.0
                target = dash if drawing else gap


def _draw_dashed_vline(draw, x: float, y0: float, y1: float, fill, width: int = 2,
                       dash: float = 8.0, gap: float = 8.0) -> None:
    y = y0
    while y < y1:
        draw.line((x, y, x, min(y + dash, y1)), fill=fill, width=width)
        y += dash + gap


def render_retention_png(result: dict) -> bytes | None:
    """Render a retention comparison PNG from a ``get_retention`` result, or None if unavailable/invalid."""
    if not isinstance(result, dict):
        return None
    dur = _num(result.get("duration_s"))
    curve = result.get("curve")
    ref = result.get("reference")
    if dur is None or dur <= 0 or not isinstance(curve, dict) or not isinstance(ref, dict):
        return None
    pcts = _nums(curve.get("pct_of_runtime"))
    draft_y = _nums(curve.get("viewers_per_100"))
    ref_y = _nums(ref.get("viewers_per_100"))
    if not pcts or not draft_y or not ref_y or not (len(pcts) == len(draft_y) == len(ref_y)):
        return None
    lo_raw = _nums(curve.get("lower"))
    hi_raw = _nums(curve.get("upper"))
    has_band = lo_raw is not None and hi_raw is not None and len(lo_raw) == len(pcts) == len(hi_raw)

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None

    w, h = WIDTH * SCALE, HEIGHT * SCALE
    left, right, top, bottom = 108, w - 44, 128, h - 104
    pw, ph = right - left, bottom - top

    peak = max([max(draft_y), max(ref_y), *(hi_raw if has_band else [0.0])])
    max_y = min(200, max(100, int(math.ceil(peak / 20.0)) * 20))
    times = [max(0.0, min(dur, (p / 100.0) * dur)) for p in pcts]

    def px_x(p_val: float) -> float:
        return left + (max(0.0, min(100.0, p_val)) / 100.0) * pw

    def px_y(v: float) -> float:
        return bottom - (max(0.0, min(float(max_y), v)) / max_y) * ph

    img = Image.new("RGBA", (w, h), (*BG, 255))
    draw = ImageDraw.Draw(img)

    # Outer border + soft plot backdrop
    draw.rectangle((1, 1, w - 2, h - 2), outline=FRAME, width=2)
    draw.rounded_rectangle((left, top, right, bottom), radius=12, fill=PLOT_BG)

    f_title = _font(ImageFont, 30, bold=True)
    f_sub = _font(ImageFont, 21)
    f_axis = _font(ImageFont, 21)
    f_badge = _font(ImageFont, 20, bold=True)

    # Header: title on left, legend on right
    draw.text((left, 28), f"Predicted retention \u00b7 {dur:g}s Short", fill=INK, font=f_title)

    # Legend row on top right
    lx = right
    legend_items = [
        ("drop", "Drop"),
        ("band", "80% band"),
        ("typical", "Typical"),
        ("draft", "Draft"),
    ]
    for kind, text in legend_items:
        tw = draw.textlength(text, font=f_sub)
        lx -= tw
        draw.text((lx, 32), text, fill=MUTED, font=f_sub)
        lx -= 28
        cy = 44
        if kind == "draft":
            draw.line((lx - 10, cy, lx + 16, cy), fill=BRAND, width=6)
        elif kind == "typical":
            draw.line((lx - 10, cy, lx, cy), fill=TYPICAL, width=4)
            draw.line((lx + 6, cy, lx + 16, cy), fill=TYPICAL, width=4)
        elif kind == "band":
            draw.rounded_rectangle((lx - 10, cy - 8, lx + 16, cy + 8), radius=4, fill=BAND_SWATCH)
        else:
            draw.ellipse((lx - 4, cy - 7, lx + 10, cy + 7), fill=BG, outline=DROP_1, width=4)
        lx -= 28

    # Horizontal gridlines & Y ticks
    ticks_y = [0, max_y // 4, max_y // 2, (3 * max_y) // 4, max_y]
    for yv in ticks_y:
        yy = px_y(yv)
        draw.line((left, yy, right, yy), fill=GRID, width=2)
        label = str(yv)
        tw = draw.textlength(label, font=f_axis)
        draw.text((left - tw - 14, yy - 12), label, fill=MUTED, font=f_axis)

    draw.text((24, top - 34), "Viewers / 100", fill=MUTED, font=f_axis)

    # Segment dividers at 25% & 75% and top zone verdicts
    for p_div in (25.0, 75.0):
        _draw_dashed_vline(draw, px_x(p_div), top + 8, bottom - 8, ZONE_LINE, width=2)

    segments = result.get("segments") if isinstance(result.get("segments"), dict) else {}
    zones = (("early", "Opening", 0.0, 25.0), ("mid", "Middle", 25.0, 75.0), ("late", "Ending", 75.0, 100.0))
    for key, name, p0, p1 in zones:
        seg = segments.get(key) if isinstance(segments, dict) else None
        verdict = seg.get("verdict") if isinstance(seg, dict) else None
        zc = (px_x(p0) + px_x(p1)) / 2.0
        if verdict in VERDICT_WORD:
            badge_txt = f"{name}: {VERDICT_WORD[verdict]}"
            badge_col = VERDICT_COLOR[verdict]
        else:
            badge_txt = name
            badge_col = MUTED
        bw = draw.textlength(badge_txt, font=f_badge)
        draw.text((zc - bw / 2.0, top - 34), badge_txt, fill=badge_col, font=f_badge)

    # 80% typical band
    if has_band:
        band_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bdraw = ImageDraw.Draw(band_layer)
        upper_pts = [(px_x(p), px_y(max(0.0, u))) for p, u in zip(pcts, hi_raw)]
        lower_pts = [(px_x(p), px_y(max(0.0, lo))) for p, lo in zip(reversed(pcts), reversed(lo_raw))]
        bdraw.polygon(upper_pts + lower_pts, fill=BAND_FILL)
        img = Image.alpha_composite(img, band_layer)
        draw = ImageDraw.Draw(img)

    # Reference & draft curves
    ref_pts = [(px_x(p), px_y(v)) for p, v in zip(pcts, ref_y)]
    draft_pts = [(px_x(p), px_y(v)) for p, v in zip(pcts, draft_y)]
    _draw_dashed_polyline(draw, ref_pts, TYPICAL, width=4)
    draw.line(draft_pts, fill=BRAND, width=6, joint="curve")

    # Drop moments with non-overlapping callouts
    drops_raw = result.get("drop_moments") if isinstance(result.get("drop_moments"), list) else []
    drops: list[tuple[int, float]] = []
    for idx, item in enumerate(drops_raw):
        if not isinstance(item, dict):
            continue
        ts = _num(item.get("t_s"))
        if ts is None:
            continue
        rk = item.get("rank")
        rank = int(rk) if isinstance(rk, int) and not isinstance(rk, bool) and rk >= 1 else idx + 1
        drops.append((rank, max(0.0, min(dur, ts))))
    drops.sort(key=lambda pair: pair[0])

    placed_boxes: list[tuple[float, float, float, float]] = []
    for rank, ts in drops[:2]:
        y_val = _interp(times, draft_y, ts)
        cx = px_x((ts / dur) * 100.0)
        cy = px_y(y_val)
        col = DROP_1 if rank == 1 else DROP_2
        draw.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill=BG)
        draw.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=BG, outline=col, width=5)
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=col)

        tag = f"Drop #{rank} \u00b7 {format_ts(ts)}"
        tw = draw.textlength(tag, font=f_badge)
        box_w, box_h = tw + 22, 34
        bx = max(left + 10, min(right - box_w - 10, cx - box_w / 2.0))
        by = cy - box_h - 18 if cy - box_h - 24 > top else cy + 18
        for ox0, oy0, ox1, oy1 in placed_boxes:
            if not (bx + box_w < ox0 - 8 or bx > ox1 + 8 or by + box_h < oy0 - 6 or by > oy1 + 6):
                alt_y = cy + 18 if by < cy else cy - box_h - 18
                if top + 6 <= alt_y <= bottom - box_h - 6:
                    by = alt_y
                else:
                    bx = max(left + 10, min(right - box_w - 10, ox1 + 10))
        placed_boxes.append((bx, by, bx + box_w, by + box_h))
        draw.rounded_rectangle((bx, by, bx + box_w, by + box_h), radius=8, fill=BG, outline=col, width=2)
        draw.text((bx + 11, by + 6), tag, fill=col, font=f_badge)

    # X-axis timestamps (5 ticks: 0, 25%, 50%, 75%, 100%)
    for p_tick in (0.0, 25.0, 50.0, 75.0, 100.0):
        tx = px_x(p_tick)
        t_label = format_ts((p_tick / 100.0) * dur)
        tw = draw.textlength(t_label, font=f_axis)
        lx = max(left, min(right - tw, tx - tw / 2.0))
        draw.line((tx, bottom, tx, bottom + 8), fill=ZONE_LINE, width=2)
        draw.text((lx, bottom + 14), t_label, fill=MUTED, font=f_axis)

    # Footer note
    draw.text(
        (left, h - 42),
        "Shape guide relative to same-length Shorts \u00b7 shaded band = 80% of past uploads",
        fill=MUTED,
        font=f_sub,
    )

    out_img = img.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
