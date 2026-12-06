"""Generate custom AutoTavern Coach application icon (PNG + multi-size Windows ICO)."""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"


def _lerp_color(c1: tuple[int, int, int, int], c2: tuple[int, int, int, int], t: float) -> tuple[int, int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))  # type: ignore[return-value]


def _rounded_rect_mask(size: int, margin: int, radius: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([margin, margin, size - margin, size - margin], radius=radius, fill=255)
    return mask


def build_icon(size: int = 1024) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # 1. Deep tavern-slate vertical gradient inside rounded squircle
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = bg.load()
    top_c = (24, 37, 64, 255)
    bot_c = (10, 15, 28, 255)
    cx, cy = size * 0.5, size * 0.44
    for y in range(size):
        base = _lerp_color(top_c, bot_c, y / (size - 1))
        for x in range(size):
            # Subtle radial spotlight behind emblem
            dist = math.hypot(x - cx, y - cy) / (size * 0.55)
            glow = max(0.0, 1.0 - dist) ** 2.2
            r = min(255, int(base[0] + glow * 34))
            g = min(255, int(base[1] + glow * 46))
            b = min(255, int(base[2] + glow * 64))
            px[x, y] = (r, g, b, 255)

    margin = int(size * 0.055)
    radius = int(size * 0.22)
    mask = _rounded_rect_mask(size, margin, radius)
    img.paste(bg, (0, 0), mask)

    # 2. Warm antique-gold outer rim
    gold_grad = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gpx = gold_grad.load()
    g_top = (253, 224, 71, 255)   # #FDE047
    g_mid = (245, 158, 11, 255)   # #F59E0B
    g_bot = (180, 83, 9, 255)     # #B45309
    for y in range(size):
        t = y / (size - 1)
        c = _lerp_color(g_top, g_mid, t * 2.0) if t < 0.5 else _lerp_color(g_mid, g_bot, (t - 0.5) * 2.0)
        for x in range(size):
            gpx[x, y] = c

    rim_mask = Image.new("L", (size, size), 0)
    rd = ImageDraw.Draw(rim_mask)
    rim_w = int(size * 0.038)
    rd.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=radius,
        outline=255,
        width=rim_w,
    )
    img.paste(gold_grad, (0, 0), rim_mask)

    # 3. Subtle emerald-cyan aura glow behind shield
    aura = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ad = ImageDraw.Draw(aura)
    r_aura = int(size * 0.30)
    ad.ellipse(
        [size * 0.5 - r_aura, size * 0.50 - r_aura, size * 0.5 + r_aura, size * 0.50 + r_aura],
        fill=(16, 185, 129, 95),
    )
    aura = aura.filter(ImageFilter.GaussianBlur(radius=int(size * 0.06)))
    img = Image.alpha_composite(img, aura)

    # 4. Bold Tavern Shield silhouette (outer gold + inner deep navy)
    def shield_poly(scale: float, y_offset: float = 0.0) -> list[tuple[float, float]]:
        pts_norm = [
            (0.00, -0.34),   # top peak
            (0.28, -0.25),   # top-right shoulder
            (0.30, 0.04),    # mid-right
            (0.18, 0.24),    # lower-right curve
            (0.00, 0.36),    # bottom tip
            (-0.18, 0.24),   # lower-left curve
            (-0.30, 0.04),   # mid-left
            (-0.28, -0.25),  # top-left shoulder
        ]
        return [
            (size * (0.5 + x * scale), size * (0.50 + y_offset + y * scale))
            for x, y in pts_norm
        ]

    # Drop shadow for shield
    sh_shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(sh_shadow).polygon(shield_poly(1.06, 0.02), fill=(0, 0, 0, 140))
    sh_shadow = sh_shadow.filter(ImageFilter.GaussianBlur(radius=int(size * 0.025)))
    img = Image.alpha_composite(img, sh_shadow)

    # Outer gold shield fill
    shield_mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(shield_mask).polygon(shield_poly(1.04), fill=255)
    img.paste(gold_grad, (0, 0), shield_mask)

    # Inner dark sapphire shield core
    core_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(core_layer).polygon(shield_poly(0.86), fill=(15, 25, 46, 255))
    img = Image.alpha_composite(img, core_layer)

    # 5. Center emerald-to-sky tactical chevron & crown diamond (unmistakable at 16px)
    emblem = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ed = ImageDraw.Draw(emblem)

    # Upward tactical arrow / chevron
    chev = [
        (size * 0.50, size * 0.30),
        (size * 0.67, size * 0.50),
        (size * 0.60, size * 0.57),
        (size * 0.50, size * 0.455),
        (size * 0.40, size * 0.57),
        (size * 0.33, size * 0.50),
    ]
    ed.polygon(chev, fill=(52, 211, 153, 255))  # #34D399 emerald

    # Lower tactical double-chevron accent
    chev2 = [
        (size * 0.50, size * 0.51),
        (size * 0.625, size * 0.645),
        (size * 0.565, size * 0.705),
        (size * 0.50, size * 0.635),
        (size * 0.435, size * 0.705),
        (size * 0.375, size * 0.645),
    ]
    ed.polygon(chev2, fill=(56, 189, 248, 255))  # #38BDF8 sky blue

    # Crisp golden crown dot / star at top of shield
    star_r = size * 0.044
    sx, sy = size * 0.50, size * 0.23
    diamond = [
        (sx, sy - star_r),
        (sx + star_r * 0.85, sy),
        (sx, sy + star_r),
        (sx - star_r * 0.85, sy),
    ]
    ed.polygon(diamond, fill=(254, 240, 138, 255))

    # Subtle glow on emblem
    emblem_glow = emblem.filter(ImageFilter.GaussianBlur(radius=int(size * 0.018)))
    img = Image.alpha_composite(img, emblem_glow)
    img = Image.alpha_composite(img, emblem)

    return img


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    master = build_icon(1024)

    png_path = ASSETS_DIR / "coach.png"
    master.resize((256, 256), Image.Resampling.LANCZOS).save(png_path, format="PNG")

    ico_path = ASSETS_DIR / "coach.ico"
    ico_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    master.save(ico_path, format="ICO", sizes=ico_sizes)
    print(f"Generated {png_path} ({png_path.stat().st_size} bytes) and {ico_path} ({ico_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
