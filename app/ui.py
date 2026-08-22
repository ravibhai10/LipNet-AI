"""LipNet-AI premium UI system — reusable, zero-dependency.

Everything visual lives here so any screen (streamlitapp.py, autobuild_screen,
review_screen, dataset_stats, ...) can import it and look identical:

    import ui
    theme = ui.theme_toggle()        # sidebar toggle (light / dark)
    ui.apply_custom_css(theme)       # injects the full design system
    ui.emit(ui.section_header("🧠", "Title", "Subtitle"))
    ui.emit(ui.metric_card("🎯", "94.2%", "Confidence"))

Design language: research-grade dark/light theming, glassmorphism surfaces,
animated gradient buttons with shine sweep + press physics, aurora background.
"""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

# ─────────────────────────────────────────────────────────────────────────────
# THEME  (persisted in st.session_state["ui_theme"])
# ─────────────────────────────────────────────────────────────────────────────
_THEME_KEY = "ui_theme"


def theme_toggle(
    label: str = "🌙 Dark mode",
    default_dark: bool = True,
    key: str = "ui_theme_toggle",
) -> str:
    """Render a sidebar toggle that switches the whole app light/dark.

    Returns the active theme name ("dark" | "light"). Call before
    ``apply_custom_css`` on the next run so the CSS matches.
    """
    default = "dark" if default_dark else "light"
    if _THEME_KEY not in st.session_state:
        st.session_state[_THEME_KEY] = default
    dark = st.toggle(
        label,
        value=st.session_state[_THEME_KEY] == "dark",
        key=key,
        help="Switch between the dark and light design system.",
    )
    theme = "dark" if dark else "light"
    if theme != st.session_state[_THEME_KEY]:
        st.session_state[_THEME_KEY] = theme
        st.rerun()  # re-inject CSS so the new theme applies instantly
    return st.session_state[_THEME_KEY]


def _theme_script(theme: str) -> str:
    """Tiny script that stamps ``data-theme`` on the app document.

    ``st.markdown`` inserts HTML via ``innerHTML`` (scripts never run there), so
    this goes through a real iframe component instead, which can reach the
    parent document and set the attribute the CSS keys off of.
    """
    # Note: "%s" not str.format — the JS body contains literal braces that
    # would be parsed as format fields.
    return (
        "<script>"
        "var d=window.parent.document;"
        f"d.documentElement.setAttribute('data-theme','{theme}');"
        "if(d.body){d.body.setAttribute('data-theme','%s');}"
        "</script>"
    ) % theme


# ─────────────────────────────────────────────────────────────────────────────
# HTML HELPERS — each returns a markup string; render with emit()
# ─────────────────────────────────────────────────────────────────────────────
def emit(markup: str) -> None:
    """Render a raw HTML block (same as st.markdown unsafe_allow_html)."""
    st.markdown(markup, unsafe_allow_html=True)


def badge(text: str, tone: str = "accent", dot: bool = True) -> str:
    """Pill badge: tones = accent / green / amber / red / blue / purple."""
    dot_html = '<span class="lp-badge__dot"></span>' if dot else ""
    return (
        f'<span class="lp-badge lp-badge--{tone}">{dot_html}{text}</span>'
    )


def section_header(icon: str, title: str, subtitle: str = "") -> str:
    """Section heading with icon, gradient title and optional subtitle."""
    sub = (
        f'<div class="lp-section__sub">{subtitle}</div>'
        if subtitle
        else ""
    )
    return (
        f'<div class="lp-section">'
        f'<span class="lp-section__icon">{icon}</span>'
        f'<div class="lp-section__body">'
        f'<h2 class="lp-section__title">{title}</h2>{sub}'
        f"</div></div>"
    )


def card(inner: str, cls: str = "", style: str = "") -> str:
    """Glass card wrapper with hover lift. Pass prebuilt inner HTML."""
    extra_cls = f" {cls}" if cls else ""
    extra_style = f' style="{style}"' if style else ""
    return f'<div class="lp-card{extra_cls}"{extra_style}>{inner}</div>'


def metric_card(
    icon: str,
    value: str,
    label: str,
    accent: str = "",
    sub: str = "",
) -> str:
    """Glassmorphism metric tile (used in hero rows / stat strips)."""
    accent_style = f' style="--m:{accent}"' if accent else ""
    sub_html = f'<div class="lp-metric__sub">{sub}</div>' if sub else ""
    return (
        f'<div class="lp-metric"{accent_style}>'
        f'<div class="lp-metric__icon">{icon}</div>'
        f'<div class="lp-metric__value">{value}</div>'
        f'<div class="lp-metric__label">{label}</div>'
        f"{sub_html}</div>"
    )


def info_row(label: str, value: str, tone: str = "", mono: bool = False) -> str:
    """Label / value row for sidebar cards."""
    mono_cls = " lp-info__value--mono" if mono else ""
    return (
        f'<div class="lp-info"><span class="lp-info__label">{label}</span>'
        f'<span class="lp-info__value{mono_cls} lp-info__value--{tone}">{value}</span></div>'
    )


def sidebar_title(title: str, subtitle: str = "") -> str:
    """Brand header for the sidebar."""
    return (
        f'<div class="lp-sidebar-title">'
        f'<div class="lp-sidebar-title__logo">🧠</div>'
        f'<div><div class="lp-sidebar-title__name">{title}</div>'
        f'<div class="lp-sidebar-title__sub">{subtitle}</div></div>'
        f"</div>"
    )


def section_label(label: str) -> str:
    """Tiny uppercase eyebrow used to group sidebar sections."""
    return f'<div class="lp-section-label">{label}</div>'


def banner(text: str, tone: str = "info", icon: str = "") -> str:
    """Toned callout banner: tones = success / info / warning / error."""
    icon_html = f"<span>{icon}</span>" if icon else ""
    return (
        f'<div class="lp-banner lp-banner--{tone}">{icon_html}'
        f'<div class="lp-banner__text">{text}</div></div>'
    )


def progress_bar(value: float, color: str = "", label: str = "") -> str:
    """Inline HTML progress bar (0-100). Falls back to theme accent."""
    value = max(0.0, min(100.0, float(value)))
    color_style = f' style="background:{color}"' if color else ""
    label_html = f'<div class="lp-progress__label">{label}</div>' if label else ""
    return (
        f'<div class="lp-progress">{label_html}'
        f'<div class="lp-progress__track">'
        f'<div class="lp-progress__fill" style="width:{value:.1f}%"{color_style}></div>'
        f"</div></div>"
    )


def hero(
    eyebrow: str,
    title: str,
    subtitle: str = "",
    stats: str = "",
) -> str:
    """Centered hero: eyebrow pill, gradient title, subtitle, stat tiles."""
    stats_html = f'<div class="lp-hero__stats">{stats}</div>' if stats else ""
    sub_html = f'<div class="lp-hero__sub">{subtitle}</div>' if subtitle else ""
    return (
        f'<div class="lp-hero">'
        f'<span class="lp-hero__eyebrow">{eyebrow}</span>'
        f'<h1 class="lp-hero__title">{title}</h1>{sub_html}{stats_html}'
        f"</div>"
    )


def footer(
    app_title: str = "LipNet-AI",
    tagline: str = "Context-Aware Lip Reading System",
    version: str = "v3.0.0",
    links: list[tuple[str, str]] | None = None,
) -> str:
    """Premium app footer with brand, tagline and external links."""
    links = links or [
        ("GitHub", "https://github.com"),
        ("Paper", "https://arxiv.org/abs/1611.01599"),
        ("HuggingFace", "https://huggingface.co"),
    ]
    link_html = " &nbsp;·&nbsp; ".join(
        f'<a href="{url}" target="_blank" rel="noopener">{label}</a>'
        for label, url in links
    )
    return (
        f'<div class="lp-footer">'
        f'<div class="lp-footer__brand">🧠 <strong>{app_title}</strong>'
        f'<span class="lp-footer__tag">{tagline}</span></div>'
        f'<div class="lp-footer__meta">LipNet: Vinyals &amp; Toshev, 2016 · '
        f"GRID Corpus · TensorFlow · MediaPipe</div>"
        f'<div class="lp-footer__meta">Built with Streamlit · {version}</div>'
        f'<div class="lp-footer__links">{link_html}</div>'
        f"</div>"
    )


def caption_line(
    label: str,
    time_range: str,
    confidence: float,
    tone: str = "",
) -> str:
    """Styled transcript line used by the live-caption panel."""
    return (
        f'<div class="lp-caption-line">'
        f'<span class="lp-badge lp-badge--{tone or "accent"}">{label or "…"}</span>'
        f'<span class="lp-caption-line__time">⏱ {time_range}</span>'
        f'<span class="lp-caption-line__conf">{confidence * 100:.1f}%</span>'
        f"</div>"
    )


# ─────────────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM CSS
# ─────────────────────────────────────────────────────────────────────────────
_CSS = r"""
/* ═══════════════════════════════════════════════════════════════════════════
   LipNet-AI DESIGN SYSTEM
   Dark by default · flips to light via html[data-theme="light"]
   ═══════════════════════════════════════════════════════════════════════════ */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

/* ── 1. Design tokens ─────────────────────────────────────────────────────── */
:root, html[data-theme="dark"] {
    --bg-primary: #07070c;
    --bg-secondary: #0c0c14;
    --bg-tertiary: #131320;
    --grid-line: rgba(255, 255, 255, 0.018);
    --surface: rgba(255, 255, 255, 0.035);
    --surface-hover: rgba(255, 255, 255, 0.06);
    --surface-active: rgba(255, 255, 255, 0.09);
    --surface-glass: rgba(14, 14, 22, 0.55);
    --border: rgba(255, 255, 255, 0.08);
    --border-hover: rgba(255, 255, 255, 0.16);
    --border-accent: rgba(129, 140, 248, 0.45);
    --text-primary: #f4f4f7;
    --text-secondary: #a0a0ad;
    --text-muted: #62626f;
    --accent: #6366f1;
    --accent-2: #8b5cf6;
    --accent-3: #22d3ee;
    --green: #34d399;
    --red: #f87171;
    --amber: #fbbf24;
    --blue: #60a5fa;
    --purple: #c084fc;
    --gradient: linear-gradient(135deg, #6366f1, #8b5cf6 50%, #d946ef);
    --glow: rgba(99, 102, 241, 0.35);
    --glow-strong: rgba(99, 102, 241, 0.55);
    --shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
    --shadow-lg: 0 16px 48px rgba(0, 0, 0, 0.55);
    --radius: 16px;
    --radius-sm: 10px;
    --font: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
    --font-display: 'Space Grotesk', 'Inter', system-ui, sans-serif;
    --mono: 'JetBrains Mono', ui-monospace, 'SF Mono', monospace;
    --bg-glow-1: rgba(99, 102, 241, 0.20);
    --bg-glow-2: rgba(168, 85, 247, 0.13);
    --bg-glow-3: rgba(34, 211, 238, 0.09);
    color-scheme: dark;
}

html[data-theme="light"] {
    --bg-primary: #f5f6fb;
    --bg-secondary: #eceef6;
    --bg-tertiary: #e3e6f1;
    --grid-line: rgba(15, 23, 42, 0.035);
    --surface: rgba(255, 255, 255, 0.6);
    --surface-hover: rgba(255, 255, 255, 0.92);
    --surface-active: #ffffff;
    --surface-glass: rgba(255, 255, 255, 0.72);
    --border: rgba(15, 23, 42, 0.10);
    --border-hover: rgba(15, 23, 42, 0.18);
    --border-accent: rgba(99, 102, 241, 0.5);
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #94a3b8;
    --accent: #4f46e5;
    --accent-2: #7c3aed;
    --accent-3: #0891b2;
    --green: #059669;
    --red: #e11d48;
    --amber: #d97706;
    --blue: #2563eb;
    --purple: #9333ea;
    --gradient: linear-gradient(135deg, #4f46e5, #7c3aed 50%, #db2777);
    --glow: rgba(79, 70, 229, 0.22);
    --glow-strong: rgba(79, 70, 229, 0.38);
    --shadow: 0 2px 10px rgba(15, 23, 42, 0.07);
    --shadow-lg: 0 16px 48px rgba(15, 23, 42, 0.14);
    --bg-glow-1: rgba(99, 102, 241, 0.14);
    --bg-glow-2: rgba(168, 85, 247, 0.10);
    --bg-glow-3: rgba(34, 211, 238, 0.10);
    color-scheme: light;
}

/* ── 2. Global / base ─────────────────────────────────────────────────────── */
html { scroll-behavior: smooth; }
.stApp, body, [class*="css"] { font-family: var(--font) !important; }

/* Aurora + grid backdrop */
.stApp {
    background:
        linear-gradient(var(--grid-line) 1px, transparent 1px),
        linear-gradient(90deg, var(--grid-line) 1px, transparent 1px),
        radial-gradient(55% 45% at 12% -8%, var(--bg-glow-1), transparent 62%),
        radial-gradient(48% 42% at 96% 2%, var(--bg-glow-2), transparent 58%),
        radial-gradient(46% 46% at 50% 112%, var(--bg-glow-3), transparent 62%),
        var(--bg-primary) !important;
    background-size: 52px 52px, 52px 52px, auto, auto, auto, auto;
    /* NOTE: background-attachment:fixed is deliberately NOT used here — it
       paints the backdrop on a separate compositor layer which causes the
       streamlit-webrtc iframe <video> to render black in Chromium. */
    color: var(--text-primary) !important;
    transition: background-color 0.35s ease;
}
.stApp > header { background: transparent !important; backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); }
header[data-testid="stHeader"] { background: transparent !important; }

/* Smooth theme transitions on key surfaces */
[data-testid="stSidebar"], [data-testid="stMetric"], .stButton > button,
.stTabs [data-baseweb="tab"], [data-testid="stExpander"],
[data-testid="stDataFrame"], [data-testid="stAlert"] {
    transition: background-color 0.3s ease, border-color 0.3s ease, color 0.3s ease;
}

/* Selection + focus */
::selection { background: var(--glow); color: #fff; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

/* Custom scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border-hover); border-radius: 100px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* Main container breathing room */
.stMainBlockContainer, [data-testid="stMainBlockContainer"] { padding: 1.2rem 2.5rem 2rem; overflow: visible !important; }
[data-testid="stHorizontalBlock"] { overflow: visible !important; }
[data-testid="stHorizontalBlock"] > div { padding: 0 6px !important; }

/* Links */
.stApp a { color: var(--accent); text-decoration: none; border-bottom: 1px solid transparent; transition: border-color .2s ease, color .2s ease; }
.stApp a:hover { color: var(--accent-2); border-bottom-color: var(--accent-2); }

/* Typography */
h1, h2, h3, h4, h5, h6 {
    font-family: var(--font-display) !important;
    color: var(--text-primary) !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
}
h1 { font-size: 1.9rem !important; }
h2 { font-size: 1.35rem !important; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-top: 30px !important; }
h3 { font-size: 1.12rem !important; }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--text-muted) !important; }

/* Dividers */
hr, [data-testid="stDivider"] { border: none !important; border-top: 1px solid var(--border) !important; margin: 22px 0 !important; }

/* Code blocks */
[data-testid="stCodeBlock"], .stCode {
    border-radius: var(--radius-sm) !important;
    border: 1px solid var(--border) !important;
    background: var(--surface) !important;
    font-family: var(--mono) !important;
    font-size: 0.82rem !important;
}
code { font-family: var(--mono) !important; color: var(--accent-3) !important; }

/* ── 3. BUTTONS — the centerpiece ─────────────────────────────────────────── */
/* Every Streamlit button variant gets the same premium treatment: glassy
   surface, shine-sweep on hover, lift+glow, and a tactile press-down.
   :is() keeps all testids (incl. form submits + header deploy) in sync so no
   button can ever be missed again. */
:is(.stButton, .stDownloadButton, .stFormSubmitButton, .stDeployButton) > button {
    position: relative;
    overflow: hidden;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.01em !important;
    color: var(--text-primary) !important;
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    box-shadow: var(--shadow);
    transition: transform .18s cubic-bezier(.34,1.56,.64,1), box-shadow .25s ease,
                border-color .25s ease, background .25s ease, color .2s ease !important;
    transform-origin: center;
}
/* shine sweep — light streak sweeps across on hover */
:is(.stButton, .stDownloadButton, .stFormSubmitButton) > button::before {
    content: ""; position: absolute; top: 0; left: -140%; width: 55%; height: 100%;
    background: linear-gradient(105deg, transparent, rgba(255,255,255,.32), transparent);
    transform: skewX(-20deg); pointer-events: none;
    transition: left .6s ease;
}
:is(.stButton, .stDownloadButton, .stFormSubmitButton) > button:hover::before { left: 140%; }

/* hover: lift + scale + glow */
:is(.stButton, .stDownloadButton, .stFormSubmitButton, .stDeployButton) > button:hover {
    transform: translateY(-2px) scale(1.02) !important;
    border-color: var(--border-accent) !important;
    background: var(--surface-hover) !important;
    box-shadow: 0 10px 28px var(--glow) !important;
    color: #fff !important;
}
/* active: tactile press */
:is(.stButton, .stDownloadButton, .stFormSubmitButton, .stDeployButton) > button:active {
    transform: translateY(1px) scale(0.97) !important;
    box-shadow: 0 2px 8px var(--glow) !important;
}
:is(.stButton, .stDownloadButton, .stFormSubmitButton, .stDeployButton) > button:disabled {
    opacity: .45 !important; cursor: not-allowed !important;
    transform: none !important; box-shadow: none !important;
}

/* primary CTA — animated gradient + breathing glow + periodic shine */
:is(.stButton, .stDownloadButton, .stFormSubmitButton) > button[kind="primary"] {
    background: linear-gradient(135deg, var(--accent), var(--accent-2), #d946ef) !important;
    background-size: 220% 220% !important;
    border: none !important;
    color: #fff !important;
    text-shadow: 0 1px 2px rgba(0,0,0,.25);
    animation: gradientShift 8s ease infinite, pulseGlow 3.2s ease-in-out infinite !important;
}
:is(.stButton, .stDownloadButton, .stFormSubmitButton) > button[kind="primary"]::before {
    background: linear-gradient(105deg, transparent, rgba(255,255,255,.45), transparent);
    animation: shineSweep 4.5s ease-in-out infinite;
}
:is(.stButton, .stDownloadButton, .stFormSubmitButton) > button[kind="primary"]:hover {
    background: linear-gradient(135deg, var(--accent), var(--accent-2), #d946ef) !important;
    background-size: 220% 220% !important;
    box-shadow: 0 12px 36px var(--glow-strong), inset 0 1px 0 rgba(255,255,255,.3) !important;
    color: #fff !important;
}
/* secondary — accent outline, glowing border on hover */
:is(.stButton, .stDownloadButton, .stFormSubmitButton) > button[kind="secondary"] {
    border: 1px solid var(--border-accent) !important;
    background: var(--surface) !important;
    color: var(--accent) !important;
}
:is(.stButton, .stDownloadButton, .stFormSubmitButton) > button[kind="secondary"]:hover {
    border-color: var(--accent) !important;
    box-shadow: 0 8px 24px var(--glow) !important;
}
/* tertiary — quiet ghost, fills on hover */
:is(.stButton, .stDownloadButton, .stFormSubmitButton) > button[kind="tertiary"] {
    background: transparent !important;
    border-color: transparent !important;
    color: var(--text-muted) !important;
    box-shadow: none !important;
}
:is(.stButton, .stDownloadButton, .stFormSubmitButton) > button[kind="tertiary"]:hover {
    color: var(--text-primary) !important;
    background: var(--surface-hover) !important;
    border-color: var(--border) !important;
}

/* ── 4. TABS — segmented pill control ─────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    position: sticky !important;
    top: 0 !important;
    z-index: 9999 !important;
    gap: 6px !important;
    background: var(--surface-glass) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 6px !important;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    box-shadow: var(--shadow);
}
.stTabs [data-baseweb="tab-list"]::before {
    content: ""; position: absolute; top: -1px; left: 12%; right: 12%; height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-accent), transparent);
    opacity: .6;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    padding: 9px 20px !important;
    color: var(--text-secondary) !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    white-space: nowrap !important;
    transition: all .22s ease !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--text-primary) !important;
    background: var(--surface-hover) !important;
    transform: translateY(-1px);
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, var(--accent), var(--accent-2)) !important;
    color: #fff !important;
    box-shadow: 0 6px 18px var(--glow-strong), inset 0 1px 0 rgba(255,255,255,.25) !important;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }

/* ── 5. METRICS — glassmorphism cards ─────────────────────────────────────── */
[data-testid="stMetric"] {
    position: relative;
    overflow: hidden;
    border-radius: var(--radius) !important;
    padding: 18px 16px !important;
    background: linear-gradient(180deg, var(--surface), rgba(255,255,255,0.015)) !important;
    border: 1px solid var(--border) !important;
    box-shadow: var(--shadow);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}
[data-testid="stMetric"]::before {
    content: ""; position: absolute; top: 0; left: 8%; right: 8%; height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-accent), transparent);
    opacity: 0; transition: opacity .25s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: var(--border-accent) !important;
    box-shadow: var(--shadow-lg), 0 0 0 1px var(--glow) !important;
}
[data-testid="stMetric"]:hover::before { opacity: 1; }
[data-testid="stMetricLabel"] {
    font-size: 0.70rem !important; font-weight: 600 !important;
    text-transform: uppercase !important; letter-spacing: 0.08em !important;
    color: var(--text-muted) !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.65rem !important; font-weight: 800 !important;
    color: var(--text-primary) !important; font-family: var(--mono) !important;
    letter-spacing: -0.02em !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.72rem !important; font-weight: 600 !important;
    padding: 2px 9px; border-radius: 100px; background: var(--surface);
    display: inline-block; margin-top: 4px;
}

/* ── 6. CUSTOM COMPONENT CLASSES ──────────────────────────────────────────── */
.lp-card {
    position: relative;
    border-radius: var(--radius);
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
    padding: 1.25rem;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
    margin: 10px 0;
}
.lp-card::before {
    content: ""; position: absolute; top: 0; left: 10%; right: 10%; height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-accent), transparent);
    opacity: .55;
}
.lp-card:hover { transform: translateY(-3px); border-color: var(--border-hover); box-shadow: var(--shadow-lg); }

.lp-metric {
    position: relative;
    text-align: center;
    padding: 14px 12px 12px;
    border-radius: var(--radius);
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
    min-width: 128px;
}
.lp-metric::before {
    content: ""; position: absolute; top: 0; left: 20%; right: 20%; height: 2px;
    background: var(--gradient); border-radius: 0 0 100px 100px; opacity: .7;
}
.lp-metric:hover { transform: translateY(-4px); border-color: var(--border-accent); box-shadow: var(--shadow-lg); }
.lp-metric__icon { font-size: 1.35rem; margin-bottom: 6px; filter: drop-shadow(0 0 10px var(--glow)); }
.lp-metric__value { font-size: 1.45rem; font-weight: 800; color: var(--text-primary); font-family: var(--mono); letter-spacing: -0.02em; }
.lp-metric__label { font-size: 0.66rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.07em; margin-top: 3px; }
.lp-metric__sub { font-size: 0.7rem; color: var(--text-secondary); margin-top: 2px; }

.lp-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 100px;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.03em;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text-secondary);
    white-space: nowrap;
}
.lp-badge__dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; box-shadow: 0 0 8px currentColor; }
.lp-badge--accent { color: var(--accent); border-color: color-mix(in srgb, var(--accent) 35%, transparent); background: color-mix(in srgb, var(--accent) 12%, transparent); }
.lp-badge--green  { color: var(--green);  border-color: color-mix(in srgb, var(--green) 35%, transparent);  background: color-mix(in srgb, var(--green) 12%, transparent); }
.lp-badge--amber  { color: var(--amber);  border-color: color-mix(in srgb, var(--amber) 35%, transparent);  background: color-mix(in srgb, var(--amber) 12%, transparent); }
.lp-badge--red    { color: var(--red);    border-color: color-mix(in srgb, var(--red) 35%, transparent);    background: color-mix(in srgb, var(--red) 12%, transparent); }
.lp-badge--blue   { color: var(--blue);   border-color: color-mix(in srgb, var(--blue) 35%, transparent);   background: color-mix(in srgb, var(--blue) 12%, transparent); }
.lp-badge--purple { color: var(--purple); border-color: color-mix(in srgb, var(--purple) 35%, transparent); background: color-mix(in srgb, var(--purple) 12%, transparent); }

.lp-section { display: flex; align-items: center; gap: 10px; margin: 1.4rem 0 0.9rem; }
.lp-section__icon {
    width: 38px; height: 38px; flex: 0 0 38px; display: grid; place-items: center;
    border-radius: 12px; font-size: 1.15rem;
    background: linear-gradient(135deg, var(--surface-hover), var(--surface));
    border: 1px solid var(--border-accent); box-shadow: var(--shadow);
}
.lp-section__body { min-width: 0; }
.lp-section__title { font-size: 1.05rem !important; font-weight: 700 !important; color: var(--text-primary) !important; letter-spacing: -0.02em !important; margin: 0 !important; border: none !important; padding: 0 !important; }
.lp-section__sub { font-size: 0.78rem; color: var(--text-muted); margin-top: 2px; }

.lp-hero { text-align: center; padding: 2.2rem 1rem 0.6rem; }
.lp-hero__eyebrow {
    display: inline-block; padding: 5px 16px; border-radius: 100px;
    background: var(--surface); border: 1px solid var(--border-accent);
    color: var(--accent); font-size: 0.70rem; font-weight: 700;
    letter-spacing: 0.14em; text-transform: uppercase;
    margin-bottom: 16px; box-shadow: 0 0 24px var(--glow);
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
}
.lp-hero__title {
    font-family: var(--font-display) !important;
    font-size: clamp(2rem, 4.5vw, 2.8rem) !important; font-weight: 800 !important;
    letter-spacing: -0.035em !important; line-height: 1.08 !important; margin: 0 0 8px !important;
    background: var(--gradient); -webkit-background-clip: text; background-clip: text;
    color: transparent !important; -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 4px 24px var(--glow));
}
.lp-hero__sub { color: var(--text-secondary); max-width: 540px; margin: 0 auto 20px; font-size: 0.9rem; line-height: 1.5; }
.lp-hero__stats { display: flex; justify-content: center; gap: 16px; flex-wrap: wrap; }

.lp-banner {
    display: flex; align-items: flex-start; gap: 10px;
    padding: 14px 18px; border-radius: 14px; margin: 10px 0 16px;
    border: 1px solid var(--border);
    background: var(--surface);
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
}
.lp-banner__text { font-size: 0.86rem; color: var(--text-secondary); line-height: 1.5; }
.lp-banner--success { border-color: color-mix(in srgb, var(--green) 35%, transparent); background: linear-gradient(135deg, color-mix(in srgb, var(--green) 10%, transparent), transparent); }
.lp-banner--success .lp-banner__text { color: var(--green); }
.lp-banner--info    { border-color: color-mix(in srgb, var(--blue) 35%, transparent); background: linear-gradient(135deg, color-mix(in srgb, var(--blue) 10%, transparent), transparent); }
.lp-banner--info .lp-banner__text { color: var(--blue); }
.lp-banner--warning { border-color: color-mix(in srgb, var(--amber) 35%, transparent); background: linear-gradient(135deg, color-mix(in srgb, var(--amber) 10%, transparent), transparent); }
.lp-banner--warning .lp-banner__text { color: var(--amber); }
.lp-banner--error   { border-color: color-mix(in srgb, var(--red) 35%, transparent); background: linear-gradient(135deg, color-mix(in srgb, var(--red) 10%, transparent), transparent); }
.lp-banner--error .lp-banner__text { color: var(--red); }

.lp-progress__label { font-size: 0.74rem; color: var(--text-muted); margin-bottom: 4px; }
.lp-progress__track { height: 8px; border-radius: 100px; background: var(--surface-hover); overflow: hidden; }
.lp-progress__fill { height: 100%; border-radius: 100px; background: var(--gradient); transition: width .3s ease; }

.lp-sidebar-title { display: flex; align-items: center; gap: 12px; padding: 6px 2px 14px; }
.lp-sidebar-title__logo {
    width: 42px; height: 42px; flex: 0 0 42px; display: grid; place-items: center;
    font-size: 1.35rem; border-radius: 13px;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    box-shadow: 0 6px 20px var(--glow-strong), inset 0 1px 0 rgba(255,255,255,.3);
}
.lp-sidebar-title__name { font-size: 1.05rem; font-weight: 800; color: var(--text-primary); letter-spacing: -0.02em; }
.lp-sidebar-title__sub { font-size: 0.64rem; color: var(--text-muted); letter-spacing: 0.14em; text-transform: uppercase; font-weight: 600; }

.lp-section-label {
    margin: 18px 0 8px; padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
    font-size: 0.68rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 0.12em; font-weight: 700;
}
.lp-info { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; margin-bottom: 9px; }
.lp-info__label { font-size: 0.68rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.07em; flex: 0 0 auto; }
.lp-info__value { font-size: 0.82rem; color: var(--text-primary); font-weight: 600; text-align: right; word-break: break-word; }
.lp-info__value--mono { font-family: var(--mono); }
.lp-info__value--accent { color: var(--accent); }
.lp-info__value--green { color: var(--green); }
.lp-info__value--amber { color: var(--amber); }
.lp-info__value--red { color: var(--red); }

.lp-caption-line {
    display: flex; align-items: center; gap: 10px;
    padding: 9px 12px; margin-bottom: 8px;
    border-radius: 12px; border: 1px solid var(--border);
    background: var(--surface);
}
.lp-caption-line__time { font-size: 0.74rem; color: var(--text-muted); font-family: var(--mono); }
.lp-caption-line__conf { font-size: 0.74rem; font-weight: 700; color: var(--accent); font-family: var(--mono); margin-left: auto; }

.lp-footer {
    text-align: center; padding: 26px 16px 18px; margin-top: 36px;
    border-top: 1px solid var(--border);
    position: relative;
}
.lp-footer::before {
    content: ""; position: absolute; top: -1px; left: 15%; right: 15%; height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-accent), transparent);
}
.lp-footer__brand { font-size: 0.9rem; color: var(--text-secondary); margin-bottom: 6px; }
.lp-footer__brand strong { color: var(--text-primary); }
.lp-footer__tag { color: var(--text-muted); font-weight: 400; margin-left: 6px; }
.lp-footer__meta { font-size: 0.74rem; color: var(--text-muted); margin-bottom: 4px; }
.lp-footer__links { margin-top: 10px; font-size: 0.74rem; }
.lp-footer__links a { color: var(--text-muted); border-bottom: none; }
.lp-footer__links a:hover { color: var(--accent); }

/* ── 7. SIDEBAR ───────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--bg-tertiary), var(--bg-primary)) !important;
    border-right: 1px solid var(--border);
    transition: background-color 0.3s ease;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: 0.9rem 0.8rem 1.2rem; }
[data-testid="collapsedControl"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    box-shadow: var(--shadow);
    transition: transform .2s ease, border-color .2s ease !important;
}
[data-testid="collapsedControl"]:hover { border-color: var(--border-accent) !important; transform: scale(1.06); }
[data-testid="stSidebar"] .stButton > button { width: 100% !important; }

/* ── 8. INPUTS & CONTROLS ─────────────────────────────────────────────────── */
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div,
[data-testid="stNumberInput"] [data-baseweb="input"], .stSelectbox > div > div {
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    background: var(--surface) !important;
    transition: border-color .2s ease, box-shadow .2s ease, background .2s ease;
}
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--glow);
}
.stTextInput input, .stTextArea textarea, .stNumberInput input { color: var(--text-primary) !important; }
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color: var(--text-muted) !important; }

/* Toggle — pill shape + glow when on */
[data-testid="stToggle"] [data-baseweb="checkbox"] { border-radius: 100px !important; }
[data-testid="stToggle"] [role="checkbox"][aria-checked="true"],
[data-testid="stToggle"] [data-baseweb="checkbox"][aria-checked="true"] {
    background: var(--accent) !important;
    box-shadow: 0 0 14px var(--glow);
}
[data-testid="stToggle"] label { cursor: pointer !important; font-weight: 500 !important; color: var(--text-primary) !important; }

/* Checkbox + radio */
[data-baseweb="checkbox"] { border-radius: 5px !important; }
[data-testid="stCheckbox"] label, [data-testid="stRadio"] label { color: var(--text-primary) !important; }
[data-testid="stRadio"] [aria-checked="true"] { color: var(--accent) !important; }

/* Selectbox / multiselect dropdown popups */
[data-testid="stSelectbox"] [data-baseweb="popover"] li, [data-testid="stMultiSelect"] [data-baseweb="popover"] li { color: var(--text-primary); }
[data-testid="stMultiSelect"] [data-baseweb="tag"] { border-radius: 100px !important; }

/* Slider */
.stSlider [data-baseweb="slider"] { padding-top: 8px; }
.stSlider [role="slider"] {
    background: var(--accent) !important;
    border: 3px solid var(--surface-active) !important;
    box-shadow: 0 0 12px var(--glow) !important;
}
.stSlider [data-testid="stSliderThumb"] { border-radius: 100px !important; }

/* File uploader dropzone */
[data-testid="stFileUploader"] {
    border-radius: 14px !important;
    border: 1px dashed var(--border-hover) !important;
    background: var(--surface) !important;
    transition: border-color .2s ease, background .2s ease;
}
[data-testid="stFileUploader"]:hover { border-color: var(--accent) !important; background: var(--surface-hover) !important; }
[data-testid="stFileUploader"] button { border-radius: 8px !important; }

/* Expandable sections */
[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--surface) !important;
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    overflow: hidden;
}
[data-testid="stExpander"]:hover { border-color: var(--border-hover); }
[data-testid="stExpander"] summary { font-weight: 600 !important; color: var(--text-primary) !important; }
[data-testid="stExpanderToggleIcon"] { transition: transform .25s ease !important; }

/* Status banners (st.info / success / warning / error) */
[data-testid="stAlert"] {
    border-radius: 14px !important;
    border: 1px solid var(--border) !important;
    background: var(--surface) !important;
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    box-shadow: var(--shadow);
}

/* Progress bars */
.stProgress > div > div { border-radius: 100px !important; background: var(--surface-hover) !important; }
.stProgress > div > div > div { border-radius: 100px !important; background: var(--gradient) !important; }

/* Spinner */
.stSpinner { color: var(--accent) !important; }
.stSpinner > div { border-color: var(--accent) transparent transparent transparent !important; }

/* ── 9. DATA / CHARTS ─────────────────────────────────────────────────────── */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border-radius: var(--radius) !important; overflow: hidden !important;
    border: 1px solid var(--border) !important;
    box-shadow: var(--shadow);
}
[data-testid="stDataFrame"] table, [data-testid="stTable"] table { font-size: 0.82rem !important; }
[data-testid="stDataFrame"] th, [data-testid="stTable"] th {
    background: var(--surface) !important; color: var(--text-muted) !important;
    font-weight: 600 !important; text-transform: uppercase; font-size: 0.68rem !important; letter-spacing: 0.06em;
}
[data-testid="stDataFrame"] td, [data-testid="stTable"] td { color: var(--text-primary) !important; }
[data-testid="stDataFrame"] tbody tr:hover, [data-testid="stTable"] tbody tr:hover { background: var(--surface-hover) !important; }
[data-testid="stAltairChart"], [data-testid="stArrowVegaLiteChart"], [data-testid="stVegaLiteChart"], [data-testid="stChart"], [data-testid="stPlotlyChart"] {
    border-radius: var(--radius) !important; border: 1px solid var(--border) !important;
    padding: 10px !important; background: var(--surface);
    box-shadow: var(--shadow);
}

/* Media */
[data-testid="stVideo"] video { border-radius: var(--radius) !important; border: 1px solid var(--border) !important; box-shadow: var(--shadow-lg); }
[data-testid="stImage"] img { border-radius: 12px !important; border: 1px solid var(--border) !important; }

/* Custom-component iframes (webcam / streamlit-webrtc, theme script) get
   their own stacking context so the browser composites them cleanly above
   the aurora backdrop — extra safety against black/flashing video. */
.stComponent, [data-testid="stComponent"] { isolation: isolate; }
.stComponent iframe, [data-testid="stComponent"] iframe { border: 0; }

/* ── 10. CHAT (used if any screen adds chat) ──────────────────────────────── */
[data-testid="stChatMessage"] { border-radius: 16px !important; border: 1px solid var(--border) !important; background: var(--surface) !important; padding: 10px 14px !important; margin-bottom: 10px; }
[data-testid="stChatMessage"].stChatMessageUser, .stChatMessage.user { background: linear-gradient(135deg, color-mix(in srgb, var(--accent) 12%, transparent), transparent) !important; border-color: var(--border-accent) !important; }
[data-testid="stChatMessageAvatar"] { border-radius: 50% !important; box-shadow: 0 0 14px var(--glow); }

/* ── 11. ANIMATIONS ───────────────────────────────────────────────────────── */
@keyframes gradientShift { 0%,100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
@keyframes pulseGlow {
    0%,100% { box-shadow: 0 6px 22px var(--glow), inset 0 1px 0 rgba(255,255,255,.25); }
    50% { box-shadow: 0 8px 34px var(--glow-strong), inset 0 1px 0 rgba(255,255,255,.25); }
}
@keyframes shineSweep { 0%, 55% { left: -140%; } 100% { left: 140%; } }
@keyframes fadeInUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: translateY(0); } }
/* Entrance animation only on hero + section headers + hero stat tiles.
   Uses fill-mode "backwards" so the hover-lift transform is NOT overridden
   after the animation ends. Cards/metrics in hot-rendering panels (live
   webcam) are deliberately excluded so they never replay on every rerun. */
.lp-hero, .lp-section { animation: fadeInUp .5s ease-out backwards; }
.lp-metric { animation: fadeInUp .5s ease-out backwards; animation-delay: .06s; }

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration: 0.001s !important; transition-duration: 0.001s !important; }
}

/* ── 12. RESPONSIVE ───────────────────────────────────────────────────────── */
@media (max-width: 900px) {
    .stMainBlockContainer, [data-testid="stMainBlockContainer"] { padding: 1rem 1.25rem 1.5rem !important; }
    .lp-hero__stats { gap: 10px; }
    .lp-metric { min-width: 100px; }
}
@media (max-width: 700px) {
    .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button { width: 100% !important; }
    .stTabs [data-baseweb="tab-list"] { overflow-x: auto; flex-wrap: nowrap; }
    .stTabs [data-baseweb="tab"] { font-size: 0.78rem !important; padding: 8px 14px !important; }
    .lp-hero__title { font-size: 1.7rem !important; }
    [data-testid="stMetric"] { padding: 14px 12px !important; }
    h2 { font-size: 1.15rem !important; }
}
@media (max-width: 460px) {
    .lp-caption-line { flex-wrap: wrap; }
    .lp-section { flex-direction: column; align-items: flex-start; }
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────
def apply_custom_css(theme: str = "dark") -> None:
    """Inject the full design system. Call once at the top of the app.

    ``theme`` — "dark" | "light". Dark is the default when omitted so the
    fallback (if the theme script ever fails to run) is always readable.
    """
    theme = theme if theme in ("dark", "light") else "dark"
    components.html(_theme_script(theme), height=0)
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


__all__ = [
    "apply_custom_css",
    "theme_toggle",
    "emit",
    "badge",
    "section_header",
    "card",
    "metric_card",
    "info_row",
    "sidebar_title",
    "section_label",
    "banner",
    "progress_bar",
    "hero",
    "footer",
    "caption_line",
]
