"""Generate crisp vector SVG figures for the Inkling-Duplex paper."""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent

FONT = "Helvetica, Arial, sans-serif"
MONO = "Menlo, Courier New, monospace"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_architecture_svg() -> str:
    W, H = 960, 320
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '<marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#334155"/>',
        '</marker>',
        '<marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0f766e"/>',
        '</marker>',
        '<marker id="arrGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#047857"/>',
        '</marker>',
        '<marker id="arrGray" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b"/>',
        '</marker>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        # Section group backdrops
        '<rect x="14" y="14" width="276" height="218" rx="8" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.3" stroke-dasharray="5,3"/>',
        f'<text x="24" y="33" font-family="{FONT}" font-size="11" font-weight="700" fill="#0f766e">INPUT BUS (GPU 2) - ZERO ASR TEXT</text>',
        '<rect x="314" y="14" width="262" height="218" rx="8" fill="#fffbeb" stroke="#b45309" stroke-width="1.6"/>',
        f'<text x="324" y="33" font-family="{FONT}" font-size="11" font-weight="700" fill="#b45309">100% FROZEN BACKBONE (GPU 0+1)</text>',
        '<rect x="600" y="14" width="346" height="218" rx="8" fill="#ecfdf5" stroke="#047857" stroke-width="1.3" stroke-dasharray="5,3"/>',
        f'<text x="610" y="33" font-family="{FONT}" font-size="11" font-weight="700" fill="#047857">OUTPUT BUS (GPU 2) - ZERO TTS TEXT</text>',
        # Input boxes
        '<rect x="26" y="48" width="114" height="58" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.2"/>',
        f'<text x="83" y="69" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#0f172a">Whisper-turbo</text>',
        f'<text x="83" y="84" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#475569">Encoder (1280-d)</text>',
        f'<text x="83" y="97" text-anchor="middle" font-family="{MONO}" font-size="8.5" fill="#0f766e">50 Hz -&gt; 12.5 Hz</text>',
        '<rect x="26" y="122" width="114" height="58" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.2"/>',
        f'<text x="83" y="143" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#0f172a">WavLM-large</text>',
        f'<text x="83" y="158" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#475569">L11-18 (1024-d)</text>',
        f'<text x="83" y="171" text-anchor="middle" font-family="{MONO}" font-size="8.5" fill="#0f766e">Prosody + Acoustics</text>',
        # Transducer box
        '<rect x="164" y="64" width="114" height="100" rx="6" fill="#0f766e"/>',
        f'<text x="221" y="88" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#ffffff">Causal L5</text>',
        f'<text x="221" y="103" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#ffffff">Transducer</text>',
        f'<text x="221" y="121" text-anchor="middle" font-family="{FONT}" font-size="9.2" fill="#ccfbf1">44.9M (6-L Local)</text>',
        f'<text x="221" y="136" text-anchor="middle" font-family="{MONO}" font-size="8.8" fill="#99f6e4">6.25 Hz (160ms)</text>',
        f'<text x="221" y="152" text-anchor="middle" font-family="{MONO}" font-size="8.8" fill="#ffffff">d = 2304 (L0+L5)</text>',
        # Arrows into Transducer
        '<path d="M 140 77 L 161 96" stroke="#0f766e" stroke-width="1.4" fill="none" marker-end="url(#arrTeal)"/>',
        '<path d="M 140 151 L 161 132" stroke="#0f766e" stroke-width="1.4" fill="none" marker-end="url(#arrTeal)"/>',
        # Mic label under input
        f'<text x="152" y="206" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#334155">16 kHz Mic Stream (FFT + SNR Noise Gate)</text>',
        f'<text x="152" y="220" text-anchor="middle" font-family="{MONO}" font-size="8.8" fill="#0f766e">Ears latency: 88.5 ms</text>',
        # Frozen Inkling internal layers
        '<rect x="328" y="50" width="234" height="44" rx="5" fill="#ffffff" stroke="#d97706" stroke-width="1.2"/>',
        f'<text x="445" y="69" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#92400e">Pre-Loop Patch Hook (L0 + L5)</text>',
        f'<text x="445" y="84" text-anchor="middle" font-family="{MONO}" font-size="8.6" fill="#78350f">Invariant PREFIX_QA + [S audio slots]</text>',
        '<rect x="328" y="106" width="234" height="50" rx="5" fill="#fef3c7" stroke="#b45309" stroke-width="1.5"/>',
        f'<text x="445" y="127" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#78350f">NVFP4 Inkling 2 Mini (TP=2)</text>',
        f'<text x="445" y="143" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#92400e">Frozen weights | Effort 0 | Sent-1 Stream</text>',
        '<rect x="328" y="168" width="234" height="44" rx="5" fill="#ffffff" stroke="#d97706" stroke-width="1.2"/>',
        f'<text x="445" y="187" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#92400e">Post-Loop Coda Hook (L0 + L18 + L23)</text>',
        f'<text x="445" y="202" text-anchor="middle" font-family="{MONO}" font-size="8.6" fill="#78350f">Coda capture: 40.9 ms (zero text out)</text>',
        # Internal vertical arrows in Inkling
        '<line x1="445" y1="94" x2="445" y2="104" stroke="#b45309" stroke-width="1.4" marker-end="url(#arr)"/>',
        '<line x1="445" y1="156" x2="445" y2="166" stroke="#b45309" stroke-width="1.4" marker-end="url(#arr)"/>',
        # Arrow Transducer -> Pre-loop L0+L5
        '<path d="M 278 114 L 302 114 L 302 72 L 325 72" stroke="#0f766e" stroke-width="1.8" fill="none" marker-end="url(#arrTeal)"/>',
        # Arrow Post-loop Coda -> TalkerV2
        '<path d="M 562 190 L 584 190 L 584 114 L 610 114" stroke="#047857" stroke-width="1.8" fill="none" marker-end="url(#arrGreen)"/>',
        # Output boxes
        '<rect x="613" y="54" width="166" height="114" rx="6" fill="#047857"/>',
        f'<text x="696" y="75" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#ffffff">CausalARMelPatchTalkerV2</text>',
        f'<text x="696" y="92" text-anchor="middle" font-family="{FONT}" font-size="9.2" fill="#d1fae5">157.7M | 4-L Coda + 8-L AR</text>',
        f'<text x="696" y="107" text-anchor="middle" font-family="{FONT}" font-size="9.2" fill="#d1fae5">6-L MAR Flow (12 ODE steps)</text>',
        f'<text x="696" y="123" text-anchor="middle" font-family="{MONO}" font-size="8.6" fill="#a7f3d0">64 ms Log-Mel Patches</text>',
        f'<text x="696" y="139" text-anchor="middle" font-family="{FONT}" font-size="9" font-weight="700" fill="#fef08a">+ PrefixTimbrePooler</text>',
        f'<text x="696" y="154" text-anchor="middle" font-family="{FONT}" font-size="8.5" fill="#ecfdf5">(CFG-invariant speaker lock)</text>',
        # Vocos box
        '<rect x="803" y="64" width="131" height="94" rx="6" fill="#ffffff" stroke="#047857" stroke-width="1.3"/>',
        f'<text x="868" y="88" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#0f172a">Vocos-24kHz</text>',
        f'<text x="868" y="104" text-anchor="middle" font-family="{FONT}" font-size="9.2" fill="#475569">Frozen Phase Synth</text>',
        f'<text x="868" y="119" text-anchor="middle" font-family="{MONO}" font-size="8.4" fill="#047857">256ms L / 128ms R</text>',
        f'<text x="868" y="133" text-anchor="middle" font-family="{MONO}" font-size="8.4" fill="#047857">21.3ms Hann OLA</text>',
        f'<text x="868" y="148" text-anchor="middle" font-family="{MONO}" font-size="8.4" fill="#334155">tanh soft-limiter</text>',
        '<line x1="779" y1="111" x2="800" y2="111" stroke="#047857" stroke-width="1.6" marker-end="url(#arrGreen)"/>',
        # Output footer text
        f'<text x="773" y="196" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#334155">24 kHz PCM16 WebSocket -&gt; Continuous WebAudio Ring</text>',
        f'<text x="773" y="211" text-anchor="middle" font-family="{MONO}" font-size="8.8" fill="#047857">Patch TTFA: 54.5 ms | Live TTFA: 177 ms | Barge-in &lt;20 ms</text>',
        # Out-of-band diagnostic bar at bottom
        '<rect x="14" y="250" width="932" height="54" rx="6" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="4,3"/>',
        f'<text x="28" y="272" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#475569">OUT-OF-BAND DIAGNOSTIC LOGGER (ASYNC POST-TURN ONLY, 0 ms LATENCY IMPACT)</text>',
        f'<text x="28" y="290" font-family="{FONT}" font-size="9.5" fill="#64748b">Shares the Whisper-turbo encoder with a post-turn shadow decoder to log (user_heard_diag, inkling_reply, timings, mic_wav) to JSONL. Strictly never enters Inkling.</text>',
        '<path d="M 83 232 L 83 248" stroke="#64748b" stroke-width="1.2" stroke-dasharray="3,2" marker-end="url(#arrGray)"/>',
        '</svg>',
    ]
    return "\n".join(lines)


def build_output_ablation_svg() -> str:
    W, H = 960, 385
    # Panel A: Horizontal bar chart of OOD 30-reply WER (%)
    bars = [
        ("2a Procrustes -> CSM-1B", 92.1, "#94a3b8"),
        ("2b v1 Mimi Flow (5.8k)", 77.7, "#94a3b8"),
        ("2b v2 Mimi Flow (12.6k)", 29.1, "#64748b"),
        ("3a-Mel Log-Mel (23h LJ)", 28.8, "#0284c7"),
        ("2c VibeVoice VAE (12.6k)", 25.4, "#475569"),
        ("4 AR-Mel ex04 (47.5h)", 24.6, "#0ea5e9"),
        ("3a Non-AR VibeVoice (51h)", 21.5, "#475569"),
        ("3a-AR VibeVoice (51h)", 16.1, "#334155"),
        ("4b Timbre-Lock ex04 (174h)", 10.1, "#059669"),
        ("4b Timbre-Lock Jenny (174h)", 9.4, "#047857"),
    ]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        # Panel A header
        f'<text x="16" y="24" font-family="{FONT}" font-size="12.5" font-weight="700" fill="#0f172a">A. Output Bus Progression: 30 Unseen OOD Replies (WER %, lower is better)</text>',
        f'<text x="16" y="40" font-family="{FONT}" font-size="9.5" fill="#475569">All tracks driven purely by frozen NVFP4 Inkling internal latents (zero reply text). Shuffled control: 98.8-119.6% WER.</text>',
    ]
    x0 = 196
    max_w = 278
    y_start = 58
    row_h = 29
    # Grid lines for Panel A (0, 25, 50, 75, 100)
    for tick in (0, 25, 50, 75, 100):
        tx = x0 + (tick / 100.0) * max_w
        lines.append(f'<line x1="{tx:.1f}" y1="{y_start - 6}" x2="{tx:.1f}" y2="{y_start + len(bars)*row_h - 4}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{y_start + len(bars)*row_h + 12}" text-anchor="middle" font-family="{MONO}" font-size="9" fill="#64748b">{tick}%</text>')
    # Vocos Oracle line at 2.7%
    ox = x0 + (2.7 / 100.0) * max_w
    lines.append(f'<line x1="{ox:.1f}" y1="{y_start - 6}" x2="{ox:.1f}" y2="{y_start + len(bars)*row_h - 4}" stroke="#047857" stroke-width="1.2" stroke-dasharray="3,2"/>')

    for i, (lbl, val, col) in enumerate(bars):
        y = y_start + i * row_h
        bw = (val / 100.0) * max_w
        fw = "700" if val <= 10.5 else "400"
        lines.append(f'<text x="{x0 - 8}" y="{y + 15}" text-anchor="end" font-family="{FONT}" font-size="10" font-weight="{fw}" fill="#1e293b">{esc(lbl)}</text>')
        lines.append(f'<rect x="{x0}" y="{y + 2}" width="{bw:.1f}" height="19" rx="3" fill="{col}"/>')
        lines.append(f'<text x="{x0 + bw + 5:.1f}" y="{y + 15}" font-family="{MONO}" font-size="9.5" font-weight="{fw}" fill="#0f172a">{val:.1f}%</text>')

    lines.append(f'<text x="16" y="{H - 8}" font-family="{FONT}" font-size="8.8" fill="#047857">Dashed green line: Vocos oracle (2.7%). Phase 4b Jenny: 19/30 exact 0.0% (~5.5% digit-norm).</text>')

    # Vertical divider
    lines.append(f'<line x1="528" y1="14" x2="528" y2="{H - 12}" stroke="#e2e8f0" stroke-width="1.2"/>')

    # Panel B Top: Phase-Folding Physics (dt_rms)
    px = 546
    lines.append(f'<text x="{px}" y="24" font-family="{FONT}" font-size="12.5" font-weight="700" fill="#0f172a">B. Physics Diagnostics: Why Codecs Sound Metallic or Muffled</text>')
    lines.append(f'<text x="{px}" y="44" font-family="{FONT}" font-size="10.2" font-weight="700" fill="#334155">1) Latent Temporal Roughness (Normalized Lag-1 Step dt_rms)</text>')
    dt_items = [
        ("White noise ceiling", 1.414, "#cbd5e1", "0% autocorr"),
        ("VibeVoice 7.5Hz VAE", 1.344, "#dc2626", "<10% (phase-folded)"),
        ("Log-Mel 93.75Hz", 0.262, "#047857", "96.6% (phase-free)"),
    ]
    bx0 = 678
    bw_max = 175
    for i, (lbl, val, col, note) in enumerate(dt_items):
        y = 58 + i * 28
        w = (val / 1.5) * bw_max
        lines.append(f'<text x="{bx0 - 8}" y="{y + 14}" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#1e293b">{esc(lbl)}</text>')
        lines.append(f'<rect x="{bx0}" y="{y + 2}" width="{w:.1f}" height="17" rx="3" fill="{col}"/>')
        lines.append(f'<text x="{bx0 + w + 5:.1f}" y="{y + 14}" font-family="{MONO}" font-size="8.8" fill="#0f172a">{val:.3f}</text>')
        lines.append(f'<text x="950" y="{y + 14}" text-anchor="end" font-family="{FONT}" font-size="8.5" fill="#475569">{esc(note)}</text>')

    # Panel B Bottom: 9-12 kHz Spectral Bandwidth (Studio vs Emilia-YODAS)
    lines.append(f'<text x="{px}" y="172" font-family="{FONT}" font-size="10.2" font-weight="700" fill="#334155">2) High-Frequency Air Band (9-12 kHz Log-Mel Energy, closer to 0 = crisper)</text>')
    sp_items = [
        ("DailyTalk s1 (22kHz)", -0.51, "#047857"),
        ("Jenny (48kHz studio)", -0.83, "#059669"),
        ("Expresso ex04 (48kHz)", -1.41, "#10b981"),
        ("Emilia-YODAS median", -7.29, "#b45309"),
        ("Emilia Podcast (F)", -8.41, "#dc2626"),
        ("Emilia Podcast (M)", -8.50, "#dc2626"),
    ]
    # Draw bars from right (0 dB/log) or from left showing attenuation depth (0 to -9)
    sx0 = 678
    sw_max = 205
    for tick in (0, -3, -6, -9):
        tx = sx0 + (abs(tick) / 9.0) * sw_max
        lines.append(f'<line x1="{tx:.1f}" y1="184" x2="{tx:.1f}" y2="348" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="362" text-anchor="middle" font-family="{MONO}" font-size="8.8" fill="#64748b">{tick}</text>')

    for i, (lbl, val, col) in enumerate(sp_items):
        y = 188 + i * 26
        w = (abs(val) / 9.0) * sw_max
        lines.append(f'<text x="{sx0 - 8}" y="{y + 13}" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#1e293b">{esc(lbl)}</text>')
        lines.append(f'<rect x="{sx0}" y="{y + 2}" width="{w:.1f}" height="16" rx="3" fill="{col}"/>')
        lines.append(f'<text x="{sx0 + w + 5:.1f}" y="{y + 13}" font-family="{MONO}" font-size="8.8" fill="#0f172a">{val:.2f}</text>')

    lines.append(f'<text x="{px}" y="{H - 8}" font-family="{FONT}" font-size="8.8" fill="#64748b">Emilia-YODAS brickwalls near 7 kHz; PrefixTimbrePooler clones both cadence and mic bandwidth.</text>')
    lines.append('</svg>')
    return "\n".join(lines)


def build_input_and_latency_svg() -> str:
    W, H = 960, 355
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        # Panel A: Input Bus Scaling
        f'<text x="16" y="24" font-family="{FONT}" font-size="12.5" font-weight="700" fill="#0f172a">A. Input Bus (L0+L5) Scaling on 100% Frozen NVFP4 Inkling</text>',
        f'<text x="16" y="40" font-family="{FONT}" font-size="9.5" fill="#475569">Accuracy (%) across held-out zero-text speech probes. Shuffled QA control: 1.7%; Zero bus: 0.0%.</text>',
    ]
    # Legend for Panel A
    leg = [("#94a3b8", "Phase 0 Linear"), ("#0284c7", "Phase 1 (10k)"), ("#0f766e", "Phase 3b (25.5k+Tone)")]
    lx = 18
    for col, txt in leg:
        lines.append(f'<rect x="{lx}" y="50" width="11" height="11" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx + 15}" y="59" font-family="{FONT}" font-size="9.2" fill="#334155">{txt}</text>')
        lx += 118

    cats = [
        ("Spoken QA\n(L0+L5)", 8.3, 50.0, 70.0),
        ("Spoken QA\n(L5-only)", 3.3, 38.3, 60.0),
        ("Temporal\nOrder", 70.0, 70.0, 77.5),
        ("Pitch\nPairs", None, 100.0, 100.0),
        ("Reverb\nPairs", None, 90.0, 94.0),
        ("Burst\nCount", None, 80.0, 90.0),
    ]
    gx0, gy0, gw, gh = 48, 76, 442, 210
    for tick in (0, 25, 50, 75, 100):
        ty = gy0 + gh - (tick / 100.0) * gh
        lines.append(f'<line x1="{gx0}" y1="{ty:.1f}" x2="{gx0 + gw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{gx0 - 6}" y="{ty + 3:.1f}" text-anchor="end" font-family="{MONO}" font-size="8.8" fill="#64748b">{tick}%</text>')

    group_w = gw / len(cats)
    bar_w = 17
    for idx, (label, v0, v1, v3) in enumerate(cats):
        cx = gx0 + idx * group_w + group_w / 2.0
        vals = [(v0, "#94a3b8"), (v1, "#0284c7"), (v3, "#0f766e")]
        present = [(v, c) for v, c in vals if v is not None]
        tot_w = len(present) * bar_w + (len(present) - 1) * 3
        sx = cx - tot_w / 2.0
        for j, (val, col) in enumerate(present):
            bh = (val / 100.0) * gh
            by = gy0 + gh - bh
            bx = sx + j * (bar_w + 3)
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            if j == len(present) - 1:
                lines.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.5" font-weight="700" fill="#0f766e">{val:.0f}%</text>')
        lparts = label.split("\n")
        for li, lp in enumerate(lparts):
            lines.append(f'<text x="{cx:.1f}" y="{gy0 + gh + 16 + li*12}" text-anchor="middle" font-family="{FONT}" font-size="9.2" fill="#1e293b">{esc(lp)}</text>')

    lines.append(f'<text x="16" y="{H - 12}" font-family="{FONT}" font-size="9" fill="#475569">Zero-shot 7-way Expresso tone (n=210): 33.3% vs 14.8% shuffled (confused 80%, laughing 40%).</text>')

    # Divider
    lines.append(f'<line x1="506" y1="14" x2="506" y2="{H - 12}" stroke="#e2e8f0" stroke-width="1.2"/>')

    # Panel B: Stacked Live Call Latency Breakdown
    px = 524
    lines.append(f'<text x="{px}" y="24" font-family="{FONT}" font-size="12.5" font-weight="700" fill="#0f172a">B. Live Full-Duplex First-Audio Latency (Real 45-Word Turn)</text>')
    lines.append(f'<text x="{px}" y="40" font-family="{FONT}" font-size="9.5" fill="#475569">Sentence-1 overlapped streaming + 3-patch TTFA + 64 ms prefill cuts &gt;2.1s of silence.</text>',)

    # Stacked components: (name, ms, color)
    before = [
        ("Pause", 1300, "#cbd5e1"),
        ("Ears", 89, "#0f766e"),
        ("Brain", 2339, "#d97706"),
        ("Coda", 85, "#f59e0b"),
        ("TTFA", 408, "#047857"),
        ("Buf", 140, "#34d399"),
    ]
    after = [
        ("Pause", 950, "#cbd5e1"),
        ("Ears", 89, "#0f766e"),
        ("Brain (S1)", 943, "#d97706"),
        ("Coda (S1)", 41, "#f59e0b"),
        ("TTFA", 177, "#047857"),
        ("Buf", 64, "#34d399"),
    ]
    # Legend
    seg_leg = [
        ("#cbd5e1", "VAD Pause"),
        ("#0f766e", "Ears L0+L5"),
        ("#d97706", "Brain Gen"),
        ("#f59e0b", "Coda"),
        ("#047857", "Voice TTFA"),
        ("#34d399", "Play Buf"),
    ]
    slx = px
    for i, (col, txt) in enumerate(seg_leg):
        rx = px + (i % 3) * 140
        ry = 52 + (i // 3) * 17
        lines.append(f'<rect x="{rx}" y="{ry}" width="10" height="10" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{rx + 14}" y="{ry + 9}" font-family="{FONT}" font-size="9" fill="#334155">{txt}</text>')

    max_ms = 4600.0
    bar_x0 = px
    bar_max_w = 415.0
    # Axis ticks
    for ms_tick in (0, 1000, 2000, 3000, 4000):
        tx = bar_x0 + (ms_tick / max_ms) * bar_max_w
        lines.append(f'<line x1="{tx:.1f}" y1="96" x2="{tx:.1f}" y2="262" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="278" text-anchor="middle" font-family="{MONO}" font-size="8.8" fill="#64748b">{ms_tick/1000:.0f}s</text>')

    def draw_stack(y_top: float, title: str, total_lbl: str, segs: list[tuple[str, float, str]]) -> None:
        lines.append(f'<text x="{bar_x0}" y="{y_top - 6}" font-family="{FONT}" font-size="10" font-weight="700" fill="#1e293b">{esc(title)}</text>')
        lines.append(f'<text x="{bar_x0 + bar_max_w}" y="{y_top - 6}" text-anchor="end" font-family="{MONO}" font-size="9.5" font-weight="700" fill="#0f766e">{esc(total_lbl)}</text>')
        cx = bar_x0
        for name, ms, col in segs:
            w = (ms / max_ms) * bar_max_w
            lines.append(f'<rect x="{cx:.1f}" y="{y_top}" width="{max(2.0, w):.1f}" height="32" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
            if w >= 28:
                tc = "#0f172a" if col in ("#cbd5e1", "#34d399", "#f59e0b") else "#ffffff"
                lines.append(f'<text x="{cx + w/2:.1f}" y="{y_top + 20}" text-anchor="middle" font-family="{MONO}" font-size="8.2" font-weight="700" fill="{tc}">{int(ms)}</text>')
            cx += w

    draw_stack(118, "Before: Full-Reply Blocking (18 ODE steps)", "4.36s felt (2.93s server)", before)
    draw_stack(198, "After: Sentence-1 Overlap (12 ODE steps)", "2.26s felt (1.26s server)", after)

    # Callout box
    lines.append(f'<rect x="{px}" y="294" width="416" height="46" rx="5" fill="#ecfdf5" stroke="#047857" stroke-width="1"/>')
    lines.append(f'<text x="{px + 10}" y="312" font-family="{FONT}" font-size="9.5" font-weight="700" fill="#047857">Short-turn server E2E: ~780 ms | Voice TTFA: 408 ms -&gt; 177 ms (2.3x)</text>')
    lines.append(f'<text x="{px + 10}" y="328" font-family="{FONT}" font-size="9" fill="#334155">Pass 2 generates Sentences 2+ on GPU 0+1 while GPU 2 already speaks Sentence 1.</text>')
    lines.append('</svg>')
    return "\n".join(lines)


def main() -> None:
    (OUT / "architecture.svg").write_text(build_architecture_svg(), encoding="utf-8")
    (OUT / "output_ablation.svg").write_text(build_output_ablation_svg(), encoding="utf-8")
    (OUT / "input_and_latency.svg").write_text(build_input_and_latency_svg(), encoding="utf-8")
    print("Wrote 3 vector SVGs in", OUT)


if __name__ == "__main__":
    main()
