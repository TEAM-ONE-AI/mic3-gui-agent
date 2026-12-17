from mic3.scope.perception import OCRSpan
from mic3.scope.readouts import (
    parse_beam_nm_from_spans,
    parse_ht_kv_from_spans,
    parse_mag_from_spans,
    parse_sem_wd_mm_from_spans,
    parse_stage_um_from_spans,
    parse_tem_focus_nm_from_spans,
)


def _sp(text: str, x: float = 50.0, y: float = 100.0) -> OCRSpan:
    return OCRSpan(bbox=[x, y, x + 80, y + 18], text=text, score=0.95)


def test_parse_tem_readouts():
    spans = [
        _sp("SA · 36 kx", 420, 130),
        _sp("300 kV · spot 3 · 1.07 µm beam", 420, 150),
        _sp("Focus", 40, 400),
        _sp("-640 nm", 60, 430),
        _sp("Stage", 40, 520),
        _sp("1.25 µm, -0.45 µm", 60, 550),
    ]
    canvas = [400.0, 110.0, 1200.0, 900.0]
    assert parse_ht_kv_from_spans(spans, "TEM") == 300.0
    assert parse_mag_from_spans(spans, "TEM", canvas) == 36000.0
    assert abs(parse_beam_nm_from_spans(spans) - 1070.0) < 1e-3
    assert parse_tem_focus_nm_from_spans(spans, canvas) == -640.0
    assert parse_stage_um_from_spans(spans, "TEM") == (1.25, -0.45)
    # Also test OCR-merged TEM stage string without space before 'y'
    merged = [_sp("Stage =x346.4 nmy200.0 nm", 500, 975)]
    sx, sy = parse_stage_um_from_spans(merged, "TEM")
    assert abs(sx - 0.3464) < 1e-4 and abs(sy - 0.2000) < 1e-4
    # Unicode minus (U+2212) focus and stage readouts
    uni_spans = [_sp("Focus", 40, 400), _sp("\u22121.40 µm", 60, 430)]
    assert parse_tem_focus_nm_from_spans(uni_spans, canvas) == -1400.0


def test_parse_sem_readouts():
    spans = [
        _sp("EHT 5.00 kV  WD 5.825 mm  Mag 5,000×  Stage 65.000, 65.000 mm", 400, 960),
        _sp("5.8248 mm", 100, 720),
    ]
    assert parse_ht_kv_from_spans(spans, "SEM") == 5.0
    assert parse_mag_from_spans(spans, "SEM") == 5000.0
    assert parse_sem_wd_mm_from_spans(spans) == 5.8248
    assert parse_stage_um_from_spans(spans, "SEM") == (65000.0, 65000.0)


def test_tem_rejects_stem_and_alignment_distractors():
    """Verify TEM parsers reject STEM Scan Control ('Mag 26 kx', 'probe FWHM ... defocus -429 nm')
    and Stigmator/Alignment '0 nm 0 nm' when the real TEM panels are scrolled away."""
    canvas = [619.0, 98.0, 1600.0, 945.0]
    spans = [
        # STEM Scan Control sidebar block
        _sp("Scan Control", 40, 350),
        _sp("26 kx", 180, 385),
        _sp("FOV 3.85 µm", 40, 410),
        _sp("Camera length", 40, 435),
        _sp("Focus", 120, 475),
        _sp("Focus Size", 40, 540),
        _sp("C2 (probe focus)", 40, 720),
        _sp("probe FWHM 20.7 nm · defocus -429 nm", 40, 790),
        # Alignment / Stigmator panel (must NOT be misread as Stage X/Y!)
        _sp("Beam shift", 40, 200),
        _sp("X 0.0 nm Y 0.0 nm", 40, 225),
    ]
    assert parse_mag_from_spans(spans, "TEM", canvas) is None
    assert parse_tem_focus_nm_from_spans(spans, canvas) is None
    assert parse_stage_um_from_spans(spans, "TEM") is None

    # Adding genuine TEM Magnification panel below STEM Scan Control must still be parsed cleanly
    spans_with_tem = spans + [
        _sp("Magnification", 40, 840),
        _sp("190 kx", 180, 870),
        _sp("Defocus", 40, 910),
        _sp("+2.00 µm", 150, 915),
    ]
    assert parse_mag_from_spans(spans_with_tem, "TEM", canvas) == 190000.0
    assert parse_tem_focus_nm_from_spans(spans_with_tem, canvas) == 2000.0

    # Wide-row STEM panel ('STEM Mag =' on left, '26 kx' 230 px to the right) must also be rejected
    wide_stem = [
        _sp("STEM", 1320, 60),
        _sp("STEM Mag =", 1320, 88),
        _sp("26 kx", 1550, 88),
        _sp("FOV 3.85 µm", 1320, 140),
    ]
    assert parse_mag_from_spans(wide_stem, "TEM", [300.0, 90.0, 1290.0, 940.0]) is None
