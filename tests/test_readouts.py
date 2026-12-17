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
