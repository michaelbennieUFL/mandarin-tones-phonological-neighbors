from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEXICON = ROOT / "data" / "mandarin_jin_style_metrics_with_tone_frequencies.tsv"

needs_data = pytest.mark.skipif(not LEXICON.exists(), reason="metrics file not in data/")
