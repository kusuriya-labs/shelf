from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
QUANT_DIR = ROOT / 'tools/quantize'
if str(QUANT_DIR) not in sys.path:
    sys.path.insert(0, str(QUANT_DIR))

import embed_int8_w32 as eq
import validate_exl3 as validator
