from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict
from uuid import uuid4


def export_report(report: Dict[str, object], output_dir: str = "outputs") -> str:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    filename = datetime.now().strftime("report_%Y%m%d_%H%M%S_") + uuid4().hex + ".json"
    file_path = path / filename
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    with file_path.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return str(file_path)
