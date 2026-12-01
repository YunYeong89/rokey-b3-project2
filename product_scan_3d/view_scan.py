#!/usr/bin/env python3
"""product-scan-view와 같다. 상대경로는 이 파일이 있는 폴더를 기준으로 한다."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    # 직접 실행 시 프로젝트의 가상환경을 사용한다. 활성화된 가상환경은 존중한다.
    venv_python = ROOT / ".venv" / "bin" / "python"
    if sys.prefix == sys.base_prefix and venv_python.is_file():
        arguments = [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]]
        os.execv(str(venv_python), arguments)
    from product_scan.viewer import main

    sys.exit(main(root=ROOT))
