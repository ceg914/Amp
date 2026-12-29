"""Windows에서 할 점검을 한 번에 하고 결과를 묶음 하나로 만든다. 자세한 설명은 amp/devtools/windows_all.py 참고.

    python scripts/windows_all.py [--quick | --full] [--no-tests] [--no-play] [--device cpu|cuda] [--note 메모] [--out 폴더]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amp.devtools.windows_all import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
