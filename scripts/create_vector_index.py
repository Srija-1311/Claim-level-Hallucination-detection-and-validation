import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.vector_index import ensure_vector_index


def main() -> None:
    result = ensure_vector_index()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
