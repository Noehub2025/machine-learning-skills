"""Forward a read-only query to the paper library installed alongside the skill."""

from pathlib import Path
import subprocess
import sys


def main():
    library = Path(__file__).resolve().parents[2] / "paper-methods"
    reader = library / "query_literature.py"
    if not reader.is_file():
        print(f"Missing paper-methods reader at {reader}. Install the library beside the skill.", file=sys.stderr)
        return 1
    return subprocess.run([sys.executable, str(reader), *sys.argv[1:]]).returncode


if __name__ == "__main__":
    sys.exit(main())
