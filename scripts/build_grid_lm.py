"""Build a 3-gram KenLM language model from GRID alignment files.

Usage:
    python scripts/build_grid_lm.py

The script:
    1. Scans data/ for .align files (recursively)
    2. Extracts word tokens (skips "sil" and "sp")
    3. Writes a sentence-per-line corpus to models/grid_corpus.txt
    4. Builds a 3-gram KenLM .arpa file at models/grid_lm.arpa

KenLM is tried in this order:
    - kenlm Python package (pip install https://github.com/kpu/kenlm/archive/master.zip)
    - lmplz command-line tool (from KenLM's build/bin/)
    - Clear compilation/installation instructions
"""

import subprocess
import sys
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALIGNMENT_GLOB = "data/**/*.align"
CORPUS_PATH = PROJECT_ROOT / "models" / "grid_corpus.txt"
ARPA_PATH = PROJECT_ROOT / "models" / "grid_lm.arpa"
ARPA_BIN_PATH = PROJECT_ROOT / "models" / "grid_lm.bin"


def collect_alignments() -> list[Path]:
    """Return every .align file under data/, sorted."""
    return sorted(PROJECT_ROOT.rglob("*.align"))


def extract_sentences(align_paths: list[Path]) -> list[str]:
    """Extract one sentence per alignment file, skipping sil/sp tokens."""
    sentences: list[str] = []
    for path in align_paths:
        words: list[str] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 3:
                    token = parts[2].lower()
                    if token not in ("sil", "sp", ""):
                        words.append(token)
        except (OSError, UnicodeDecodeError) as exc:
            print(f"⚠️  Skipping unreadable {path}: {exc}")
            continue
        if words:
            sentences.append(" ".join(words))
    return sentences


def write_corpus(sentences: list[str]) -> Path:
    """Write one sentence per line to models/grid_corpus.txt."""
    PROJECT_ROOT.joinpath("models").mkdir(parents=True, exist_ok=True)
    CORPUS_PATH.write_text("\n".join(sentences) + "\n", encoding="utf-8")
    print(f"✅ Wrote {len(sentences)} sentences to {CORPUS_PATH}")
    return CORPUS_PATH


def build_via_kenlm_package(corpus_path: Path) -> bool:
    """Try the kenlm Python package (order=3)."""
    try:
        import kenlm
    except ImportError:
        print("  → kenlm Python package not installed.")
        return False

    try:
        # kenlm's estimate module is not publicly available in the pip package,
        # so we fall through to lmplz.  Print a hint and return False.
        print("  → kenlm package found but does not expose training in the pip build.")
        print("  → Falling back to lmplz command-line tool.")
        return False
    except Exception as exc:
        print(f"  → kenlm training error: {exc}")
        return False


def build_via_lmplz(corpus_path: Path) -> bool:
    """Try the lmplz command-line tool from a compiled KenLM build."""
    lmplz = shutil.which("lmplz")
    if lmplz is None:
        # Check common locations
        candidates = [
            Path.home() / "kenlm" / "build" / "bin" / "lmplz",
            Path("/usr/local/bin/lmplz"),
            Path("/usr/bin/lmplz"),
        ]
        for candidate in candidates:
            if candidate.exists():
                lmplz = str(candidate)
                break

    if lmplz is None:
        print("  → lmplz not found in PATH or common locations.")
        return False

    try:
        cmd = [lmplz, "-o", "3", "--discount_fallback"]
        with open(corpus_path, "r", encoding="utf-8") as corpus_file:
            with open(ARPA_PATH, "w", encoding="utf-8") as arpa_file:
                result = subprocess.run(
                    cmd,
                    stdin=corpus_file,
                    stdout=arpa_file,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True,
                    timeout=300,
                )
        print(f"✅ Built 3-gram KenLM model: {ARPA_PATH}")
        if result.stderr:
            # lmplz often prints progress to stderr; show tail for diagnostics
            stderr_lines = result.stderr.strip().splitlines()
            if stderr_lines:
                print(f"   (lmplz stderr: {stderr_lines[-1]})")
        return True
    except subprocess.TimeoutExpired:
        print("  → lmplz timed out after 5 minutes.")
        return False
    except subprocess.CalledProcessError as exc:
        print(f"  → lmplz failed (exit {exc.returncode}): {exc.stderr}")
        return False
    except OSError as exc:
        print(f"  → Could not run lmplz: {exc}")
        return False


def build_via_kenlm_train(corpus_path: Path) -> bool:
    """Try using kenlm's Python training API (alternative pip install)."""
    try:
        # Some builds expose kenlm.train.Model or kenlm.estimate; try imports
        from kenlm import train
        train_model = train.Model(order=3)
        train_model.fit(str(corpus_path))
        train_model.save(str(ARPA_PATH))
        print(f"✅ Built 3-gram KenLM model via kenlm.train: {ARPA_PATH}")
        return True
    except (ImportError, AttributeError):
        return False
    except Exception as exc:
        print(f"  → kenlm.train failed: {exc}")
        return False


def print_install_instructions() -> None:
    """Print instructions for installing KenLM on multiple platforms."""
    print()
    print("=" * 65)
    print("  KenLM is required for language-model rescoring.")
    print("  The text corpus has been saved — you can build manually.")
    print("=" * 65)
    print()
    print("  Option 1 — Pre-built Python wheel (easiest):")
    print("    pip install https://github.com/kpu/kenlm/archive/master.zip")
    print()
    print("  Option 2 — Compile from source (Windows):")
    print("    1. Install CMake and a C++ compiler (MSVC / Build Tools)")
    print("    2. git clone https://github.com/kpu/kenlm.git")
    print("    3. cd kenlm && mkdir build && cd build")
    print("    4. cmake .. -DENABLE_OPENMP=OFF")
    print("    5. cmake --build . --config Release")
    print("    6. set PATH=%PATH%\\;build\\bin\\")
    print("    7. lmplz -o 3 --discount_fallback < models/grid_corpus.txt > models/grid_lm.arpa")
    print()
    print("  Option 3 — Linux / WSL:")
    print("    sudo apt install kenlm" if sys.platform != "win32" else "")
    print("    # or: conda install -c conda-forge kenlm")
    print()
    print(f"  After KenLM is ready, run this script again, or run manually:")
    print(f"    lmplz -o 3 --discount_fallback < {CORPUS_PATH} > {ARPA_PATH}")
    print()


def main() -> None:
    print("=" * 60)
    print("  GRID KenLM Language Model Builder")
    print("=" * 60)

    # Step 1 — Collect alignments
    print("\n📁 Scanning for .align files...")
    align_paths = collect_alignments()
    if not align_paths:
        print(
            "⚠️  No .align files found under data/.\n\n"
            "   Place GRID alignment files in the data/ directory, for example:\n"
            "     data/alignments/s1/bbal6p.align\n"
            "     data/alignments/s1/bbal7p.align\n\n"
            "   The alignment format is one word per line:\n"
            "     START END token\n"
            "     0 23750 sil\n"
            "     23750 35875 bin\n\n"
            "   You can download GRID corpus alignments from the GRID dataset page."
        )
        sys.exit(1)

    print(f"   Found {len(align_paths)} alignment files.")
    # Show a sample path for context
    print(f"   First file: {align_paths[0].relative_to(PROJECT_ROOT)}")

    # Step 2 — Extract sentences
    print("\n📝 Extracting word sequences...")
    sentences = extract_sentences(align_paths)
    if not sentences:
        print("⚠️  No word tokens found in alignment files.")
        sys.exit(1)
    print(f"   Extracted {len(sentences)} sentences.")

    # Show first 5
    print("\n   First 5 sentences:")
    for i, sentence in enumerate(sentences[:5], start=1):
        print(f"     {i:>3}. {sentence}")

    # Step 3 — Write corpus
    print("\n💾 Writing text corpus...")
    corpus_path = write_corpus(sentences)
    print(f"   Corpus size: {corpus_path.stat().st_size / 1024:.1f} KB")

    # Step 4 — Build KenLM
    print("\n🔨 Building 3-gram KenLM model...")

    if ARPA_PATH.exists():
        print(f"   ⚠️  {ARPA_PATH} already exists. Deleting before rebuild.")
        ARPA_PATH.unlink()

    # Try methods in order
    if build_via_kenlm_train(corpus_path):
        pass
    elif build_via_kenlm_package(corpus_path):
        pass
    elif build_via_lmplz(corpus_path):
        pass
    else:
        print("   ❌ Could not build KenLM model automatically.")
        print_install_instructions()
        sys.exit(1)

    if ARPA_PATH.exists():
        size_kb = ARPA_PATH.stat().st_size / 1024
        print(f"\n🎯 Success! Model saved: {ARPA_PATH} ({size_kb:.1f} KB)")
        print("   The app automatically detects models/grid_lm.arpa at startup.")
        print("   pyctcdecode will use it for word-level language-model rescoring.")
    else:
        print("\n⚠️  Something went wrong — ARPA file was not created.")
        print_install_instructions()
        sys.exit(1)


if __name__ == "__main__":
    main()
