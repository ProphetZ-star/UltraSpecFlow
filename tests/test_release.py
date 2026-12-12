from pathlib import Path

from trcore import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_documented_version():
    assert f'当前版本 **{__version__}**' in (ROOT/'README.md').read_text(encoding='utf-8')
    assert (ROOT/'CHANGELOG.md').read_text(encoding='utf-8').splitlines()[2].startswith(f'## {__version__}（')
