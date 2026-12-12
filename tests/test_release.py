from pathlib import Path

from trcore import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_documented_version():
    assert f'当前版本 **{__version__}**' in (ROOT/'README.md').read_text(encoding='utf-8')
    assert (ROOT/'CHANGELOG.md').read_text(encoding='utf-8').splitlines()[2].startswith(f'## {__version__}（')


def test_application_icon():
    from trgui.app import make_app
    app = make_app([])
    icon = app.windowIcon()
    assert {16, 32, 48, 256} <= {s.width() for s in icon.availableSizes()}
    for n in (16, 32, 48, 256):
        assert not icon.pixmap(n, n).isNull()
