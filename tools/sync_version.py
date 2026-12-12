"""Refresh the static README version from the application source."""
import re
from pathlib import Path
import runpy

root = Path(__file__).resolve().parents[1]
version = runpy.run_path(str(root/'trcore/__init__.py'))['__version__']
path = root/'README.md'
text = path.read_text(encoding='utf-8')
updated, n = re.subn(r'当前版本 [*][*][^*]+[*][*]', f'当前版本 **{version}**', text)
if n != 1:
    raise ValueError('Missing or ambiguous README version')
if updated != text:
    path.write_bytes(updated.encode('utf-8'))
