"""Run figure jobs with NatureStyle. Executed by the Python of the Origin MCP server, not by UltraSpecFlow's own:

    python ns_runner.py <NatureStyle folder> <jobs.json> <output folder> [workers]

Prints one line 'TRSTUDIO_RESULT {json}' with ok, failed and run_dir (the folder plot_batch wrote into).
"""
import json
import sys
from pathlib import Path


def main():
    naturestyle, spec, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else None
    sys.path.insert(0, str(naturestyle))
    from plot_batch import Job, batch
    jobs = [Job(j['preset'], j['files'] if len(j['files']) > 1 or j['preset'] == 'spectra_lines' else j['files'][0],
                j.get('options') or {}, j.get('name')) for j in json.loads(spec.read_text(encoding='utf-8'))['jobs']]
    before = {p for p in out.rglob('batch_log.csv')}
    failed = batch(jobs, out, workers=workers)
    logs = sorted(set(out.rglob('batch_log.csv')) - before, key=lambda p: p.stat().st_mtime)
    run_dir = str(logs[-1].parent) if logs else str(out)
    print('TRSTUDIO_RESULT ' + json.dumps(dict(ok=not failed, failed=list(failed), run_dir=run_dir)), flush=True)


if __name__ == '__main__':
    main()
