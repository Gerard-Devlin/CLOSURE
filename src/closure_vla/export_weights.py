"""Create an external, SHA-256-locked deployment manifest from a training report."""
import argparse
import json
from pathlib import Path

from .runtime import sha256


def export(report_path, output):
    report_path = report_path.resolve()
    report = json.loads(report_path.read_text())
    if report['phase'] != 'train' or report.get('smoke'):
        raise ValueError('release weights require completed, non-smoke training')
    files = dict(report=report_path)
    for key, field in (('coefficients', 'source_coefficients_sha256'), ('updates', 'updates_sha256')):
        # Co-located training artifacts can be moved together after training.
        path = report_path.parent/Path(report[key]).name
        if sha256(path) != report[field]:
            raise ValueError(f'training report does not match {key}')
        files[key] = path
    out = {'arm':'read_action'}
    for key, value in files.items():
        out[key] = str(value)
        out[key+'_sha256'] = sha256(value)
    with output.open('x') as f:
        json.dump(dict(suite=report['suite'], selected=out), f, indent=2)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    export(a.report, a.output)
