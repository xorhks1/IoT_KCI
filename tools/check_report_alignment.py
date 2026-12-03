"""Check documented tables against the stored experiment results (no training)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))


def numeric_rows_from_results():
    expected = {}
    reproduction = {r['dataset']: r for r in load('reproduction.json')}
    expected['reproduction'] = []
    for dataset in ('mvtec', 'visa'):
        r = reproduction[dataset]
        paper, observed = r['paper_five_seed_mean_percent'], r['observed_mean_percent']
        expected['reproduction'].append([
            f"{paper['I-AUROC']:.2f}", f"{observed['I-AUROC']:.2f}",
            f"{paper['AUPRO']:.2f}", f"{observed['AUPRO']:.2f}"])

    head = {r['dataset']: r for r in load('head_ablation.json')['accuracy_summary']}
    expected['head_reduction'] = []
    for dataset in ('mvtec', 'visa'):
        means = head[dataset]['mean_percent_same_completed_categories']
        expected['head_reduction'].append([
            f"{means[model][metric]:.2f}"
            for metric in ('I-AUROC', 'AP-loc') for model in ('original', 'light')])

    followup = {r['variant']: r for r in load('head_followup_partial.json')['rows']}
    expected['head_followup'] = [
        [f"{followup[name]['metrics_percent'][metric]:.2f}" for metric in ('I-AUROC', 'AP-loc')]
        for name in ('icpr2024', 'head_dw128_v1', 'head_bottleneck512_v1', 'head_dw128_kd_v1')]

    recovery = load('backbone_recovery.json')
    metrics = ('I_AUROC', 'AP_loc', 'FPR95_percent')
    expected['recovery'] = [
        [f"{recovery['results'][name]['macro_mean'][metric]:.2f}" for metric in metrics]
        for name in ('original', 'anchor', 'ordinary_continue', 'response_continue',
                     'detach_reference', 'peak_anchor', 'detach_peak')]
    expected['cost'] = []
    for name in ('original', 'anchor', 'detach_peak'):
        e = recovery['efficiency'][name]
        expected['cost'].append([
            f"{e['parameters'] / 1e6:.2f}", f"{e['MACs_per_image'] / 1e9:.2f}",
            f"{e['median_batch_ms']:.2f}", f"{e['peak_allocated_bytes'] / 1024**3:.3f}"])
    expected['wood'] = []
    for name in ('original', 'response_v1', 'detach_peak'):
        row = next(r for r in recovery['results'][name]['rows'] if r['category'] == 'wood')
        expected['wood'].append([f'{row[metric]:.2f}' for metric in metrics])
    return expected


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    tables = load('report_tables.json')
    by_id = {table['id']: table['rows'] for table in tables}
    require(len(by_id) == len(tables), 'Duplicate table identifiers')
    expected = numeric_rows_from_results()
    require(set(by_id) == set(expected) | {'backbone_models'}, 'Unexpected table set')
    numeric_cells = 0
    for name, rows in expected.items():
        actual = [row[1:] for row in by_id[name][1:]]
        require(actual == rows, f'{name}: documented values differ from stored results')
        numeric_cells += sum(len(row) for row in rows)

    report_doc = (ROOT / 'docs/report-results.md').read_text(encoding='utf-8')
    for name, rows in by_id.items():
        for row in rows[1:]:
            line = '| ' + ' | '.join(row) + ' |'
            require(line in report_doc, f'{name}: missing result row {row}')

    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    checked = 0
    for name, indices in [('recovery', [1, 2, 3, 4, 7]), ('cost', [1, 2, 3])]:
        for index in indices:
            values = by_id[name][index][1:]
            require('| ' + ' | '.join(values) + ' |' in readme,
                    f'{name}: missing README values {values}')
            checked += len(values)

    recovery = load('backbone_recovery.json')['results']
    for name in ('ordinary_continue', 'response_continue', 'detach_peak'):
        value = recovery[name]['macro_mean']['normal_image_pixel_FPR95_percent']
        for document in (readme, report_doc):
            require(f'{value:.3f}' in document, 'Missing normal-image false-positive result')

    print(json.dumps({'passed': True, 'documented_tables': len(tables),
                      'numeric_tables': len(expected), 'numeric_cells': numeric_cells,
                      'readme_numeric_cells': checked}, indent=2))


if __name__ == '__main__':
    main()
