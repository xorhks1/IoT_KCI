"""Check that the README retains the report's representative numeric tables."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    tables = json.loads((ROOT / 'results/report_tables.json').read_text(encoding='utf-8'))
    by_number = {table['report_table']: table['rows'] for table in tables}
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    report_doc = (ROOT / 'docs/report-results.md').read_text(encoding='utf-8')
    checked = 0
    for table, rows in [(8, [1, 2, 3, 4, 7]), (9, [1, 2, 3])]:
        for row in rows:
            values = by_number[table][row][1:]
            assert '| ' + ' | '.join(values) + ' |' in readme, (table, row, values)
            checked += len(values)
    for table in tables:
        for row in table['rows'][1:]:
            assert all(str(value) in report_doc for value in row), (table['report_table'], row)
    print(json.dumps({'passed': True, 'report_tables': len(tables),
                      'representative_numeric_cells': checked}, indent=2))


if __name__ == '__main__':
    main()
