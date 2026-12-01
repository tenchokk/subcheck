# subcheck

A CLI tool that validates your submission file against the sample submission before you upload it.

Competition platforms limit submissions, sometimes to five a day, sometimes to six for the whole problem. Losing an attempt just because the file had a duplicate id, or a `NaN` left in one row, is costly. And the platform's error message is often just "Invalid submission". `subcheck` catches those same mistakes on your local machine, and tells you which row or which id has the problem.

## What gets checked

| Check | What it looks for |
|---|---|
| `columns` | Columns missing, extra, or in the wrong order |
| `row_count` | Row count differs from the sample |
| `ids` | Duplicate ids, missing ids, unknown ids, empty ids, different order |
| `missing_values` | Empty cells, `NaN`, `inf` |
| `types` | Text in a numeric column, decimal values in an integer column |
| `range` | A value outside the range you gave (like a probability in `[0, 1]`) |
| `labels` | A label not in the allowed list (including mistakes like `Dog` vs `dog`) |
| `row_sum` | Probability columns don't sum to 1 per row |
| `constant` | A single value across the whole column, which is usually a bug |
| `file` | UTF-8 BOM or invalid encoding |

The first five checks run automatically from the sample file. For `range`, `labels`, and `row_sum` you have to provide the rule, because sample submissions usually contain dummy values and you can't infer the correct range from them.

## Install

```bash
git clone https://github.com/tenchokk/subcheck.git
cd subcheck
pip install .
```

Requires Python 3.9+; dependencies are `pandas` and `numpy`.

## Usage

The simplest form:

```bash
subcheck submission.csv --sample sample_submission.csv
```

With rules:

```bash
subcheck submission.csv --sample sample_submission.csv \
    --range confidence:0:1 \
    --labels label:cat,dog,bird
```

| Option | What it does |
|---|---|
| `-s, --sample FILE` | Sample submission; columns, ids, and row count come from here |
| `--id COL` | Id column (default: the first column) |
| `--range COL:LOW:HIGH` | Allowed numeric range for a column; repeatable |
| `--labels COL:a,b,c` | Allowed labels for a column; repeatable |
| `--labels-from TRAIN COL` | Take the allowed labels from the column of the same name in the train file |
| `--sum-to-one COLS` | Comma-separated probability columns whose row sum must be 1; `all` means every non-id column |
| `--strict-order` | A different row order is an error instead of a warning |
| `--fail-on warning` | Non-zero exit code on warnings too |
| `--json` | Findings as JSON |

You can also run it without a sample file; then only the checks that don't need a reference run (duplicate ids, `NaN`, range, labels).

## Example

The `examples/` folder contains one correct and one deliberately broken submission:

```bash
subcheck examples/broken_submission.csv --sample examples/sample_submission.csv \
    --range confidence:0:1 --labels label:cat,dog,bird
```

```
examples/broken_submission.csv: 8 rows

[FAIL] ids: 1 id(s) appear more than once
       e.g. img_005
[FAIL] ids: 2 expected id(s) are missing
       e.g. img_006, img_008
[FAIL] ids: 1 id(s) are not in the sample file
       e.g. img_009
[FAIL] missing_values: 'confidence' has 1 empty/NaN value(s)
       e.g. row 5
[FAIL] range: 'confidence' has 1 value(s) outside [0, 1] (min 0.49, max 1.4)
       e.g. 1.4
[FAIL] labels: 'label' has 1 value(s) outside the allowed labels
       e.g. Dog

6 error(s), 0 warning(s)
```

Note that the row count here is correct (8 rows), so a script that only checks the length would have passed this file. Row numbers follow the file's lines, so the header is line 1.

On the correct file:

```
examples/good_submission.csv: 8 rows

[ ok ] nothing wrong found

0 error(s), 0 warning(s)
```

## Using it from Python

You can call it directly at the end of your training script, so a broken file never gets written:

```python
import pandas as pd
from subcheck import run_all

findings = run_all(submission_df, sample_df, ranges=[("confidence", 0, 1)])
errors = [f for f in findings if f.level == "error"]
assert not errors, "\n".join(f.message for f in errors)
```

## Exit codes

| Code | Meaning |
|---|---|
| 0 | The file is fine |
| 1 | At least one error (or a warning, with `--fail-on warning`) |
| 2 | The file could not be read |

## Some design decisions

- **Ids are always read as text.** This keeps `001` and `1` distinct, and long numeric ids don't get mangled by turning into floats.
- **Row order is only a warning by default.** Most graders join on id, but some read line by line. If your platform is the second kind, use `--strict-order`.
- **Labels are case-sensitive.** Treating `Dog` and `dog` as the same would be easy, but the grader won't.

## Limitations

- It checks format, not quality. A file can be valid and its predictions still useless.
- Only CSV and TSV are supported. No JSON or Parquet submissions yet.
- Every platform has some special rules of its own (like space-separated multi-label strings). There are no built-in checks for those yet; open an issue and we'll add them.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Pull requests are welcome. A new check is a function in `src/subcheck/checks.py` that returns a list of `Finding`.

## License

MIT. See [LICENSE](LICENSE) for details.
