# v14 Sub session sample (qid=602)

Source for `docs/assets/v14_sub_dsh_trajectory.png`.

| Field | Value |
|-------|-------|
| `query_id` | 602 |
| `episode_id` | `ea1df6b6-cc08-47bb-b9e3-f91712b626b9` |
| `session_id` | `sub-1deb2ab493d7` |
| `final_em` | 1 |
| `n_search` | 3 |
| `submit_report` | accepted |

## Layout

```text
sub-1deb2ab493d7/
└── session.jsonl.zstd
```

## Inspect

```bash
zstd -dc docs/assets/samples/v14_qid602_sub-1deb2ab493d7/session.jsonl.zstd | head
python -c "
from pathlib import Path
from native_ma.dsh_session_parse import parse_session_zstd
tr = parse_session_zstd(Path('docs/assets/samples/v14_qid602_sub-1deb2ab493d7/session.jsonl.zstd'))
print(tr.session_id, tr.n_search, tr.submit_report_accepted)
"
```

Original path (gitignored): `trajectories/native_ma/train_full_v14_dsh/sessions/ea1df6b6-cc08-47bb-b9e3-f91712b626b9/.../sub-1deb2ab493d7/session.jsonl.zstd`
