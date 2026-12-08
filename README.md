# adc-001 Checkpoint Transfer Lab

Local run

```bash
npm ci
npm run dev
```

Container run

```bash
docker compose up --build
```

The workbench runs deterministic checkpoint migration scenarios in the browser. Tensor and optimizer digests are sample data.

## Shard manifest ledger

Each checkpoint carries a verifiable shard manifest. Every entry records its source
node, tensor digest, optimizer digest, global training step and byte size.

Validation rules:

- The sum of entry bytes must equal the checkpoint's declared total.
- Duplicate shard ids are kept as separate rows and reported; a later entry never
  silently replaces an earlier one.
- A shard missing either tensor or optimizer state, or with a wrong step, blocks
  recovery. The run is only marked recoverable when total, duplicates, pairing and
  digest comparison all pass.

The workbench ships three cross-check scenarios:

| Scenario | What it proves |
| --- | --- |
| `顺序不同 · 内容相同` | Entries listed in a different order still compare field-by-field and stay recoverable. |
| `摘要冲突` | Tensor/optimizer digest conflicts are located per shard and field, with the source value and source node preserved. |
| `重复编号 · 缺配对状态` | Duplicate ids and a missing optimizer digest surface, and the manifest total diverges from the declared 324 GB. |

Run records are append-only. Every run stores the source/target topology versions,
input manifest digests, confirmed shards, capacity result, and failed stage. Changing
node count or sharding mode triggers a fresh verification; earlier runs are never
overwritten.
