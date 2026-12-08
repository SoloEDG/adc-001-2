import type { Manifest, ShardEntry } from './manifest'

const step = 48_200
const declaredTotalBytes = 324

function entry(
  id: string,
  sourceNode: string,
  tensorDigest: string,
  optimizerDigest: string | null,
  bytes: number,
  entryStep: number | null = step,
): ShardEntry {
  return { id, sourceNode, tensorDigest, optimizerDigest, step: entryStep, bytes }
}

const sourceEntries: ShardEntry[] = [
  entry('S0', 'worker-01', 'a91c7d20', '3f11b0c4', 54),
  entry('S1', 'worker-01', 'e20f4a91', 'b73d22e8', 60),
  entry('S2', 'worker-02', '53b8c1d6', '0a4e9f31', 48),
  entry('S3', 'worker-02', 'c184e7a9', '6d2c8b57', 66),
  entry('S4', 'worker-03', '14da5b3e', '9e17c4d2', 42),
  entry('S5', 'worker-04', '7f33a0cc', '2c85d71a', 54),
]

const expectedShardIds = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5']

export const sourceManifest: Manifest = {
  id: 'source',
  label: '源清单',
  checkpoint: 'checkpoint-48200',
  declaredTotalBytes,
  expectedStep: step,
  expectedShardIds,
  entries: sourceEntries,
}

/** Same shard content, different listing order. */
const orderOnlyEntries: ShardEntry[] = ['S5', 'S3', 'S1', 'S0', 'S4', 'S2'].map(
  (id) => ({ ...sourceEntries.find((candidate) => candidate.id === id)! }),
)

/** Same sizes and order, but two digests conflict with the source. */
const conflictEntries: ShardEntry[] = sourceEntries.map((candidate) => {
  if (candidate.id === 'S3') return { ...candidate, tensorDigest: 'c184e7a0' }
  if (candidate.id === 'S5') return { ...candidate, optimizerDigest: '2c85d71b' }
  return { ...candidate }
})

/** Duplicate shard id plus a missing optimizer digest; total no longer equals the declared value. */
const duplicateEntries: ShardEntry[] = [
  ...sourceEntries.map((candidate) => ({ ...candidate })),
  entry('S4', 'worker-03', '14da5b3e', '9e17c4d2', 42),
]
duplicateEntries[2] = { ...duplicateEntries[2]!, optimizerDigest: null }

export type ScenarioId = 'order' | 'conflict' | 'duplicate'

export type Scenario = {
  id: ScenarioId
  label: string
  hint: string
  target: Manifest
}

function targetManifest(id: string, entries: ShardEntry[]): Manifest {
  return {
    id: 'target',
    label: '目标清单',
    checkpoint: 'checkpoint-48200',
    declaredTotalBytes,
    expectedStep: step,
    expectedShardIds,
    entries,
  }
}

export const scenarios: Scenario[] = [
  {
    id: 'order',
    label: '顺序不同 · 内容相同',
    hint: '分片列出顺序不同，逐项摘要一致；应判为可恢复。',
    target: targetManifest('target-order', orderOnlyEntries),
  },
  {
    id: 'conflict',
    label: '摘要冲突',
    hint: 'S3 张量摘要与 S5 优化器摘要与源清单冲突；应坚持源值并判定不可恢复。',
    target: targetManifest('target-conflict', conflictEntries),
  },
  {
    id: 'duplicate',
    label: '重复编号 · 缺配对状态',
    hint: 'S4 出现两次且 S2 缺少优化器摘要，清单总量偏离声明值。',
    target: targetManifest('target-duplicate', duplicateEntries),
  },
]

export function scenarioById(id: ScenarioId): Scenario {
  return scenarios.find((scenario) => scenario.id === id)!
}
