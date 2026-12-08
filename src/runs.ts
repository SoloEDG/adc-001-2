import type { CapacityReport, Manifest, ManifestComparison, ManifestValidation } from './manifest'
import { checkCapacity, compareManifests, manifestDigest, validateManifest } from './manifest'

export type RunParameters = {
  nodeCount: number
  mode: 'partitioned' | 'replicated'
  sourceTopologyVersion: string
  targetTopologyVersion: string
}

export type RunSnapshot = {
  sourceManifestDigest: string
  targetManifestDigest: string
  sourceCheckpoint: string
  targetCheckpoint: string
  capacity: CapacityReport
  stateSummary: ManifestValidation['stateSummary'] & {
    targetComplete: number
    targetIncomplete: number
    targetTotalEntries: number
  }
  comparison: {
    orderOnly: boolean
    equivalent: boolean
    differenceCount: number
    differences: ManifestComparison['differences']
    onlyInSource: string[]
    onlyInTarget: string[]
    duplicateIds: string[]
    conclusion: string
  }
  confirmedShards: string[]
  failedStage: string | null
  recoverable: boolean
}

export type RunRecord = {
  id: string
  sequence: number
  createdAt: string
  parameters: RunParameters
  snapshot: RunSnapshot
}

/** Immutably append a record; existing records are never mutated or replaced. */
export function appendRun(history: RunRecord[], record: RunRecord): RunRecord[] {
  return [...history, record]
}

export function cloneSnapshot(snapshot: RunSnapshot): RunSnapshot {
  return structuredClone(snapshot)
}

export function buildRunRecord(
  sequence: number,
  parameters: RunParameters,
  snapshot: RunSnapshot,
  now: Date = new Date(),
): RunRecord {
  return {
    id: `RUN-${String(sequence).padStart(4, '0')}`,
    sequence,
    createdAt: now.toISOString(),
    parameters: { ...parameters },
    snapshot: cloneSnapshot(snapshot),
  }
}

export function failedStageOf(input: {
  source: ManifestValidation
  target: ManifestValidation
  capacity: CapacityReport
  equivalent: boolean
}): string | null {
  if (!input.source.recoverable) return '源分片清单校验'
  if (!input.target.recoverable) return '目标分片清单校验'
  if (!input.capacity.ok) return '目标容量分配'
  if (!input.equivalent) return '张量/优化器摘要比对'
  return null
}

export function evaluateRun(
  source: Manifest,
  target: Manifest,
  parameters: RunParameters,
): RunSnapshot {
  const sourceValidation = validateManifest(source)
  const targetValidation = validateManifest(target)
  const comparison = compareManifests(source, target)
  const capacity = checkCapacity(parameters.nodeCount, parameters.mode, target.entries)
  const failedStage = failedStageOf({
    source: sourceValidation,
    target: targetValidation,
    capacity,
    equivalent: comparison.equivalent,
  })
  const confirmedShards = comparison.shardRows
    .filter((row) => row.status === 'match')
    .map((row) => row.shardId)

  return {
    sourceManifestDigest: manifestDigest(source),
    targetManifestDigest: manifestDigest(target),
    sourceCheckpoint: source.checkpoint,
    targetCheckpoint: target.checkpoint,
    capacity,
    stateSummary: {
      ...sourceValidation.stateSummary,
      targetComplete: targetValidation.stateSummary.complete,
      targetIncomplete: targetValidation.stateSummary.incomplete,
      targetTotalEntries: targetValidation.stateSummary.totalEntries,
    },
    comparison: {
      orderOnly: comparison.orderOnly,
      equivalent: comparison.equivalent,
      differenceCount: comparison.differences.length,
      differences: comparison.differences,
      onlyInSource: comparison.onlyInSource,
      onlyInTarget: comparison.onlyInTarget,
      duplicateIds: comparison.duplicateIds,
      conclusion: comparison.conclusion,
    },
    confirmedShards,
    failedStage,
    recoverable: comparison.recoverable && capacity.ok,
  }
}
