export type ShardEntry = {
  id: string
  sourceNode: string
  tensorDigest: string | null
  optimizerDigest: string | null
  step: number | null
  bytes: number
}

export type Manifest = {
  id: string
  label: string
  checkpoint: string
  declaredTotalBytes: number
  expectedStep: number
  expectedShardIds: string[]
  entries: ShardEntry[]
}

export type EntryCheck = {
  index: number
  shardId: string
  duplicateOf: number | null
  issues: string[]
  recoverable: boolean
}

export type ManifestValidation = {
  declaredTotalBytes: number
  actualTotalBytes: number
  totalMatches: boolean
  duplicateIds: string[]
  missingIds: string[]
  unexpectedIds: string[]
  incompleteIds: string[]
  entryChecks: EntryCheck[]
  stateSummary: {
    totalEntries: number
    complete: number
    incomplete: number
    duplicates: number
    uniqueShards: number
    expectedShards: number
  }
  recoverable: boolean
  issues: string[]
}

export type DiffField =
  | 'presence'
  | 'sourceNode'
  | 'tensorDigest'
  | 'optimizerDigest'
  | 'step'
  | 'bytes'

export type FieldDiff = {
  shardId: string
  field: DiffField
  sourceValue: string | null
  targetValue: string | null
  sourceOrigin: string
  targetOrigin: string
}

export type ShardComparison = {
  shardId: string
  sourceNode: string | null
  targetNode: string | null
  sourceTensor: string | null
  targetTensor: string | null
  sourceOptimizer: string | null
  targetOptimizer: string | null
  sourceStep: number | null
  targetStep: number | null
  sourceBytes: number | null
  targetBytes: number | null
  status: 'match' | 'different' | 'missing-in-target' | 'duplicate'
  diffs: FieldDiff[]
  recoverable: boolean
}

export type ManifestComparison = {
  orderOnly: boolean
  equivalent: boolean
  differences: FieldDiff[]
  shardRows: ShardComparison[]
  onlyInSource: string[]
  onlyInTarget: string[]
  duplicateIds: string[]
  sourceValidation: ManifestValidation
  targetValidation: ManifestValidation
  recoverable: boolean
  conclusion: string
}

export type CapacitySlot = {
  nodeId: string
  shardIds: string[]
  usedBytes: number
  capacityBytes: number
  overCapacity: boolean
}

export type CapacityReport = {
  slots: CapacitySlot[]
  overCapacityNodes: string[]
  ok: boolean
}

const emptyValue = '∅'

/** FNV-1a over a canonical, order-stable serialization. Sample data, not a crypto digest. */
export function stableDigest(input: string): string {
  let hash = 0x811c9dc5
  for (let index = 0; index < input.length; index += 1) {
    hash ^= input.charCodeAt(index)
    hash = Math.imul(hash, 0x01000193)
  }
  return (hash >>> 0).toString(16).padStart(8, '0')
}

export function canonicalManifest(manifest: Manifest): string {
  const header = [
    manifest.checkpoint,
    String(manifest.declaredTotalBytes),
    String(manifest.expectedStep),
    manifest.expectedShardIds.join(','),
  ].join('|')
  const entries = manifest.entries
    .map((entry, index) => ({ entry, index }))
    // Sort by shard id, then by original occurrence so duplicate ids are never collapsed.
    .sort((left, right) => left.entry.id.localeCompare(right.entry.id) || left.index - right.index)
    .map(({ entry }) => [
      entry.id,
      entry.sourceNode,
      entry.tensorDigest ?? emptyValue,
      entry.optimizerDigest ?? emptyValue,
      entry.step == null ? emptyValue : String(entry.step),
      String(entry.bytes),
    ].join('|'))
    .join('\n')
  return `${header}\n${entries}`
}

export function manifestDigest(manifest: Manifest): string {
  return stableDigest(canonicalManifest(manifest))
}

export function validateManifest(manifest: Manifest): ManifestValidation {
  const firstIndexById = new Map<string, number>()
  const duplicateIds = new Set<string>()
  const incompleteIds = new Set<string>()
  const entryChecks: EntryCheck[] = []
  const issues: string[] = []

  manifest.entries.forEach((entry, index) => {
    const entryIssues: string[] = []
    let duplicateOf: number | null = null

    const firstIndex = firstIndexById.get(entry.id)
    if (firstIndex == null) {
      firstIndexById.set(entry.id, index)
    } else {
      duplicateOf = firstIndex
      duplicateIds.add(entry.id)
      entryIssues.push('duplicate-id')
      issues.push(`${entry.id} 在第 ${index + 1} 项重复，首个记录位于第 ${firstIndex + 1} 项；保留两条原始记录`)
    }

    if (!entry.sourceNode.trim()) entryIssues.push('source-node-missing')
    if (!entry.tensorDigest) entryIssues.push('tensor-digest-missing')
    if (!entry.optimizerDigest) entryIssues.push('optimizer-digest-missing')
    if (entry.step == null) {
      entryIssues.push('step-missing')
    } else if (entry.step !== manifest.expectedStep) {
      entryIssues.push('step-mismatch')
    }
    if (!Number.isFinite(entry.bytes) || entry.bytes <= 0) entryIssues.push('bytes-invalid')

    const missingPair =
      entryIssues.includes('tensor-digest-missing') ||
      entryIssues.includes('optimizer-digest-missing')
    if (missingPair || entryIssues.includes('step-missing') || entryIssues.includes('step-mismatch') || entryIssues.includes('bytes-invalid')) {
      incompleteIds.add(entry.id)
    }
    if (missingPair) {
      issues.push(`${entry.id} 缺少${entry.tensorDigest ? '优化器' : entry.optimizerDigest ? '张量' : '张量与优化器'}状态摘要`)
    }

    const recoverable =
      duplicateOf == null &&
      entryIssues.length === 0

    entryChecks.push({ index, shardId: entry.id, duplicateOf, issues: entryIssues, recoverable })
  })

  const expectedIds = new Set(manifest.expectedShardIds)
  const seenIds = new Set(manifest.entries.map((entry) => entry.id))
  const missingIds = manifest.expectedShardIds.filter((id) => !seenIds.has(id))
  const unexpectedIds = manifest.entries
    .filter((entry) => !expectedIds.has(entry.id))
    .map((entry) => entry.id)
  if (missingIds.length) issues.push(`清单缺少声明分片：${missingIds.join('、')}`)
  if (unexpectedIds.length) issues.push(`清单包含未声明分片：${[...new Set(unexpectedIds)].join('、')}`)

  const actualTotalBytes = manifest.entries.reduce((sum, entry) => sum + entry.bytes, 0)
  const totalMatches = actualTotalBytes === manifest.declaredTotalBytes
  if (!totalMatches) {
    issues.push(
      `清单总量 ${actualTotalBytes} GB 不等于检查点声明值 ${manifest.declaredTotalBytes} GB`,
    )
  }

  const stateSummary = {
    totalEntries: manifest.entries.length,
    complete: entryChecks.filter((check) => check.recoverable).length,
    incomplete: incompleteIds.size,
    duplicates: manifest.entries.filter((_, index) => entryChecks[index]?.duplicateOf != null).length,
    uniqueShards: new Set(manifest.entries.map((entry) => entry.id)).size,
    expectedShards: manifest.expectedShardIds.length,
  }

  const recoverable =
    totalMatches &&
    duplicateIds.size === 0 &&
    missingIds.length === 0 &&
    unexpectedIds.length === 0 &&
    incompleteIds.size === 0 &&
    manifest.entries.length === manifest.expectedShardIds.length &&
    manifest.entries.every((entry) =>
      entry.sourceNode.trim() &&
      entry.tensorDigest &&
      entry.optimizerDigest &&
      entry.step === manifest.expectedStep &&
      Number.isFinite(entry.bytes) &&
      entry.bytes > 0
    )

  if (!recoverable && issues.length === 0) issues.push('清单未满足逐项完整配对条件')

  return {
    declaredTotalBytes: manifest.declaredTotalBytes,
    actualTotalBytes,
    totalMatches,
    duplicateIds: [...duplicateIds],
    missingIds,
    unexpectedIds: [...new Set(unexpectedIds)],
    incompleteIds: [...incompleteIds],
    entryChecks,
    stateSummary,
    recoverable,
    issues,
  }
}

function keyOf(manifest: Manifest, shardId: string): ShardEntry | null {
  const matches = manifest.entries.filter((entry) => entry.id === shardId)
  return matches.length === 1 ? matches[0] : null
}

function display(value: string | number | null): string | null {
  if (value == null) return null
  return String(value)
}

function origin(manifest: Manifest, entry: ShardEntry | null, fallbackNode?: string | null): string {
  if (!entry) return `${manifest.label} / 缺失`
  return `${manifest.label} / ${entry.sourceNode || fallbackNode || '未知节点'}`
}

export function compareManifests(source: Manifest, target: Manifest): ManifestComparison {
  const sourceValidation = validateManifest(source)
  const targetValidation = validateManifest(target)
  const allIds = [...new Set([
    ...source.expectedShardIds,
    ...target.expectedShardIds,
    ...source.entries.map((entry) => entry.id),
    ...target.entries.map((entry) => entry.id),
  ])]
  const duplicateIds = [...new Set([...sourceValidation.duplicateIds, ...targetValidation.duplicateIds])]
  const onlyInSource = source.entries
    .filter((entry, index) => !target.entries.some((candidate) => candidate.id === entry.id) && source.entries.findIndex((candidate) => candidate.id === entry.id) === index)
    .map((entry) => entry.id)
  const onlyInTarget = target.entries
    .filter((entry, index) => !source.entries.some((candidate) => candidate.id === entry.id) && target.entries.findIndex((candidate) => candidate.id === entry.id) === index)
    .map((entry) => entry.id)

  const differences: FieldDiff[] = []
  let orderOnly = false

  const targetOrder = target.entries.map((entry) => entry.id)
  const sourceUniqueOrder = source.entries
    .map((entry) => entry.id)
    .filter((id, index, list) => list.indexOf(id) === index)
  if (sourceUniqueOrder.join('|') !== targetOrder.join('|')) orderOnly = true

  const shardRows: ShardComparison[] = []

  for (const shardId of allIds) {
    const sourceEntry = keyOf(source, shardId)
    const targetEntry = keyOf(target, shardId)
    const sourceDuplicate = source.entries.filter((entry) => entry.id === shardId).length > 1
    const targetDuplicate = target.entries.filter((entry) => entry.id === shardId).length > 1
    const diffs: FieldDiff[] = []

    if (!sourceEntry || !targetEntry) {
      const presentSource = sourceEntry ?? source.entries.find((entry) => entry.id === shardId) ?? null
      const presentTarget = targetEntry ?? target.entries.find((entry) => entry.id === shardId) ?? null
      diffs.push({
        shardId,
        field: 'presence',
        sourceValue: presentSource ? 'present' : null,
        targetValue: presentTarget ? 'present' : null,
        sourceOrigin: origin(source, presentSource),
        targetOrigin: origin(target, presentTarget),
      })
      if (presentSource && !presentTarget) {
        for (const field of ['sourceNode', 'tensorDigest', 'optimizerDigest', 'step', 'bytes'] as DiffField[]) {
          diffs.push({
            shardId,
            field,
            sourceValue: display(presentSource[field as keyof ShardEntry] as string | number | null),
            targetValue: null,
            sourceOrigin: origin(source, presentSource),
            targetOrigin: origin(target, null),
          })
        }
      }
    } else {
      const fields: Array<{ field: DiffField; sourceValue: string | number | null; targetValue: string | number | null }> = [
        { field: 'sourceNode', sourceValue: sourceEntry.sourceNode, targetValue: targetEntry.sourceNode },
        { field: 'tensorDigest', sourceValue: sourceEntry.tensorDigest, targetValue: targetEntry.tensorDigest },
        { field: 'optimizerDigest', sourceValue: sourceEntry.optimizerDigest, targetValue: targetEntry.optimizerDigest },
        { field: 'step', sourceValue: sourceEntry.step, targetValue: targetEntry.step },
        { field: 'bytes', sourceValue: sourceEntry.bytes, targetValue: targetEntry.bytes },
      ]
      for (const field of fields) {
        if (display(field.sourceValue) === display(field.targetValue)) continue
        diffs.push({
          shardId,
          field: field.field,
          sourceValue: display(field.sourceValue),
          targetValue: display(field.targetValue),
          sourceOrigin: origin(source, sourceEntry),
          targetOrigin: origin(target, targetEntry),
        })
      }
    }

    if (sourceDuplicate || targetDuplicate) {
      diffs.push({
        shardId,
        field: 'presence',
        sourceValue: sourceDuplicate ? `${source.entries.filter((entry) => entry.id === shardId).length} 条` : '1 条',
        targetValue: targetDuplicate ? `${target.entries.filter((entry) => entry.id === shardId).length} 条` : '1 条',
        sourceOrigin: `${source.label} / ${shardId}`,
        targetOrigin: `${target.label} / ${shardId}`,
      })
    }

    differences.push(...diffs)
    const status: ShardComparison['status'] =
      sourceDuplicate || targetDuplicate
        ? 'duplicate'
        : !targetEntry
          ? 'missing-in-target'
          : diffs.length > 0
            ? 'different'
            : 'match'
    const sourceNode = sourceEntry?.sourceNode ?? source.entries.find((entry) => entry.id === shardId)?.sourceNode ?? null
    const targetNode = targetEntry?.sourceNode ?? target.entries.find((entry) => entry.id === shardId)?.sourceNode ?? null
    shardRows.push({
      shardId,
      sourceNode,
      targetNode,
      sourceTensor: sourceEntry?.tensorDigest ?? null,
      targetTensor: targetEntry?.tensorDigest ?? null,
      sourceOptimizer: sourceEntry?.optimizerDigest ?? null,
      targetOptimizer: targetEntry?.optimizerDigest ?? null,
      sourceStep: sourceEntry?.step ?? null,
      targetStep: targetEntry?.step ?? null,
      sourceBytes: sourceEntry?.bytes ?? null,
      targetBytes: targetEntry?.bytes ?? null,
      status,
      diffs,
      recoverable: status === 'match' && sourceValidation.recoverable && targetValidation.recoverable,
    })
  }

  const equivalent = differences.length === 0 && !onlyInSource.length && !onlyInTarget.length && duplicateIds.length === 0
  const recoverable = equivalent && sourceValidation.recoverable && targetValidation.recoverable
  const conclusion = !equivalent
    ? `发现 ${differences.length} 处差异（${differences.map((diff) => `${diff.shardId}.${diff.field}`).join('、')}），不可恢复`
    : !sourceValidation.recoverable || !targetValidation.recoverable
      ? `分片内容一致，但清单存在完整性/总量问题，不可恢复`
      : orderOnly
        ? `分片顺序不同，内容逐项一致，可恢复`
        : `逐项一致，可恢复`

  return {
    orderOnly,
    equivalent,
    differences,
    shardRows,
    onlyInSource,
    onlyInTarget,
    duplicateIds,
    sourceValidation,
    targetValidation,
    recoverable,
    conclusion,
  }
}

export type PartitionMode = 'partitioned' | 'replicated'

export function checkCapacity(
  nodeCount: number,
  mode: PartitionMode,
  entries: ShardEntry[],
): CapacityReport {
  const nodes = Array.from({ length: nodeCount }, (_, index) => ({
    nodeId: `worker-${String(index + 1).padStart(2, '0')}`,
    shardIds: [] as string[],
    usedBytes: 0,
    capacityBytes: mode === 'partitioned' ? 96 : 384,
  }))

  if (mode === 'replicated') {
    entries.forEach((entry) => {
      nodes.forEach((node) => {
        node.shardIds.push(entry.id)
        node.usedBytes += entry.bytes
      })
    })
  } else {
    entries.forEach((entry, index) => {
      // Duplicate entries are placed as separate entries so capacity reflects the raw manifest.
      const node = nodes[index % nodeCount]
      node.shardIds.push(entry.id)
      node.usedBytes += entry.bytes
    })
  }

  const slots: CapacitySlot[] = nodes.map((node) => ({
    nodeId: node.nodeId,
    shardIds: node.shardIds,
    usedBytes: node.usedBytes,
    capacityBytes: node.capacityBytes,
    overCapacity: node.usedBytes > node.capacityBytes,
  }))
  const overCapacityNodes = slots.filter((slot) => slot.overCapacity).map((slot) => slot.nodeId)

  return { slots, overCapacityNodes, ok: overCapacityNodes.length === 0 }
}
