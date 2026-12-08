import { useMemo, useState } from 'react'
import {
  Activity,
  ArrowDownUp,
  Check,
  CircleAlert,
  FileStack,
  History,
  Layers,
  Play,
  RotateCcw,
  ShieldCheck,
  ShieldX,
  TriangleAlert,
} from 'lucide-react'
import type { Manifest, ManifestValidation } from './manifest'
import { compareManifests, validateManifest } from './manifest'
import { sourceManifest, scenarios, scenarioById, type ScenarioId } from './scenarios'
import { appendRun, buildRunRecord, evaluateRun, type RunRecord } from './runs'

const fieldLabels: Record<string, string> = {
  presence: '存在性 / 重复',
  sourceNode: '来源节点',
  tensorDigest: '张量摘要',
  optimizerDigest: '优化器摘要',
  step: '训练步',
  bytes: '字节数',
}

function formatBytes(bytes: number): string {
  return `${bytes} GB`
}

function entryFlag(check: ManifestValidation['entryChecks'][number]): { label: string; tone: 'ok' | 'warn' | 'bad' } {
  if (check.duplicateOf != null) return { label: `重复 · 首次 #${check.duplicateOf + 1}`, tone: 'bad' }
  if (check.issues.includes('tensor-digest-missing') || check.issues.includes('optimizer-digest-missing')) {
    return { label: '缺少配对状态', tone: 'bad' }
  }
  if (check.issues.includes('step-mismatch') || check.issues.includes('step-missing')) {
    return { label: '训练步不一致', tone: 'bad' }
  }
  if (check.issues.includes('bytes-invalid')) return { label: '字节数无效', tone: 'bad' }
  if (check.issues.includes('source-node-missing')) return { label: '来源缺失', tone: 'bad' }
  return { label: '完整', tone: 'ok' }
}

function nextTopologyVersion(history: RunRecord[]): number {
  const versions = history
    .map((record) => Number(/topo-v(\d+)/.exec(record.parameters.targetTopologyVersion)?.[1] ?? 0))
    .filter((value) => Number.isFinite(value))
  return (versions.length ? Math.max(...versions) : 0) + 1
}

function ManifestTable({ manifest, validation }: { manifest: Manifest; validation: ManifestValidation }) {
  return <div className="table-wrap">
    <table>
      <thead>
        <tr>
          <th>#</th><th>Shard</th><th>来源节点</th><th>Tensor digest</th><th>Optimizer digest</th>
          <th>Step</th><th>Bytes</th><th>清单校验</th>
        </tr>
      </thead>
      <tbody>
        {manifest.entries.map((entry, index) => {
          const flag = entryFlag(validation.entryChecks[index])
          return <tr key={`${entry.id}-${index}`} className={flag.tone === 'bad' ? 'row-bad' : ''}>
            <td className="mono muted">{index + 1}</td>
            <td className="mono strong">{entry.id}</td>
            <td className="mono">{entry.sourceNode || '—'}</td>
            <td className="mono">{entry.tensorDigest ?? '∅'}</td>
            <td className="mono">{entry.optimizerDigest ?? '∅'}</td>
            <td className="mono">{entry.step == null ? '∅' : entry.step.toLocaleString()}</td>
            <td className="mono">{formatBytes(entry.bytes)}</td>
            <td><span className={`status-${flag.tone}`}>{flag.label}</span></td>
          </tr>
        })}
      </tbody>
    </table>
    <div className="manifest-foot">
      <span>声明总量 <b>{formatBytes(validation.declaredTotalBytes)}</b></span>
      <span className={validation.totalMatches ? 'ok-text' : 'bad-text'}>
        分片合计 <b>{formatBytes(validation.actualTotalBytes)}</b> · {validation.totalMatches ? '与声明一致' : `偏差 ${validation.actualTotalBytes - validation.declaredTotalBytes > 0 ? '+' : ''}${validation.actualTotalBytes - validation.declaredTotalBytes} GB`}
      </span>
      <span className={validation.duplicateIds.length ? 'bad-text' : 'ok-text'}>
        重复编号 {validation.duplicateIds.length ? validation.duplicateIds.join('、') : '无'}
      </span>
      <span className={validation.incompleteIds.length ? 'bad-text' : 'ok-text'}>
        配对缺失 {validation.incompleteIds.length ? validation.incompleteIds.join('、') : '无'}
      </span>
    </div>
  </div>
}

export function App() {
  const [scenarioId, setScenarioId] = useState<ScenarioId>('order')
  const [nodes, setNodes] = useState(6)
  const [mode, setMode] = useState<'partitioned' | 'replicated'>('partitioned')
  const [history, setHistory] = useState<RunRecord[]>([])
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)

  const scenario = scenarioById(scenarioId)
  const target = scenario.target

  const hasRecorded = history.length > 0
  // The topology version must not silently change when a run is merely appended.
  const sourceTopologyVersion = 'topo-source · checkpoint-48200'
  const targetTopologyVersion = `topo-v${nextTopologyVersion(history)} · ${nodes} workers · ${mode === 'partitioned' ? 'parameter-sharding' : 'replicated'}`

  const parameters = useMemo(() => ({
    nodeCount: nodes,
    mode,
    sourceTopologyVersion,
    targetTopologyVersion,
  }), [nodes, mode, sourceTopologyVersion, targetTopologyVersion])

  const live = useMemo(() => evaluateRun(sourceManifest, target, parameters), [target, parameters])
  const sourceValidation = useMemo(() => validateManifest(sourceManifest), [])
  const targetValidation = useMemo(() => validateManifest(target), [target])
  const comparison = useMemo(() => compareManifests(sourceManifest, target), [target])

  const latest = history[history.length - 1] ?? null
  const selected = history.find((record) => record.id === selectedRunId) ?? null
  const paramsDirty = !latest ||
    latest.parameters.nodeCount !== nodes ||
    latest.parameters.mode !== mode ||
    latest.snapshot.targetManifestDigest !== live.targetManifestDigest ||
    latest.snapshot.sourceManifestDigest !== live.sourceManifestDigest

  function runVerification() {
    const record = buildRunRecord(history.length + 1, parameters, live)
    setHistory((current) => appendRun(current, record))
    setSelectedRunId(record.id)
  }

  return <main className="shell">
    <header className="topbar">
      <a className="brand" href="#"><span className="brand-mark"><Activity size={18} /></span><span>Checkpoint Transfer Lab<small>SHARD LEDGER / RECOVERY PROOF</small></span></a>
      <div className="top-meta"><span className="live-dot" />模拟集群在线 <span className="divider" /> {history.length ? `已记录 ${history.length} 次运行` : '尚未运行'} <button className="avatar">ML</button></div>
    </header>
    <div className="layout">
      <aside className="rail">
        <div className="rail-title">工作区</div>
        <nav>
          {[
            ['manifests', '分片清单', FileStack],
            ['diff', '差异定位', ArrowDownUp],
            ['capacity', '容量复算', Layers],
            ['history', '运行记录', History],
          ].map(([id, label, Icon]) => <button key={id as string} className="nav-item" onClick={() => document.getElementById(id as string)?.scrollIntoView({ behavior: 'smooth', block: 'center' })}><Icon size={17} />{label as string}</button>)}
        </nav>
        <div className="rail-bottom">
          <div className="rail-title">检查点</div>
          <div className="task-card">
            <span className={live.recoverable ? 'task-status' : 'task-status task-status-bad'}>{live.recoverable ? 'RECOVERABLE' : 'BLOCKED'}</span>
            <b>{sourceManifest.checkpoint}</b>
            <small>step 48,200 · AdamW</small>
            <small>声明 {formatBytes(sourceManifest.declaredTotalBytes)}</small>
          </div>
          <button className="rail-link" onClick={() => { setScenarioId('order'); setNodes(6); setMode('partitioned'); setSelectedRunId(null) }}><RotateCcw size={14} />重置参数选择（历史保留）</button>
        </div>
      </aside>
      <section className="work-area">
        <div className="page-head">
          <div>
            <div className="crumb">TRAINING / CHECKPOINT MIGRATION / RUN-0248</div>
            <h1>可校验分片清单</h1>
            <p>逐项记录来源节点、张量摘要、优化器摘要、训练步与字节数，并在迁移前后比对。</p>
          </div>
          <button className="primary" onClick={runVerification}><Play size={15} fill="currentColor" />运行并记录</button>
        </div>

        <div className="metrics">
          <div className="metric"><span>检查点声明总量</span><b>{sourceManifest.declaredTotalBytes}<i> GB</i></b><small>6 个分片 · 张量 + 优化器</small></div>
          <div className="metric"><span>源 / 目标清单合计</span><b className={targetValidation.totalMatches ? 'metric-ok' : 'metric-bad'}>{sourceValidation.actualTotalBytes} / {targetValidation.actualTotalBytes}<i> GB</i></b><small>{targetValidation.totalMatches ? '均等于声明值' : '目标合计偏离声明值'}</small></div>
          <div className="metric"><span>已确认可恢复分片</span><b>{live.confirmedShards.length}<i> / {sourceManifest.expectedShardIds.length}</i></b><small>逐项摘要一致才计入</small></div>
          <div className="metric"><span>恢复结论</span><b className={live.recoverable ? 'metric-ok metric-word' : 'metric-bad metric-word'}>{live.recoverable ? '可恢复' : '不可恢复'}</b><small>{live.failedStage ? `失败阶段：${live.failedStage}` : live.comparison.orderOnly ? '顺序不同 · 内容一致' : '逐项一致'}</small></div>
        </div>

        <div className="control-bar">
          <div className="scenario-picker">
            <span className="control-label">核对清单</span>
            {scenarios.map((item) => <button key={item.id} className={item.id === scenarioId ? 'chip selected' : 'chip'} onClick={() => setScenarioId(item.id)}>{item.label}</button>)}
          </div>
          <div className="control-right">
            <label className="toggle-row">参数分片<input type="checkbox" checked={mode === 'partitioned'} onChange={(event) => setMode(event.target.checked ? 'partitioned' : 'replicated')} /><span className="switch" /></label>
            <div className="stepper"><span>工作节点</span><button aria-label="减少节点" onClick={() => setNodes((value) => Math.max(2, value - 1))}>−</button><b>{nodes}</b><button aria-label="增加节点" onClick={() => setNodes((value) => Math.min(8, value + 1))}>+</button></div>
            {paramsDirty && <span className="dirty-flag"><TriangleAlert size={12} />参数已修改，待重新运行</span>}
          </div>
        </div>
        <div className="scenario-hint"><CircleAlert size={14} />{scenario.hint}</div>

        <article id="manifests" className="panel">
          <div className="panel-head">
            <div><h2>分片清单逐项校验</h2><p>源清单保留原始来源；目标清单按编号逐项核对，重复编号不会被静默覆盖。</p></div>
            <span className="tag">DECLARED {sourceManifest.declaredTotalBytes} GB</span>
          </div>
          <div className="manifest-grid">
            <div className="manifest-block">
              <div className="block-title"><span className="block-dot source" />源清单 <small>{sourceTopologyVersion}</small><code>{live.sourceManifestDigest}</code></div>
              <ManifestTable manifest={sourceManifest} validation={sourceValidation} />
            </div>
            <div className="manifest-block">
              <div className="block-title"><span className="block-dot target" />目标清单 <small>{targetTopologyVersion}</small><code>{live.targetManifestDigest}</code></div>
              <ManifestTable manifest={target} validation={targetValidation} />
            </div>
          </div>
          {(sourceValidation.issues.length > 0 || targetValidation.issues.length > 0) && <div className="issue-list">
            {sourceValidation.issues.map((issue, index) => <div key={`s-${index}`} className="issue-item"><TriangleAlert size={13} /><b>源</b>{issue}</div>)}
            {targetValidation.issues.map((issue, index) => <div key={`t-${index}`} className="issue-item"><TriangleAlert size={13} /><b>目标</b>{issue}</div>)}
          </div>}
        </article>

        <article id="diff" className="panel">
          <div className="panel-head">
            <div><h2>差异定位</h2><p>每处差异标记所在分片、字段以及源 / 目标各自的原始来源。</p></div>
            <span className={comparison.differences.length ? 'tag tag-red' : 'tag'}>{comparison.differences.length ? `${comparison.differences.length} 处差异` : '无差异'}</span>
          </div>
          {comparison.differences.length === 0
            ? <div className="empty-diff"><Check size={16} />分片顺序不同但逐项内容一致，未发现字段差异。</div>
            : <div className="table-wrap"><table>
                <thead><tr><th>Shard</th><th>字段</th><th>源清单值 / 来源</th><th>目标清单值 / 来源</th><th>比对</th></tr></thead>
                <tbody>{comparison.differences.map((diff, index) => <tr key={`${diff.shardId}-${diff.field}-${index}`}>
                  <td className="mono strong">{diff.shardId}</td>
                  <td>{fieldLabels[diff.field] ?? diff.field}</td>
                  <td><span className="mono">{diff.sourceValue ?? '∅'}</span><small className="origin">{diff.sourceOrigin}</small></td>
                  <td><span className={diff.targetValue === null ? 'mono missing' : 'mono'}>{diff.targetValue ?? '∅'}</span><small className="origin">{diff.targetOrigin}</small></td>
                  <td><span className="status-bad">{diff.field === 'presence' ? '重复 / 缺失' : '冲突'}</span></td>
                </tr>)}</tbody>
              </table></div>}
          <div className="diff-summary">
            <span className={comparison.equivalent ? 'ok-text' : 'bad-text'}>
              <b>{comparison.equivalent ? '清单等价' : '清单不等价'}</b>
              {comparison.orderOnly ? ' · 顺序不同但内容一致' : ''}
            </span>
            <span>{comparison.onlyInSource.length ? `仅源清单有：${comparison.onlyInSource.join('、')}` : '分片集合一致'}</span>
            <span>{comparison.duplicateIds.length ? `重复编号：${comparison.duplicateIds.join('、')}（已保留两条记录）` : '无重复编号'}</span>
          </div>
        </article>

        <div className="content-grid">
          <article id="capacity" className="panel">
            <div className="panel-head">
              <div><h2>目标容量复算</h2><p>按当前参数把目标清单逐项装入节点，超出即判容量失败。</p></div>
              <span className={live.capacity.ok ? 'tag' : 'tag tag-red'}>{live.capacity.ok ? 'CAPACITY OK' : 'OVER CAPACITY'}</span>
            </div>
            <div className="node-grid">
              {live.capacity.slots.map((slot) => <div className={slot.overCapacity ? 'node over' : 'node'} key={slot.nodeId}>
                <div className="node-head"><span><i className="node-dot" />{slot.nodeId}</span><small>{slot.usedBytes}/{slot.capacityBytes} GB</small></div>
                <div className="capacity"><span style={{ width: `${Math.min(100, slot.usedBytes / slot.capacityBytes * 100)}%` }} /></div>
                <div className="shard-list">{slot.shardIds.length ? slot.shardIds.join(' · ') : <span className="empty-node">空闲节点</span>}</div>
              </div>)}
            </div>
            <div className="capacity-foot">
              <span>节点数 {nodes}</span><span>模式 {mode === 'partitioned' ? '参数分片' : '整份复制'}</span>
              <span className={live.capacity.ok ? 'ok-text' : 'bad-text'}>{live.capacity.ok ? '容量满足' : `超限节点：${live.capacity.overCapacityNodes.join('、')}`}</span>
            </div>
          </article>

          <article className="panel state-panel">
            <div className="panel-head">
              <div><h2>状态摘要与恢复结论</h2><p>总量、重复、配对状态任一不满足都不得标为可恢复。</p></div>
              {live.recoverable ? <ShieldCheck size={19} className="shield-ok" /> : <ShieldX size={19} className="shield-bad" />}
            </div>
            <ul className="check-list">
              <li className={sourceValidation.totalMatches && targetValidation.totalMatches ? 'pass' : 'fail'}>{sourceValidation.totalMatches && targetValidation.totalMatches ? <Check size={14} /> : <ShieldX size={14} />}<span>清单总量等于声明值 {sourceManifest.declaredTotalBytes} GB</span><b>{sourceValidation.actualTotalBytes} / {targetValidation.actualTotalBytes}</b></li>
              <li className={sourceValidation.duplicateIds.length === 0 && targetValidation.duplicateIds.length === 0 ? 'pass' : 'fail'}>{sourceValidation.duplicateIds.length === 0 && targetValidation.duplicateIds.length === 0 ? <Check size={14} /> : <ShieldX size={14} />}<span>无重复分片编号</span><b>{[...new Set([...sourceValidation.duplicateIds, ...targetValidation.duplicateIds])].join('、') || '无'}</b></li>
              <li className={sourceValidation.missingIds.length === 0 && targetValidation.missingIds.length === 0 ? 'pass' : 'fail'}>{sourceValidation.missingIds.length === 0 && targetValidation.missingIds.length === 0 ? <Check size={14} /> : <ShieldX size={14} />}<span>声明分片全部出现</span><b>{[...new Set([...sourceValidation.missingIds, ...targetValidation.missingIds])].join('、') || '齐全'}</b></li>
              <li className={sourceValidation.incompleteIds.length === 0 && targetValidation.incompleteIds.length === 0 ? 'pass' : 'fail'}>{sourceValidation.incompleteIds.length === 0 && targetValidation.incompleteIds.length === 0 ? <Check size={14} /> : <ShieldX size={14} />}<span>张量 / 优化器 / 训练步配对齐全</span><b>{[...new Set([...sourceValidation.incompleteIds, ...targetValidation.incompleteIds])].join('、') || '齐全'}</b></li>
              <li className={comparison.equivalent ? 'pass' : 'fail'}>{comparison.equivalent ? <Check size={14} /> : <ShieldX size={14} />}<span>源 / 目标逐项摘要一致</span><b>{comparison.equivalent ? '一致' : `${comparison.differences.length} 处差异`}</b></li>
              <li className={live.capacity.ok ? 'pass' : 'fail'}>{live.capacity.ok ? <Check size={14} /> : <ShieldX size={14} />}<span>目标拓扑容量可容纳全部字节</span><b>{live.capacity.ok ? '满足' : '超限'}</b></li>
            </ul>
            <div className={live.recoverable ? 'verdict verdict-ok' : 'verdict verdict-bad'}>
              {live.recoverable ? <Check size={15} /> : <ShieldX size={15} />}
              <span>{live.recoverable ? `可恢复 · 已确认 ${live.confirmedShards.length} 个分片` : `不可恢复 · 停在「${live.failedStage ?? '清单校验'}」`}</span>
            </div>
            <div className="state-counts">
              <span>源完整项 {sourceValidation.stateSummary.complete} / {sourceValidation.stateSummary.totalEntries}</span>
              <span>目标完整项 {targetValidation.stateSummary.complete} / {targetValidation.stateSummary.totalEntries}</span>
              <span>重复项 {targetValidation.stateSummary.duplicates} · 唯一编号 {targetValidation.stateSummary.uniqueShards}</span>
            </div>
          </article>
        </div>

        <article id="history" className="panel history-panel">
          <div className="panel-head">
            <div><h2>运行记录</h2><p>每次运行追加一条，记录参数、拓扑版本、输入摘要、已确认分片与失败阶段；历史不被新结果覆盖。</p></div>
            <span className="tag">{history.length} 条记录</span>
          </div>
          {history.length === 0
            ? <div className="empty-diff"><History size={16} />尚未记录运行。调整参数后点击「运行并记录」。</div>
            : <>
                <div className="table-wrap"><table>
                  <thead><tr><th>Run</th><th>时间</th><th>节点 / 模式</th><th>源 → 目标拓扑</th><th>输入摘要（源 / 目标）</th><th>已确认分片</th><th>失败阶段</th><th>结论</th></tr></thead>
                  <tbody>{history.map((record) => <tr key={record.id} className={record.id === selectedRunId ? 'row-selected' : ''} onClick={() => setSelectedRunId(record.id)}>
                    <td className="mono strong">{record.id}</td>
                    <td className="mono muted">{record.createdAt.slice(11, 19)}</td>
                    <td>{record.parameters.nodeCount} · {record.parameters.mode === 'partitioned' ? '分片' : '复制'}</td>
                    <td className="mono">{record.parameters.sourceTopologyVersion} → {record.parameters.targetTopologyVersion}</td>
                    <td className="mono">{record.snapshot.sourceManifestDigest} / {record.snapshot.targetManifestDigest}</td>
                    <td className="mono">{record.snapshot.confirmedShards.join(', ') || '无'}</td>
                    <td>{record.snapshot.failedStage ?? '—'}</td>
                    <td><span className={record.snapshot.recoverable ? 'status-ok' : 'status-bad'}>{record.snapshot.recoverable ? '可恢复' : '不可恢复'}</span></td>
                  </tr>)}</tbody>
                </table></div>
                {selected && <div className="history-detail">
                  <div className="detail-head"><span className="detail-label">选中记录 {selected.id}（只读快照）</span></div>
                  <div className="detail-grid">
                    <div><span className="detail-label">检查点</span><b>{selected.snapshot.sourceCheckpoint} → {selected.snapshot.targetCheckpoint}</b></div>
                    <div><span className="detail-label">记录参数</span><b>{selected.parameters.nodeCount} 节点 · {selected.parameters.mode === 'partitioned' ? '参数分片' : '整份复制'}</b></div>
                    <div><span className="detail-label">源 / 目标拓扑版本</span><b>{selected.parameters.sourceTopologyVersion} → {selected.parameters.targetTopologyVersion}</b></div>
                    <div><span className="detail-label">输入摘要</span><b className="mono">{selected.snapshot.sourceManifestDigest} / {selected.snapshot.targetManifestDigest}</b></div>
                    <div><span className="detail-label">已确认分片</span><b className="mono">{selected.snapshot.confirmedShards.join(', ') || '无'}</b></div>
                    <div><span className="detail-label">失败阶段</span><b>{selected.snapshot.failedStage ?? '无（全部通过）'}</b></div>
                    <div><span className="detail-label">容量</span><b>{selected.snapshot.capacity.ok ? '满足' : `超限 ${selected.snapshot.capacity.overCapacityNodes.join('、')}`}</b></div>
                    <div><span className="detail-label">差异数</span><b>{selected.snapshot.comparison.differenceCount}</b></div>
                  </div>
                  <div className={selected.snapshot.recoverable ? 'verdict verdict-ok' : 'verdict verdict-bad'}>
                    {selected.snapshot.recoverable ? <Check size={15} /> : <ShieldX size={15} />}
                    <span>{selected.snapshot.comparison.conclusion}</span>
                  </div>
                </div>}
              </>}
        </article>

        <article className="panel compare-panel">
          <div className="panel-head"><div><h2>本次核对依据</h2><p>清单摘要由规范化序列化计算，分片顺序不影响摘要。</p></div><span className="tag">MANIFEST DIGEST</span></div>
          <div className="digest-row">
            <code>source {live.sourceManifestDigest}</code>
            <code>target {live.targetManifestDigest}</code>
            <code>declared {sourceManifest.declaredTotalBytes} GB</code>
            <code>confirmed {live.confirmedShards.length}/{sourceManifest.expectedShardIds.length}</code>
          </div>
        </article>

        <footer><span>Deterministic sample manifests · digests are FNV-1a over canonical entries.</span><span>历史记录只追加 · {history.length} 次运行</span></footer>
      </section>
    </div>
  </main>
}
