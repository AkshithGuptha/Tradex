import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  BrainCircuit,
  ChevronDown,
  CircleHelp,
  Clock3,
  Download,
  FlaskConical,
  Gauge,
  Menu,
  Play,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  TrendingUp,
  Wallet,
  X,
} from 'lucide-react'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const DEFAULT_CATALOG = [
  { symbol: 'RELIANCE.NS', name: 'Reliance Industries Ltd', market: 'NSE (India)', currency: 'INR' },
  { symbol: 'TCS.NS', name: 'Tata Consultancy Services', market: 'NSE (India)', currency: 'INR' },
  { symbol: 'INFY.NS', name: 'Infosys Ltd', market: 'NSE (India)', currency: 'INR' },
  { symbol: 'HDFCBANK.NS', name: 'HDFC Bank Ltd', market: 'NSE (India)', currency: 'INR' },
  { symbol: 'SBIN.NS', name: 'State Bank of India', market: 'NSE (India)', currency: 'INR' },
  { symbol: 'AAPL', name: 'Apple Inc.', market: 'US (NASDAQ)', currency: 'USD' },
  { symbol: 'MSFT', name: 'Microsoft Corporation', market: 'US (NASDAQ)', currency: 'USD' },
  { symbol: 'NVDA', name: 'NVIDIA Corporation', market: 'US (NASDAQ)', currency: 'USD' },
  { symbol: 'TSLA', name: 'Tesla, Inc.', market: 'US (NASDAQ)', currency: 'USD' },
]

function readCachedModel(symbol) {
  try { const m = JSON.parse(localStorage.getItem('tradex.model.v1.' + symbol) || 'null'); return m?.symbol === symbol && m.signals && m.test_metrics ? m : null } catch { return null }
}
function cacheModel(model) {
  if (!model?.symbol || !model.signals || !model.test_metrics) return
  try { localStorage.setItem('tradex.model.v1.' + model.symbol, JSON.stringify(model)) } catch {}
}
function formatMoney(value, currency = 'USD') {
  const num = Number(value ?? 0)
  try {
    return new Intl.NumberFormat(currency === 'INR' ? 'en-IN' : 'en-US', {
      style: 'currency',
      currency: currency || 'USD',
      maximumFractionDigits: 2,
    }).format(num)
  } catch {
    return `${currency} ${num.toFixed(2)}`
  }
}

function formatCompactAxis(value, currency = 'USD') {
  const num = Number(value ?? 0)
  const sym = currency === 'INR' ? '₹' : '$'
  if (Math.abs(num) >= 100000) return `${sym}${(num / 1000).toFixed(0)}k`
  if (Math.abs(num) >= 1000) return `${sym}${(num / 1000).toFixed(1)}k`
  return `${sym}${num.toFixed(0)}`
}

function formatPct(value) {
  const n = Number(value ?? 0)
  return `${n > 0 ? '+' : ''}${n.toFixed(2)}%`
}

function formatTimestamp(iso) {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function RecoveryEstimate({bars, mark, entry, asOf, currency}) {
  const [targetPct,setTargetPct] = useState(5)
  const estimate = useMemo(() => {
    const closes = bars.map(b => Number(b.close)).filter(v => Number.isFinite(v) && v > 0)
    const horizon = 180
    const targets = [entry, entry * (1 + targetPct / 100)]
    if (!(mark > 0 && entry > 0) || closes.length < 360) return null
    const paths = closes.length - horizon
    return targets.map(target => {
      if (mark >= target) return {target, reached:true}
      const hits = []
      for (let i=0;i<paths;i++) {
        let hit = Infinity
        for(let d=1;d<=horizon;d++) {
          if(mark * closes[i+d]/closes[i] >= target) {hit=d;break}
        }
        hits.push(hit)
      }
      const probability = days => hits.filter(h=>h<=days).length / paths
      const sorted = hits.slice().sort((a,b)=>a-b)
      const median = sorted[Math.ceil(paths/2)-1]
      return {target, reached:false, probabilities:[30,90,180].map(probability), median, paths}
    })
  },[bars,mark,entry,targetPct])
  function dateAfter(days) {
    const date = new Date(asOf + 'T12:00:00Z')
    if (!Number.isFinite(date.getTime()) || !Number.isFinite(days)) return 'No reliable date available'
    while(days>0) {date.setUTCDate(date.getUTCDate()+1); if(date.getUTCDay()!==0 && date.getUTCDay()!==6) days--}
    return date.toISOString().slice(0,10)
  }
  return <div style={{marginTop:16}}>
    <div className="section-title"><div><span className="section-kicker">HISTORICAL SCENARIOS · NOT A GUARANTEE</span><h2>Investment Recovery Analysis</h2></div></div>
    <label>Profit target <select value={targetPct} onChange={e=>setTargetPct(Number(e.target.value))} style={{background:'#101827',color:'inherit',padding:8}}>{[5,10,20].map(p=><option key={p} value={p}>{p}%</option>)}</select></label>
    <div className="signal-grid" style={{marginTop:12}}>
      {estimate ? estimate.map((e,i)=><div className="signal-box" key={i}>
        <span>{i===0?'BREAK-EVEN':'PROFIT TARGET'} · {formatMoney(e.target,currency)}</span>
        <small>Additional growth needed: {Math.max(0,(e.target/mark-1)*100).toFixed(2)}%</small>
        <strong>{e.reached?'Already reached':dateAfter(e.median)}</strong>
        {!e.reached && <><small>Historical target-hit frequency:</small>{[30,90,180].map((d,j)=><small key={d}>{d} trading sessions: {(e.probabilities[j]*100).toFixed(1)}%</small>)}<small>{Number.isFinite(e.median)?'Median first-hit time across all historical scenarios.':'Fewer than half of historical scenarios reached the target within 180 sessions.'}</small><small>{e.paths} overlapping historical windows; not independent trials.</small></>}
      </div>) : <div className="signal-box">No reliable estimate available. More historical data is required.</div>}
    </div>
    <small>As of {asOf}. Dates approximate weekdays, excluding weekends but not exchange holidays. Historical frequencies are not calibrated future probabilities. Adjusted prices may differ from broker prices. A loss is not a reason to automatically HOLD; the RL policy remains separate.</small>
  </div>
}

function MetricCard({ label, value, delta, icon: Icon, tone = 'blue', note }) {
  const isNeg = typeof delta === 'number' ? delta < 0 : String(delta || '').startsWith('-')
  const deltaText =
    typeof delta === 'number' ? formatPct(delta) : delta ? String(delta) : null

  return (
    <article className="metric card">
      <div className="metric-top">
        <span>{label}</span>
        <span className={`metric-icon ${tone}`}>
          <Icon size={17} />
        </span>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-bottom">
        {deltaText && (
          <span className={isNeg ? 'negative' : 'positive'}>
            {isNeg ? <ArrowDownRight size={14} /> : <ArrowUpRight size={14} />}
            {deltaText}
          </span>
        )}
        <span>{note}</span>
      </div>
    </article>
  )
}

function PortfolioTooltip({ active, payload, label, currency }) {
  if (!active || !payload?.length) return null
  const eq = payload.find((p) => p.dataKey === 'equity')
  const bm = payload.find((p) => p.dataKey === 'benchmark')
  return (
    <div className="chart-tooltip">
      <span>{label}</span>
      {eq && (
        <strong>
          RL Agent: {formatMoney(eq.value, currency)}
        </strong>
      )}
      {bm && (
        <span>
          Buy & Hold: {formatMoney(bm.value, currency)}
        </span>
      )}
    </div>
  )
}

export default function App() {
  const [positions, setPositions] = useState(() => {
    try { return JSON.parse(localStorage.getItem('tradex.positions.v1') || '{}') || {} } catch { return {} }
  })
  useEffect(() => {
    try { localStorage.setItem('tradex.positions.v1', JSON.stringify(positions)) } catch {}
  }, [positions])
  const [stocks, setStocks] = useState(DEFAULT_CATALOG)
  const [savedModels, setSavedModels] = useState([])
  const [selectedSymbol, setSelectedSymbol] = useState('RELIANCE.NS')
  const [customInput, setCustomInput] = useState('')
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')

  const [marketData, setMarketData] = useState(null)
  const [marketLoading, setMarketLoading] = useState(false)
  const [marketError, setMarketError] = useState('')
  const [priceRange, setPriceRange] = useState('1Y')

  const [modelResult, setModelResult] = useState(null)
  const [trainingJob, setTrainingJob] = useState(null)
  const [startingTrain, setStartingTrain] = useState(false)
  const [trainingError, setTrainingError] = useState('')

  const [episodes, setEpisodes] = useState(180)
  const [costBps, setCostBps] = useState(10)
  const [initialCash, setInitialCash] = useState(100000)
  const [forceRefreshOnTrain, setForceRefreshOnTrain] = useState(false)

  const [apiState, setApiState] = useState('connecting')
  const [tab, setTab] = useState('Overview')
  const [mobileMenu, setMobileMenu] = useState(false)
  const [toast, setToast] = useState('')

  const dropdownRef = useRef(null)
  const marketAbortRef = useRef(null)
  const pollTimerRef = useRef(null)
  const toastTimerRef = useRef(null)

  const notify = useCallback((msg) => {
    setToast(msg)
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    toastTimerRef.current = window.setTimeout(() => setToast(''), 4000)
  }, [])

  const apiFetch = useCallback(async (path, options = {}) => {
    const res = await fetch(`${API}${path}`, options)
    let body = null
    try {
      body = await res.json()
    } catch {
      body = null
    }
    if (!res.ok) {
      throw new Error(body?.detail || body?.message || `HTTP ${res.status}`)
    }
    return body
  }, [])

  const loadCatalog = useCallback(async () => {
    try {
      const data = await apiFetch('/api/stocks')
      if (Array.isArray(data.stocks) && data.stocks.length) {
        setStocks(data.stocks)
      }
      if (Array.isArray(data.saved_models)) {
        setSavedModels(data.saved_models)
      }
    } catch {
    }
  }, [apiFetch])

  const loadMarket = useCallback(
    async (symbol, refresh = false) => {
      if (marketAbortRef.current) {
        marketAbortRef.current.abort()
      }
      const controller = new AbortController()
      marketAbortRef.current = controller

      setMarketLoading(true)
      setMarketError('')
      setTrainingError('')

      try {
        const data = await apiFetch(
          `/api/market/${encodeURIComponent(symbol)}?refresh=${refresh ? 'true' : 'false'}`,
          { signal: controller.signal },
        )
        setMarketData(data)
        setApiState('online')
        if (data.saved_model) {
          cacheModel(data.saved_model)
          setModelResult(data.saved_model)
        } else {
          const cached = readCachedModel(symbol)
          setModelResult(cached ? {...cached, model_status:'browser cached', retrain_recommended:cached.data_as_of < data.as_of} : null)
        }
        if (refresh) {
          notify(`Fetched latest Yahoo Finance bars for ${data.symbol}`)
        }
      } catch (err) {
        if (err.name === 'AbortError') return
        setMarketData(null)
        setModelResult(null)
        setMarketError(err.message || `Failed to load market data for ${symbol}`)
      } finally {
        if (marketAbortRef.current === controller) {
          setMarketLoading(false)
        }
      }
    },
    [apiFetch, notify],
  )

  useEffect(() => {
    apiFetch('/api/health')
      .then(() => setApiState('online'))
      .catch(() => setApiState('offline'))
    loadCatalog()
    loadMarket('RELIANCE.NS', false)

    return () => {
      if (marketAbortRef.current) marketAbortRef.current.abort()
      if (pollTimerRef.current) window.clearInterval(pollTimerRef.current)
      if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    }
  }, [apiFetch, loadCatalog, loadMarket])

  useEffect(() => {
    function handleOutside(e) {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target)) {
        setDropdownOpen(false)
      }
    }
    function handleEsc(e) {
      if (e.key === 'Escape') setDropdownOpen(false)
    }
    document.addEventListener('mousedown', handleOutside)
    document.addEventListener('keydown', handleEsc)
    return () => {
      document.removeEventListener('mousedown', handleOutside)
      document.removeEventListener('keydown', handleEsc)
    }
  }, [])

  const selectStock = useCallback(
    (sym, metaCurrency) => {
      const cleaned = sym.trim().toUpperCase()
      if (!cleaned) return
      setDropdownOpen(false)
      setSearchQuery('')
      setSelectedSymbol(cleaned)
      const isIndian = metaCurrency === 'INR' || cleaned.endsWith('.NS') || cleaned.endsWith('.BO')
      setInitialCash(isIndian ? 100000 : 10000)
      loadMarket(cleaned, false)
    },
    [loadMarket],
  )

  const handleCustomSubmit = (e) => {
    e.preventDefault()
    if (!customInput.trim()) return
    const sym = customInput.trim().toUpperCase()
    setCustomInput('')
    selectStock(sym)
  }

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      window.clearInterval(pollTimerRef.current)
      pollTimerRef.current = null
    }
  }, [])

  const startTraining = async (overrideRefresh = false) => {
    if (
      startingTrain ||
      (trainingJob && (trainingJob.status === 'queued' || trainingJob.status === 'running'))
    ) {
      return
    }
    setStartingTrain(true)
    setTrainingError('')
    try {
      const payload = {
        symbol: selectedSymbol,
        episodes: Number(episodes),
        transaction_cost_bps: Number(costBps),
        initial_cash: Number(initialCash),
        force_refresh: Boolean(overrideRefresh || forceRefreshOnTrain),
      }
      const started = await apiFetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      setTrainingJob(started)
      setApiState('online')

      stopPolling()
      pollTimerRef.current = window.setInterval(async () => {
        try {
          const job = await apiFetch(`/api/train/${started.job_id}`)
          setTrainingJob(job)
          if (job.status === 'completed') {
            stopPolling()
            if (job.result) {
              cacheModel(job.result)
              setModelResult(job.result)
            }
            loadCatalog()
            notify(`RL model trained & saved for ${job.symbol}`)
          } else if (job.status === 'failed') {
            stopPolling()
            setTrainingError(job.error || 'Training failed')
          } else if (job.status === 'cancelled') {
            stopPolling()
            notify('Training cancelled')
          }
        } catch (err) {
          stopPolling()
          setTrainingJob(prev => prev ? {...prev,status:'failed'} : null)
          setTrainingError(err.message || 'Lost connection while polling training status; retry training')
        }
      }, 450)
    } catch (err) {
      setTrainingError(err.message || 'Could not start RL training')
    } finally {
      setStartingTrain(false)
    }
  }

  const cancelTraining = async () => {
    if (!trainingJob?.job_id) return
    try {
      const updated = await apiFetch(`/api/train/${trainingJob.job_id}/cancel`, {
        method: 'POST',
      })
      setTrainingJob(updated)
    } catch (err) {
      setTrainingError(err.message || 'Could not cancel job')
    }
  }

  const isTraining =
    startingTrain ||
    trainingJob?.status === 'queued' ||
    trainingJob?.status === 'running'

  const activeMeta = useMemo(() => {
    if (marketData) {
      return {
        symbol: marketData.symbol,
        name: marketData.name,
        market: marketData.market,
        currency: marketData.currency,
      }
    }
    const found = stocks.find((s) => s.symbol === selectedSymbol)
    if (found) return found
    const isIn = selectedSymbol.endsWith('.NS') || selectedSymbol.endsWith('.BO')
    return {
      symbol: selectedSymbol,
      name: selectedSymbol,
      market: isIn ? 'NSE / BSE' : 'US / Global',
      currency: isIn ? 'INR' : 'USD',
    }
  }, [marketData, stocks, selectedSymbol])

  const filteredStocks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q) return stocks
    return stocks.filter(
      (s) =>
        s.symbol.toLowerCase().includes(q) ||
        s.name.toLowerCase().includes(q) ||
        s.market.toLowerCase().includes(q),
    )
  }, [stocks, searchQuery])

  const nseStocks = useMemo(
    () => filteredStocks.filter((s) => s.symbol.endsWith('.NS') || s.symbol.endsWith('.BO')),
    [filteredStocks],
  )
  const usStocks = useMemo(
    () => filteredStocks.filter((s) => !s.symbol.endsWith('.NS') && !s.symbol.endsWith('.BO')),
    [filteredStocks],
  )

  const visiblePriceBars = useMemo(() => {
    const bars = marketData?.bars || []
    if (!bars.length) return []
    if (priceRange === '6M') return bars.slice(-126)
    if (priceRange === '1Y') return bars.slice(-252)
    return bars
  }, [marketData, priceRange])

  const currency = activeMeta.currency || 'USD'
  const activeModel =
    modelResult && modelResult.symbol === selectedSymbol ? modelResult : null
  const testMetrics = activeModel?.test_metrics || null
  const primarySignal = activeModel?.signals?.primary_signal || null
  const position = positions[selectedSymbol] || { invested: '', price: '', quantity: '' }
  const updatePosition = (patch) => setPositions(prev => ({ ...prev, [selectedSymbol]: { ...position, ...patch } }))
  const positionSignal = position.invested === 'yes' ? activeModel?.signals?.signal_if_long : position.invested === 'no' ? activeModel?.signals?.signal_if_flat : null
  const positionCost = Number(position.price) * Number(position.quantity)
  const validPosition = position.invested === 'yes' && Number(position.price) > 0 && Number(position.quantity) > 0 && Number.isFinite(positionCost)
  const positionMark = marketData?.symbol === selectedSymbol && Number(marketData.latest_close) > 0 ? Number(marketData.latest_close) : null
  const trades = activeModel?.trades || []
  const equityCurve = activeModel?.equity_curve || []

  const exportTrades = () => {
    if (!trades.length) {
      notify('No executed test-period trades available to export')
      return
    }
    const header = 'date,type,price,units,cost,pnl,return_pct'
    const rows = trades.map((t) =>
      [t.date, t.type, t.price, t.units, t.cost, t.pnl, t.return_pct].join(','),
    )
    const blob = new Blob([[header, ...rows].join('\n')], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `tradex-${selectedSymbol}-trades.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  const navItems = [
    { id: 'Overview', icon: Gauge },
    { id: 'Training & RL Lab', icon: FlaskConical },
    { id: 'Trade History', icon: Clock3 },
    { id: 'Risk Analysis', icon: ShieldAlert },
  ]

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileMenu ? 'mobile-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark">
            <Activity size={21} />
          </div>
          <span>
            trade<span className="brand-accent">x</span>
            <small>QUANT LAB</small>
          </span>
          <button
            className="close-menu"
            aria-label="Close navigation"
            onClick={() => setMobileMenu(false)}
          >
            <X size={18} />
          </button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          {navItems.map(({ id, icon: Icon }) => (
            <button
              key={id}
              className={`nav-item ${tab === id ? 'active' : ''}`}
              onClick={() => {
                setTab(id)
                setMobileMenu(false)
              }}
            >
              <Icon size={17} />
              <span>{id}</span>
              {id === 'Training & RL Lab' && isTraining && <span className="nav-dot" />}
            </button>
          ))}
        </nav>

        <div className="side-section">
          <div className="workspace-label">ACTIVE RL AGENT</div>
          <div className="strategy-card">
            <span className="strategy-icon">
              <BrainCircuit size={17} />
            </span>
            <div>
              <strong>{selectedSymbol}</strong>
              <small>
                {isTraining
                  ? 'Training Q-Learning...'
                  : activeModel
                  ? `${activeModel.model_status === 'loaded' ? 'Loaded' : 'Trained'} · ${activeModel.episodes} ep`
                  : 'Tabular Q-Learning'}
              </small>
            </div>
            <span
              className={`status-dot ${
                isTraining ? 'amber' : activeModel ? 'green' : ''
              }`}
            />
          </div>
        </div>

        {savedModels.length > 0 && (
          <div className="side-section">
            <div className="workspace-label">SAVED MODELS ({savedModels.length})</div>
            <div className="saved-list">
              {savedModels.map((m) => (
                <button
                  key={m.symbol}
                  className={`saved-pill ${m.symbol === selectedSymbol ? 'active' : ''}`}
                  onClick={() => {
                    selectStock(m.symbol, m.currency)
                    setMobileMenu(false)
                  }}
                >
                  <span>{m.symbol}</span>
                  <small className={Number(m.test_return) >= 0 ? 'positive' : 'negative'}>
                    {formatPct(m.test_return)}
                  </small>
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="sidebar-bottom">
          <div className="help-card">
            <CircleHelp size={18} />
            <div>
              <strong>RL Research Mode</strong>
              <small>70/15/15 chronological split. No live brokerage execution.</small>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="menu-toggle"
              aria-label="Open navigation"
              onClick={() => setMobileMenu(true)}
            >
              <Menu size={20} />
            </button>
            <span className="breadcrumb">
              Workspace <span>/</span> <b>{tab}</b>
            </span>
          </div>

          <div className="topbar-center">
            <div className="stock-picker" ref={dropdownRef}>
              <button
                type="button"
                className="picker-trigger"
                aria-expanded={dropdownOpen}
                aria-label="Select stock"
                onClick={() => setDropdownOpen((o) => !o)}
              >
                <span className="picker-trigger-left">
                  <strong>{activeMeta.symbol}</strong>
                  <span>{activeMeta.name}</span>
                </span>
                <ChevronDown size={15} />
              </button>

              {dropdownOpen && (
                <div className="picker-menu" role="listbox" aria-label="Stock list">
                  <div className="picker-search">
                    <Search size={14} />
                    <input
                      autoFocus
                      placeholder="Search NSE or US ticker..."
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                    />
                  </div>
                  <div className="picker-list">
                    {nseStocks.length > 0 && (
                      <>
                        <div className="picker-group">INDIAN NSE</div>
                        {nseStocks.map((s) => (
                          <button
                            key={s.symbol}
                            type="button"
                            className={`picker-option ${s.symbol === selectedSymbol ? 'selected' : ''}`}
                            onClick={() => selectStock(s.symbol, s.currency)}
                          >
                            <div>
                              <span className="sym">{s.symbol}</span>
                              <span className="sub">{s.name}</span>
                            </div>
                            <span className="picker-badges">
                              {s.has_saved_model && <span className="trained-badge">SAVED</span>}
                              <span className="market-badge">INR</span>
                            </span>
                          </button>
                        ))}
                      </>
                    )}
                    {usStocks.length > 0 && (
                      <>
                        <div className="picker-group">US STOCKS</div>
                        {usStocks.map((s) => (
                          <button
                            key={s.symbol}
                            type="button"
                            className={`picker-option ${s.symbol === selectedSymbol ? 'selected' : ''}`}
                            onClick={() => selectStock(s.symbol, s.currency)}
                          >
                            <div>
                              <span className="sym">{s.symbol}</span>
                              <span className="sub">{s.name}</span>
                            </div>
                            <span className="picker-badges">
                              {s.has_saved_model && <span className="trained-badge">SAVED</span>}
                              <span className="market-badge">USD</span>
                            </span>
                          </button>
                        ))}
                      </>
                    )}
                    {nseStocks.length === 0 && usStocks.length === 0 && (
                      <div className="empty-state" style={{ minHeight: 80 }}>
                        <span>No preset match. Use the custom ticker box to load any symbol.</span>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>

            <form className="custom-ticker-form" onSubmit={handleCustomSubmit}>
              <input
                className="custom-ticker-input"
                aria-label="Custom stock ticker"
                placeholder="Ticker e.g. WIPRO.NS"
                value={customInput}
                onChange={(e) => setCustomInput(e.target.value.toUpperCase())}
              />
              <button
                type="submit"
                className="secondary-button small"
                disabled={!customInput.trim() || marketLoading}
              >
                Load
              </button>
            </form>
          </div>

          <div className="topbar-right">
            <span className={`api-pill ${apiState}`}>
              <span className="status-dot" />
              {apiState === 'online'
                ? 'API connected'
                : apiState === 'offline'
                ? 'API offline'
                : 'Connecting'}
            </span>
            <button
              className="icon-button"
              title="Refresh Yahoo Finance data"
              aria-label="Refresh Yahoo Finance data"
              disabled={marketLoading}
              onClick={() => loadMarket(selectedSymbol, true)}
            >
              <RefreshCw size={16} className={marketLoading ? 'spin' : ''} />
            </button>
          </div>
        </header>

        <div className="content">
          <section className="page-heading">
            <div>
              <div className="eyebrow">
                <Sparkles size={13} /> REINFORCEMENT LEARNING · {activeMeta.market} · {currency}
              </div>
              <h1>
                {activeMeta.name} ({activeMeta.symbol})
              </h1>
              <p>
                {tab === 'Overview'
                  ? 'Genuine historical OHLCV market intelligence and out-of-sample Q-learning evaluation.'
                  : tab === 'Training & RL Lab'
                  ? 'Configure hyperparameters, run chronological 70/15/15 RL training, and inspect validation tuning.'
                  : tab === 'Trade History'
                  ? 'Simulated BUY and SELL executions from the held-out 15% test dataset.'
                  : 'Out-of-sample drawdown, benchmark alpha, transaction costs, and risk metrics.'}
              </p>
              {marketData && (
                <div className="meta-strip">
                  <span>Source: {marketData.source}</span>
                  <span>Latest bar: {marketData.as_of}</span>
                  <span>Updated: {formatTimestamp(marketData.fetched_at)}</span>
                  <span>{marketData.from_cache ? 'Cache hit' : 'Fresh download'}</span>
                  {activeModel && (
                    <span>
                      Model: {activeModel.model_status === 'browser cached' ? 'Browser cached' : activeModel.model_status === 'loaded' ? 'Loaded from disk' : 'Trained'} (
                      {activeModel.execution_time_sec}s)
                    </span>
                  )}
                </div>
              )}
            </div>

            <div className="heading-actions">
              {primarySignal && (
                <span className={`signal-chip ${primarySignal.toLowerCase()}`}>
                  RL SIGNAL: {primarySignal}
                </span>
              )}
              {isTraining ? (
                <button className="danger-button" onClick={cancelTraining}>
                  <Square size={14} fill="currentColor" /> Cancel training
                </button>
              ) : (
                <button
                  className="primary-button"
                  disabled={marketLoading || Boolean(marketError)}
                  onClick={() => startTraining(false)}
                >
                  <Play size={15} fill="currentColor" />
                  {activeModel ? 'Retrain RL Model' : 'Train RL Model'}
                </button>
              )}
            </div>
          </section>

          {tab === 'Overview' && (
            <>
          <section className="card" style={{ padding: 18, marginBottom: 16 }}>
            <div className="section-title"><div><span className="section-kicker">LATEST COMPLETED DAILY BAR · RL POLICY</span><h2>BUY / HOLD / SELL Signals</h2></div></div>
            <p>{activeModel?.signals ? `Model data as of ${activeModel.data_as_of}${activeModel.retrain_recommended ? ' · STALE — retrain for current signals' : ''} · simulated policy, not a live trade instruction` : isTraining ? 'Training in progress — signals will appear when evaluation completes.' : 'No trained policy for this stock. Select Train RL Model to generate signals.'}</p>
            <div className="signal-grid">
              {[['If holding cash', activeModel?.signals?.signal_if_flat], ['If invested', activeModel?.signals?.signal_if_long]].map(([label, signal]) => (
                <div className="signal-box" key={label}><span>{label}</span><strong className={`side-pill ${signal?.toLowerCase() || ''}`}>{signal || 'Not available'}</strong></div>
              ))}
            </div>
          </section>

          <section className="card" style={{ padding: 18, marginBottom: 16 }}>
            <div className="section-title"><div><span className="section-kicker">PERSONAL PORTFOLIO · MANUAL ENTRY</span><h2>My Position — {selectedSymbol}</h2></div></div>
            <p>Do you currently own this stock?</p>
            <div style={{display:'flex', flexWrap:'wrap', gap:12, margin:'12px 0'}}>
              <label><input type="radio" name="ownership" checked={position.invested === 'no'} onChange={() => updatePosition({invested:'no'})}/> No, I hold cash</label>
              <label><input type="radio" name="ownership" checked={position.invested === 'yes'} onChange={() => updatePosition({invested:'yes'})}/> Yes, I own shares</label>
            </div>
            {position.invested === 'yes' && <div className="signal-grid">
              <label className="signal-box">Average purchase price ({currency})<input style={{width:'100%', padding:8, color:'inherit', background:'#101827', border:'1px solid #39465c', borderRadius:6}} type="number" min="0" step="any" value={position.price} onChange={e => updatePosition({price:e.target.value})}/></label>
              <label className="signal-box">Quantity of shares<input style={{width:'100%', padding:8, color:'inherit', background:'#101827', border:'1px solid #39465c', borderRadius:6}} type="number" min="0" step="any" value={position.quantity} onChange={e => updatePosition({quantity:e.target.value})}/></label>
              <div className="signal-box"><span>Invested amount</span><strong>{validPosition ? formatMoney(positionCost,currency) : '—'}</strong></div>
              <div className="signal-box"><span>Estimated unrealized P&L (adjusted daily close)</span><strong>{validPosition && positionMark !== null ? formatMoney(positionMark * Number(position.quantity) - positionCost,currency) + ' (' + formatPct((positionMark / Number(position.price)-1)*100) + ')' : '—'}</strong></div>
            </div>}
            <div className="signal-box" style={{marginTop:12}}><span>YOUR POSITION-SPECIFIC RL SIGNAL</span><strong className={`side-pill ${positionSignal?.toLowerCase() || ''}`}>{positionSignal || 'Not available'}</strong><small>{!position.invested ? 'Select your ownership status.' : !positionSignal ? 'Train the model to generate a policy.' : `Policy as of ${activeModel.data_as_of}. Purchase price and quantity are used for P&L only, not policy inference.`}</small></div>
            {validPosition && positionMark !== null && <RecoveryEstimate bars={marketData.bars || []} mark={positionMark} entry={Number(position.price)} asOf={marketData.as_of} currency={currency}/>}
            <small>Saved in this browser only. No brokerage connection or live orders. Estimated P&L excludes fees and may differ from broker values.</small>
            <div style={{marginTop:12}}><strong>My portfolio</strong>{Object.entries(positions).filter(([,p])=>p.invested==='yes').length === 0 ? <p>No holdings recorded.</p> : <div className="saved-list">{Object.entries(positions).filter(([,p])=>p.invested==='yes').map(([symbol,p])=><button key={symbol} className="saved-pill" onClick={()=>selectStock(symbol)}><span>{symbol}</span><small>{p.quantity || '—'} shares @ {p.price || '—'}</small></button>)}</div>}</div>
          </section>

            </>
          )}

          {marketError && (
            <div className="alert-banner error" role="alert">
              <div className="alert-banner-left">
                <AlertTriangle size={18} />
                <span>{marketError}</span>
              </div>
              <button
                className="secondary-button small"
                onClick={() => loadMarket(selectedSymbol, true)}
              >
                Retry
              </button>
            </div>
          )}

          {trainingError && (
            <div className="alert-banner error" role="alert">
              <div className="alert-banner-left">
                <AlertTriangle size={18} />
                <span>Training error: {trainingError}</span>
              </div>
              <button className="secondary-button small" onClick={() => setTrainingError('')}>
                Dismiss
              </button>
            </div>
          )}

          {activeModel?.retrain_recommended && !isTraining && (
            <div className="alert-banner info">
              <div className="alert-banner-left">
                <Sparkles size={16} />
                <span>
                  Newer Yahoo Finance data is available ({marketData?.as_of} vs saved model{' '}
                  {activeModel.data_as_of}).
                </span>
              </div>
              <button className="primary-button small" onClick={() => startTraining(true)}>
                Retrain on latest data
              </button>
            </div>
          )}

          {isTraining && (
            <div className="progress-card" role="status" aria-live="polite">
              <div className="progress-top">
                <strong>
                  [{trainingJob?.symbol || selectedSymbol}]{' '}
                  {trainingJob?.phase || 'Starting reinforcement learning job...'}
                </strong>
                <div className="progress-meta">
                  <span>
                    Episode {trainingJob?.current_episode || 0}/{trainingJob?.total_episodes || episodes * 4}
                  </span>
                  <span>Reward: {Number(trainingJob?.latest_reward || 0).toFixed(2)}%</span>
                  <span>{Number(trainingJob?.elapsed_sec || 0).toFixed(1)}s</span>
                  <span>{Number(trainingJob?.progress_pct || 0).toFixed(0)}%</span>
                </div>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${Math.min(100, trainingJob?.progress_pct || 2)}%` }}
                />
              </div>
            </div>
          )}

          {tab === 'Training & RL Lab' ? (
            <>
              <section className="lab-grid">
                <div className="card lab-panel">
                  <div className="section-title">
                    <div>
                      <span className="section-kicker">REINFORCEMENT LEARNING CONFIG</span>
                      <h2>Q-Learning Training Controls</h2>
                    </div>
                    <BrainCircuit size={20} />
                  </div>
                  <p className="muted">
                    Trains a risk-adjusted tabular Q-learning agent exclusively on the 70% training
                    slice, selects hyperparameters on the 15% validation slice, and evaluates once on
                    the unseen 15% test slice.
                  </p>

                  <label className="field-label">
                    Episodes per candidate <b>{episodes}</b>
                  </label>
                  <input
                    type="range"
                    min="60"
                    max="400"
                    step="20"
                    value={episodes}
                    onChange={(e) => setEpisodes(Number(e.target.value))}
                    disabled={isTraining}
                  />
                  <div className="range-labels">
                    <span>60 episodes</span>
                    <span>400 episodes</span>
                  </div>

                  <label className="field-label">
                    Transaction cost <b>{costBps} bps</b>
                  </label>
                  <input
                    type="range"
                    min="0"
                    max="50"
                    step="1"
                    value={costBps}
                    onChange={(e) => setCostBps(Number(e.target.value))}
                    disabled={isTraining}
                  />
                  <div className="range-labels">
                    <span>0 bps (0.00%)</span>
                    <span>50 bps (0.50%)</span>
                  </div>

                  <label className="field-label">
                    Initial capital ({currency})
                  </label>
                  <input
                    className="text-input"
                    type="number"
                    min="100"
                    value={initialCash}
                    onChange={(e) => setInitialCash(Number(e.target.value))}
                    disabled={isTraining}
                  />

                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={forceRefreshOnTrain}
                      onChange={(e) => setForceRefreshOnTrain(e.target.checked)}
                      disabled={isTraining}
                    />
                    <span>Bypass cache and re-download Yahoo Finance history before training</span>
                  </label>

                  {isTraining ? (
                    <button className="danger-button wide" onClick={cancelTraining}>
                      <Square size={15} fill="currentColor" /> Cancel Running Job
                    </button>
                  ) : (
                    <button
                      className="primary-button wide"
                      disabled={marketLoading || Boolean(marketError)}
                      onClick={() => startTraining(false)}
                    >
                      <BrainCircuit size={16} />
                      {activeModel ? 'Retrain & Save Model' : 'Train & Save RL Model'}
                    </button>
                  )}

                  <div className="disclaimer">
                    <ShieldCheck size={16} />
                    <span>
                      Pure reinforcement learning (tabular Q-learning). No supervised forecasting
                      models or synthetic fallback data are used.
                    </span>
                  </div>
                </div>

                <div className="card lab-info">
                  <div className="section-title">
                    <div>
                      <span className="section-kicker">TRADING ENVIRONMENT & SPLIT</span>
                      <h2>Chronological Pipeline</h2>
                    </div>
                    <FlaskConical size={20} />
                  </div>
                  <div className="steps">
                    {[
                      [
                        '01',
                        'Causal State Space (270 states)',
                        'Trend regime (SMA 10/30), 5-day momentum quintiles, 14-day RSI zone, 10-day volatility tertiles (fit strictly on training data), and current position (FLAT/LONG).',
                      ],
                      [
                        '02',
                        'Action Space (BUY / HOLD / SELL)',
                        'Actions observed at day t close execute at day t+1 open to prevent look-ahead bias, accounting for transaction costs.',
                      ],
                      [
                        '03',
                        '70% Train / 15% Validation Tuning',
                        activeModel
                          ? `Train: ${activeModel.split_info.train_rows} bars (${activeModel.split_info.train_range}) · Val: ${activeModel.split_info.val_rows} bars (${activeModel.split_info.val_range}).`
                          : '4 RL hyperparameter sets are trained on 70% history and ranked by validation Sharpe ratio.',
                      ],
                      [
                        '04',
                        '15% Unseen Held-Out Test & Save',
                        activeModel
                          ? `Test: ${activeModel.split_info.test_rows} bars (${activeModel.split_info.test_range}). Saved locally for reuse.`
                          : 'Selected Q-table is frozen, evaluated once on the final 15% test window, and persisted to disk.',
                      ],
                    ].map(([num, title, desc]) => (
                      <div className="step" key={num}>
                        <span>{num}</span>
                        <div>
                          <strong>{title}</strong>
                          <p>{desc}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </section>

              <section className="bottom-grid">
                <div className="card chart-card">
                  <div className="chart-heading">
                    <div>
                      <span className="section-kicker">LEARNING CONVERGENCE</span>
                      <h2>Episode Reward Progression</h2>
                      <p>Training cumulative reward (%) across episodes for selected policy</p>
                    </div>
                  </div>
                  {activeModel?.reward_history?.length ? (
                    <div className="chart-wrap">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={activeModel.reward_history}>
                          <CartesianGrid stroke="#202a3c" strokeDasharray="3 4" vertical={false} />
                          <XAxis dataKey="episode" tick={{ fill: '#78869e', fontSize: 10 }} />
                          <YAxis tick={{ fill: '#78869e', fontSize: 10 }} width={48} />
                          <Tooltip
                            contentStyle={{
                              background: '#121d2d',
                              border: '1px solid #34425a',
                              borderRadius: 8,
                            }}
                          />
                          <Legend />
                          <Line
                            type="monotone"
                            dataKey="reward"
                            name="Episode Reward (%)"
                            stroke="#4e6999"
                            dot={false}
                            strokeWidth={1.5}
                            isAnimationActive={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="smoothed"
                            name="Moving Avg (%)"
                            stroke="#54e0b2"
                            dot={false}
                            strokeWidth={2.5}
                            isAnimationActive={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="empty-state">
                      <BrainCircuit size={24} />
                      <strong>No training rewards yet</strong>
                      <span>Train the RL model for {selectedSymbol} to inspect episode convergence.</span>
                    </div>
                  )}
                </div>

                <div className="card table-card">
                  <div className="section-title">
                    <div>
                      <span className="section-kicker">VALIDATION SELECTION (15% SPLIT)</span>
                      <h2>Candidate Tuning Results</h2>
                    </div>
                  </div>
                  {activeModel?.tuning_results?.length ? (
                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th>α</th>
                            <th>γ</th>
                            <th>RISK</th>
                            <th>VAL SHARPE</th>
                            <th>VAL RETURN</th>
                            <th>TRADES</th>
                          </tr>
                        </thead>
                        <tbody>
                          {activeModel.tuning_results.map((c, idx) => {
                            const selected =
                              c.alpha === activeModel.best_hyperparams.alpha &&
                              c.gamma === activeModel.best_hyperparams.gamma &&
                              c.risk_aversion === activeModel.best_hyperparams.risk_aversion
                            return (
                              <tr key={idx}>
                                <td>{c.alpha}</td>
                                <td>{c.gamma}</td>
                                <td>{c.risk_aversion}</td>
                                <td className={c.val_sharpe >= 0 ? 'positive' : 'negative'}>
                                  {c.val_sharpe.toFixed(2)} {selected ? '★' : ''}
                                </td>
                                <td className={c.val_return >= 0 ? 'positive' : 'negative'}>
                                  {formatPct(c.val_return)}
                                </td>
                                <td>{c.val_trades}</td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div className="empty-state">
                      <FlaskConical size={24} />
                      <strong>Awaiting validation run</strong>
                      <span>Hyperparameter comparison appears once training finishes.</span>
                    </div>
                  )}
                </div>
              </section>
            </>
          ) : tab === 'Trade History' ? (
            <section className="card table-card">
              <div className="section-title">
                <div>
                  <span className="section-kicker">HELD-OUT TEST EXECUTION LOG</span>
                  <h2>Simulated Trades ({trades.length})</h2>
                </div>
                <button
                  className="secondary-button small"
                  disabled={!trades.length}
                  onClick={exportTrades}
                >
                  <Download size={15} /> Export CSV
                </button>
              </div>
              <TradeTable trades={trades} currency={currency} />
            </section>
          ) : tab === 'Risk Analysis' ? (
            <>
              <section className="metrics-grid">
                <MetricCard
                  label="Sharpe Ratio"
                  value={testMetrics ? testMetrics.sharpe_ratio.toFixed(2) : '—'}
                  icon={Gauge}
                  tone="purple"
                  note="Test set annualized"
                />
                <MetricCard
                  label="Annualized Volatility"
                  value={testMetrics ? `${testMetrics.annualized_volatility.toFixed(2)}%` : '—'}
                  icon={Activity}
                  tone="blue"
                  note="Daily return std × √252"
                />
                <MetricCard
                  label="Max Drawdown"
                  value={testMetrics ? `${testMetrics.max_drawdown.toFixed(2)}%` : '—'}
                  icon={ArrowDownRight}
                  tone="orange"
                  note="Peak-to-trough decline"
                />
                <MetricCard
                  label="Alpha vs Buy & Hold"
                  value={testMetrics ? formatPct(testMetrics.alpha_vs_benchmark) : '—'}
                  delta={testMetrics ? testMetrics.benchmark_return : null}
                  icon={TrendingUp}
                  tone={testMetrics && testMetrics.alpha_vs_benchmark >= 0 ? 'green' : 'red'}
                  note={testMetrics ? 'Buy & hold benchmark' : 'Train to compute'}
                />
              </section>

              <section className="bottom-grid">
                <div className="card chart-card">
                  <div className="chart-heading">
                    <div>
                      <span className="section-kicker">HELD-OUT DRAWDOWN</span>
                      <h2>Underwater Equity Drawdown (%)</h2>
                      <p>Decline from running equity peak during unseen 15% test window</p>
                    </div>
                  </div>
                  {equityCurve.length ? (
                    <div className="chart-wrap">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={equityCurve}>
                          <defs>
                            <linearGradient id="ddFill" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="0%" stopColor="#ff8c9a" stopOpacity={0.3} />
                              <stop offset="100%" stopColor="#ff8c9a" stopOpacity={0.02} />
                            </linearGradient>
                          </defs>
                          <CartesianGrid stroke="#202a3c" strokeDasharray="3 4" vertical={false} />
                          <XAxis dataKey="date" tick={{ fill: '#78869e', fontSize: 10 }} minTickGap={35} />
                          <YAxis tick={{ fill: '#78869e', fontSize: 10 }} width={46} tickFormatter={(v) => `${v}%`} />
                          <Tooltip
                            formatter={(v) => `${Number(v).toFixed(2)}%`}
                            contentStyle={{
                              background: '#121d2d',
                              border: '1px solid #34425a',
                              borderRadius: 8,
                            }}
                          />
                          <Area
                            type="monotone"
                            dataKey="drawdown"
                            name="Drawdown"
                            stroke="#ff8c9a"
                            fill="url(#ddFill)"
                            strokeWidth={2}
                            isAnimationActive={false}
                          />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="empty-state">
                      <ShieldAlert size={24} />
                      <strong>No test drawdown data yet</strong>
                      <span>Train the RL model to inspect risk diagnostics on unseen test data.</span>
                    </div>
                  )}
                </div>

                <div className="card risk-card">
                  <div className="section-title">
                    <div>
                      <span className="section-kicker">UNSEEN TEST BREAKDOWN</span>
                      <h2>Performance & Cost Audit</h2>
                    </div>
                    <ShieldCheck size={19} />
                  </div>
                  <div className="risk-row">
                    <div>
                      <span>Annualized Return (CAGR)</span>
                      <small>Compounded across test trading days</small>
                    </div>
                    <b className={testMetrics && testMetrics.annualized_return >= 0 ? 'positive' : 'negative'}>
                      {testMetrics ? formatPct(testMetrics.annualized_return) : '—'}
                    </b>
                  </div>
                  <div className="risk-row">
                    <div>
                      <span>Win Rate (Closed Trades)</span>
                      <small>{testMetrics ? `${testMetrics.closed_trades} completed round-trips` : 'BUY → SELL pairs'}</small>
                    </div>
                    <b>{testMetrics ? `${testMetrics.win_rate.toFixed(2)}%` : '—'}</b>
                  </div>
                  <div className="risk-row">
                    <div>
                      <span>Total Transaction Costs</span>
                      <small>{activeModel ? `${activeModel.transaction_cost_bps} bps per execution` : 'Entry + exit fees'}</small>
                    </div>
                    <b>{testMetrics ? formatMoney(testMetrics.total_transaction_costs, currency) : '—'}</b>
                  </div>
                  <div className="risk-row">
                    <div>
                      <span>Buy & Hold Final Value</span>
                      <small>Benchmark on identical test window</small>
                    </div>
                    <b>{testMetrics ? formatMoney(testMetrics.benchmark_final_value, currency) : '—'}</b>
                  </div>
                  <div className="risk-row">
                    <div>
                      <span>Q-Table State Coverage</span>
                      <small>Visited state-position pairs</small>
                    </div>
                    <b>
                      {activeModel ? `${activeModel.states_visited}/${activeModel.total_states}` : '—'}
                    </b>
                  </div>
                </div>
              </section>
            </>
          ) : (
            <>
              <section className="metrics-grid">
                <MetricCard
                  label="Test Portfolio Value"
                  value={testMetrics ? formatMoney(testMetrics.final_portfolio_value, currency) : '—'}
                  delta={testMetrics ? testMetrics.total_return : null}
                  icon={Wallet}
                  tone="blue"
                  note={
                    testMetrics
                      ? `From ${formatMoney(testMetrics.initial_cash, currency)}`
                      : 'Train model to simulate'
                  }
                />
                <MetricCard
                  label="Held-Out Test Return"
                  value={testMetrics ? formatPct(testMetrics.total_return) : '—'}
                  delta={testMetrics ? testMetrics.alpha_vs_benchmark : null}
                  icon={TrendingUp}
                  tone={testMetrics && testMetrics.total_return >= 0 ? 'green' : 'red'}
                  note={
                    testMetrics
                      ? `vs ${formatPct(testMetrics.benchmark_return)} B&H`
                      : '15% unseen test split'
                  }
                />
                <MetricCard
                  label="Sharpe Ratio"
                  value={testMetrics ? testMetrics.sharpe_ratio.toFixed(2) : '—'}
                  icon={Gauge}
                  tone="purple"
                  note={
                    testMetrics
                      ? `CAGR ${formatPct(testMetrics.annualized_return)}`
                      : 'Risk-adjusted return'
                  }
                />
                <MetricCard
                  label="Max Drawdown"
                  value={testMetrics ? `${testMetrics.max_drawdown.toFixed(2)}%` : '—'}
                  icon={ArrowDownRight}
                  tone="orange"
                  note={
                    testMetrics
                      ? `Win rate ${testMetrics.win_rate.toFixed(1)}% (${testMetrics.closed_trades} closed)`
                      : 'Peak-to-trough risk'
                  }
                />
              </section>

              <section className="charts-grid">
                <div className="card chart-card">
                  <div className="chart-heading">
                    <div>
                      <span className="section-kicker">UNSEEN 15% TEST EVALUATION</span>
                      <h2>Portfolio Performance vs Buy & Hold</h2>
                      <p>
                        {activeModel
                          ? `Test window: ${activeModel.split_info.test_range} (${activeModel.split_info.test_rows} bars)`
                          : 'Train the Q-learning agent to evaluate out-of-sample portfolio performance'}
                      </p>
                    </div>
                    <span className="chart-tag">
                      <span className={`status-dot ${activeModel ? 'green' : ''}`} />
                      {activeModel ? 'OUT-OF-SAMPLE' : 'NOT TRAINED'}
                    </span>
                  </div>

                  {equityCurve.length > 0 ? (
                    <>
                      <div className="chart-summary">
                        <strong>
                          {formatMoney(testMetrics.final_portfolio_value, currency)}
                        </strong>
                        <span className={testMetrics.total_return >= 0 ? 'positive' : 'negative'}>
                          RL: {formatPct(testMetrics.total_return)}
                        </span>
                        <span className="muted">
                          Buy & Hold: {formatMoney(testMetrics.benchmark_final_value, currency)} (
                          {formatPct(testMetrics.benchmark_return)})
                        </span>
                      </div>
                      <div className="chart-wrap">
                        <ResponsiveContainer width="100%" height="100%">
                          <ComposedChart data={equityCurve} margin={{ top: 10, right: 8, left: 0, bottom: 0 }}>
                            <defs>
                              <linearGradient id="equityFill" x1="0" y1="0" x2="0" y2="1">
                                <stop offset="0%" stopColor="#54e0b2" stopOpacity={0.26} />
                                <stop offset="100%" stopColor="#54e0b2" stopOpacity={0} />
                              </linearGradient>
                            </defs>
                            <CartesianGrid stroke="#202a3c" strokeDasharray="3 4" vertical={false} />
                            <XAxis
                              dataKey="date"
                              tick={{ fill: '#78869e', fontSize: 10 }}
                              tickLine={false}
                              axisLine={false}
                              minTickGap={35}
                            />
                            <YAxis
                              tick={{ fill: '#78869e', fontSize: 10 }}
                              tickLine={false}
                              axisLine={false}
                              width={62}
                              domain={['auto', 'auto']}
                              tickFormatter={(v) => formatCompactAxis(v, currency)}
                            />
                            <Tooltip content={<PortfolioTooltip currency={currency} />} />
                            <Area
                              type="monotone"
                              dataKey="equity"
                              stroke="#54e0b2"
                              strokeWidth={2}
                              fill="url(#equityFill)"
                              isAnimationActive={false}
                            />
                            <Line
                              type="monotone"
                              dataKey="benchmark"
                              stroke="#8da2c4"
                              strokeWidth={1.8}
                              dot={false}
                              isAnimationActive={false}
                            />
                          </ComposedChart>
                        </ResponsiveContainer>
                      </div>
                      <div className="chart-footer">
                        <div className="legend-group">
                          <span className="legend-item">
                            <i className="legend-line" /> RL Agent Equity
                          </span>
                          <span className="legend-item">
                            <i className="legend-line bench" /> Buy & Hold Benchmark
                          </span>
                        </div>
                        <span>{equityCurve.length} test trading days</span>
                      </div>
                    </>
                  ) : (
                    <div className="empty-state" style={{ minHeight: 280 }}>
                      <BrainCircuit size={28} />
                      <strong>No trained model loaded for {selectedSymbol}</strong>
                      <span>
                        Click <b>Train RL Model</b> to train Tabular Q-Learning on 70% history, tune
                        on 15% validation, and evaluate on the final 15% test set.
                      </span>
                      <button
                        className="primary-button"
                        disabled={isTraining || marketLoading || Boolean(marketError)}
                        onClick={() => startTraining(false)}
                      >
                        <Play size={15} fill="currentColor" /> Train RL Model
                      </button>
                    </div>
                  )}
                </div>

                <div className="card chart-card market-card">
                  <div className="chart-heading">
                    <div>
                      <span className="section-kicker">HISTORICAL MARKET DATA</span>
                      <h2>{activeMeta.symbol}</h2>
                      <p>Adjusted daily close ({currency})</p>
                    </div>
                    <div className="range-tabs">
                      {['6M', '1Y', 'ALL'].map((r) => (
                        <button
                          key={r}
                          className={`range-tab ${priceRange === r ? 'active' : ''}`}
                          onClick={() => setPriceRange(r)}
                        >
                          {r}
                        </button>
                      ))}
                    </div>
                  </div>

                  {marketLoading ? (
                    <div className="empty-state" style={{ minHeight: 240 }}>
                      <RefreshCw size={22} className="spin" />
                      <strong>Fetching Yahoo Finance history...</strong>
                      <span>Downloading OHLCV bars for {selectedSymbol}</span>
                    </div>
                  ) : visiblePriceBars.length > 0 ? (
                    <>
                      <div className="asset-price">
                        {formatMoney(marketData.latest_close, currency)}
                        <span
                          className={marketData.daily_change_pct >= 0 ? 'positive' : 'negative'}
                        >
                          {formatPct(marketData.daily_change_pct)} (1D)
                        </span>
                      </div>
                      <div className="market-chart">
                        <ResponsiveContainer width="100%" height="100%">
                          <AreaChart
                            data={visiblePriceBars}
                            margin={{ top: 5, right: 0, left: 0, bottom: 0 }}
                          >
                            <defs>
                              <linearGradient id="marketFill" x1="0" y1="0" x2="0" y2="1">
                                <stop offset="0%" stopColor="#7295ff" stopOpacity={0.25} />
                                <stop offset="100%" stopColor="#7295ff" stopOpacity={0} />
                              </linearGradient>
                            </defs>
                            <XAxis dataKey="date" hide />
                            <YAxis domain={['dataMin - 2', 'dataMax + 2']} hide />
                            <Tooltip
                              formatter={(v) => formatMoney(v, currency)}
                              labelStyle={{ color: '#8d9ab0' }}
                              contentStyle={{
                                background: '#101827',
                                border: '1px solid #28344a',
                                borderRadius: 8,
                              }}
                            />
                            <Area
                              dataKey="close"
                              type="monotone"
                              stroke="#7a9bff"
                              strokeWidth={2}
                              fill="url(#marketFill)"
                              dot={false}
                              isAnimationActive={false}
                            />
                          </AreaChart>
                        </ResponsiveContainer>
                      </div>
                      <div className="market-stats">
                        <div>
                          <span>5Y High</span>
                          <b>{formatMoney(marketData.period_high, currency)}</b>
                        </div>
                        <div>
                          <span>5Y Low</span>
                          <b>{formatMoney(marketData.period_low, currency)}</b>
                        </div>
                        <div>
                          <span>Total Bars</span>
                          <b>{marketData.total_bars}</b>
                        </div>
                      </div>
                    </>
                  ) : (
                    <div className="empty-state" style={{ minHeight: 240 }}>
                      <AlertTriangle size={22} />
                      <strong>Market data unavailable</strong>
                      <span>Check ticker symbol or retry fetching from Yahoo Finance.</span>
                    </div>
                  )}
                </div>
              </section>

              <section className="bottom-grid">
                <div className="card table-card">
                  <div className="section-title">
                    <div>
                      <span className="section-kicker">LATEST TEST EXECUTIONS</span>
                      <h2>Recent Simulated Trades</h2>
                    </div>
                    <button className="text-button" onClick={() => setTab('Trade History')}>
                      View all ({trades.length}) <ArrowUpRight size={14} />
                    </button>
                  </div>
                  <TradeTable trades={trades.slice(0, 6)} currency={currency} />
                </div>

                <div className="card risk-card">
                  <div className="section-title">
                    <div>
                      <span className="section-kicker">POLICY & RISK SUMMARY</span>
                      <h2>Signals & Diagnostics</h2>
                    </div>
                    <ShieldCheck size={19} />
                  </div>

                  <div className="signal-grid">
                    <div className="signal-box">
                      <span>IF FLAT (CASH)</span>
                      <span
                        className={`side-pill ${
                          (activeModel?.signals?.signal_if_flat || 'HOLD').toLowerCase()
                        }`}
                      >
                        {activeModel ? activeModel.signals.signal_if_flat : '—'}
                      </span>
                      <small>
                        {activeModel
                          ? `Q(BUY)=${activeModel.signals.q_values_flat.BUY} · Q(HOLD)=${activeModel.signals.q_values_flat.HOLD}`
                          : 'Train to compute Q-values'}
                      </small>
                    </div>
                    <div className="signal-box">
                      <span>IF INVESTED (LONG)</span>
                      <span
                        className={`side-pill ${
                          (activeModel?.signals?.signal_if_long || 'HOLD').toLowerCase()
                        }`}
                      >
                        {activeModel ? activeModel.signals.signal_if_long : '—'}
                      </span>
                      <small>
                        {activeModel
                          ? `Q(SELL)=${activeModel.signals.q_values_long.SELL} · Q(HOLD)=${activeModel.signals.q_values_long.HOLD}`
                          : 'Train to compute Q-values'}
                      </small>
                    </div>
                  </div>

                  <div className="risk-row">
                    <div>
                      <span>Annualized Volatility</span>
                      <small>Out-of-sample test return std</small>
                    </div>
                    <b>{testMetrics ? `${testMetrics.annualized_volatility.toFixed(2)}%` : '—'}</b>
                  </div>
                  <div className="risk-row">
                    <div>
                      <span>Transaction Costs Paid</span>
                      <small>Simulated fees across {testMetrics ? testMetrics.total_trades : 0} trades</small>
                    </div>
                    <b>{testMetrics ? formatMoney(testMetrics.total_transaction_costs, currency) : '—'}</b>
                  </div>
                  <div className="risk-row">
                    <div>
                      <span>Model Persistence</span>
                      <small>Saved locally by symbol</small>
                    </div>
                    <span className={`state-label ${activeModel ? 'ready' : ''}`}>
                      {activeModel ? activeModel.model_status.toUpperCase() : 'UNTRAINED'}
                    </span>
                  </div>
                  <div className="risk-foot">
                    <ShieldCheck size={15} />
                    <span>
                      Simulated reinforcement learning research only. Historical backtests do not
                      guarantee future results.
                    </span>
                  </div>
                </div>
              </section>
            </>
          )}

          <footer>
            <span>Tradex Quant Lab · Tabular Q-Learning Research</span>
            <span>
              <span className="footer-dot" /> Yahoo Finance OHLCV · Simulation only
            </span>
          </footer>
        </div>
      </main>

      {mobileMenu && (
        <button
          className="mobile-scrim"
          aria-label="Close navigation"
          onClick={() => setMobileMenu(false)}
        />
      )}
      {toast && (
        <div className="toast" role="status">
          <Sparkles size={16} />
          {toast}
        </div>
      )}
    </div>
  )
}

function TradeTable({ trades, currency }) {
  if (!trades?.length) {
    return (
      <div className="empty-state">
        <Activity size={23} />
        <strong>No simulated trades in test window</strong>
        <span>Train the RL model or inspect Risk Analysis for buy-and-hold comparisons.</span>
      </div>
    )
  }
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>DATE</th>
            <th>SIDE</th>
            <th>EXEC PRICE</th>
            <th>UNITS</th>
            <th>TX COST</th>
            <th>REALIZED P&L</th>
            <th>RETURN</th>
          </tr>
        </thead>
        <tbody>
          {trades.map((t, idx) => (
            <tr key={`${t.date}-${t.type}-${idx}`}>
              <td>{t.date}</td>
              <td>
                <span className={`side-pill ${t.type.toLowerCase()}`}>{t.type}</span>
              </td>
              <td>{formatMoney(t.price, currency)}</td>
              <td>{Number(t.units).toFixed(4)}</td>
              <td>{formatMoney(t.cost, currency)}</td>
              <td className={t.type === 'SELL' ? (t.pnl >= 0 ? 'positive' : 'negative') : ''}>
                {t.type === 'SELL' ? formatMoney(t.pnl, currency) : '—'}
              </td>
              <td className={t.type === 'SELL' ? (t.return_pct >= 0 ? 'positive' : 'negative') : ''}>
                {t.type === 'SELL' ? formatPct(t.return_pct) : '—'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
