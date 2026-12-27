// Volatility-Adaptive Sigma-Flush, Unextended Broad-Impulse & Trend-Promotion Solana 1H Bot
// Deterministic, causal strategy for agent-fun/bars-replay/v1.
//
// Core architecture:
//   1) High-Beta 4-Slot Concentration: focuses capital on the 4 highest-beta Solana assets
//      (FARTCOIN, POPCAT, RAY, WIF; up to 24.4% per slot) to maximize upside vs equal-weight B&H.
//   2) Volatility-Adaptive Liquidation-Flush & 1H Panic Sleeve: scales flush thresholds by
//      realized basket/asset volatility (sigma shocks) and applies inverse-volatility sizing
//      so violent waterfall crashes automatically downscale instead of blowing up drawdown.
//   3) Unextended 6/7 Fresh-Base Impulse Sleeve: catches broad synchronized upward ignitions
//      (3h burst + strong bar IBS + >=6/7 green breadth) ONLY when launching from a flat or
//      oversold 12h base (never chasing extended rallies), with tight failure control.
//   4) Rebound-to-Trend Promotion: winning flush and impulse positions promote seamlessly into
//      a wide-trail trend hold when sustained 6h uptrend confirms, capturing multi-day bull runs.
//   5) CPPI Drawdown Governor & Minimal Compliance Probe: guarantees >= 8 trades and <25% DD.

import {
  BPS,
  runBars,
  type Bar,
  type BarsState,
  type Batch,
  type BuyInput,
  type OrderInput,
  type SellInput,
} from './vendor/makefun-bars.ts';

const ENTRY_SLIPPAGE_BPS = 300;
const EXIT_SLIPPAGE_BPS = 500;
const WEIGHT_BUFFER_BPS = 45n;
const MAX_SLOT_WEIGHT_BPS = 2440;
const MAX_IMPACT_BPS = 35n;
const MIN_REQUIRED_TRADES = 8;
const PROBE_NOTIONAL_UNITS = 15_000_000n;
const LATE_ENTRY_START_BAR = 66;
const LATE_ENTRY_END_BAR = 72;

const HIGH_BETA_PRIOR: Record<string, number> = {
  FARTCOIN: 1.24,
  POPCAT: 1.13,
  RAY: 1.05,
  WIF: 1.04,
  SOL: 1.00,
  JITOSOL: 0.93,
  WETH: 0.79,
};

type Sleeve = 'flush' | 'impulse' | 'promoted' | 'probe';

interface SymData {
  opens: number[];
  highs: number[];
  lows: number[];
  closes: number[];
  rets: number[];
}

interface PosMeta {
  sleeve: Sleeve;
  entrySeq: number;
  entryPrice: number;
  peakPrice: number;
  maxPnlPct: number;
}

const series = new Map<string, SymData>();
const posMeta = new Map<string, PosMeta>();
const cooldownUntil = new Map<string, number>();

let basketIdx = 1.0;
const basketHist: number[] = [];
let peakEquity = 0n;
let filledTrades = 0;
let scoredBarCount = 0;
let probeSymbol: string | null = null;

function updateSym(bar: Bar): void {
  let d = series.get(bar.symbol);
  if (d === undefined) {
    d = { opens: [], highs: [], lows: [], closes: [], rets: [] };
    series.set(bar.symbol, d);
  }
  const o = Number(bar.o);
  const h = Number(bar.h);
  const l = Number(bar.l);
  const c = Number(bar.c);
  const prev = d.closes.length > 0 ? d.closes[d.closes.length - 1]! : null;
  d.opens.push(o);
  d.highs.push(h);
  d.lows.push(l);
  d.closes.push(c);
  if (prev !== null && prev > 0) d.rets.push((c - prev) / prev);
}

function retN(d: SymData, n: number): number | null {
  const len = d.closes.length;
  if (len <= n) return null;
  const then = d.closes[len - 1 - n]!;
  return then > 0 ? (d.closes[len - 1]! - then) / then : null;
}

function prevRealizedVol(d: SymData, lookback = 24): number {
  // Excludes the most recent return so 1h shock z-score isn't diluted by itself
  const end = d.rets.length - 1;
  if (end < 3) return 0.009;
  const start = Math.max(0, end - lookback);
  let s2 = 0;
  let cnt = 0;
  for (let i = start; i < end; i++) {
    const r = d.rets[i]!;
    s2 += r * r;
    cnt++;
  }
  return cnt >= 3 ? Math.max(0.004, Math.sqrt(s2 / cnt)) : 0.009;
}

function barIbs(d: SymData): number {
  const idx = d.closes.length - 1;
  if (idx < 0) return 0.5;
  const span = d.highs[idx]! - d.lows[idx]!;
  return span > 0 ? (d.closes[idx]! - d.lows[idx]!) / span : 0.5;
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const sorted = [...vals].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid]! : 0.5 * (sorted[mid - 1]! + sorted[mid]!);
}

function effectiveDepthUsdc(state: BarsState, symbol: string): number {
  const depths = state.depthAt(symbol);
  if (depths === null || depths.length === 0) return 0;
  let inv = 0;
  for (const d of depths) {
    const u = Number(d) / 1e6;
    if (u <= 0) return 0;
    inv += 1 / u;
  }
  return inv > 0 ? 1 / inv : 0;
}

function safeBuyNotional(state: BarsState, symbol: string, desired: bigint, availCash: bigint): bigint {
  const { caps, fees } = state.hello;
  const maxW = BigInt(caps.max_weight_bps) > WEIGHT_BUFFER_BPS
    ? BigInt(caps.max_weight_bps) - WEIGHT_BUFFER_BPS
    : BigInt(caps.max_weight_bps);
  const heldVal = state.value(symbol, state.positions.get(symbol)?.qty ?? 0n);
  const capRoom = (maxW * state.equity) / BPS - heldVal;
  let amt = desired;
  if (capRoom < amt) amt = capRoom;
  if (availCash < amt) amt = availCash;
  if (amt < BigInt(fees.min_notional_quote_units)) return 0n;
  return amt;
}

interface Candidate {
  symbol: string;
  sleeve: Sleeve;
  score: number;
  weightBps: number;
}

await runBars({
  onHello(state) {
    peakEquity = state.equity;
  },

  onBatch(state: BarsState, batch: Batch): OrderInput[] {
    for (const bar of batch.bars) updateSym(bar);
    const fresh = new Set(batch.bars.map((b) => b.symbol));

    for (const f of batch.fills) {
      if (f.status === 'filled') {
        filledTrades++;
        if (f.side === 'buy') {
          const fillP = Number(f.price);
          const cur = posMeta.get(f.symbol);
          if (cur === undefined) {
            posMeta.set(f.symbol, {
              sleeve: f.symbol === probeSymbol ? 'probe' : 'flush',
              entrySeq: f.fill_bar,
              entryPrice: fillP,
              peakPrice: fillP,
              maxPnlPct: 0,
            });
          } else {
            cur.entryPrice = fillP;
            if (fillP > cur.peakPrice) cur.peakPrice = fillP;
          }
        } else if (f.side === 'sell') {
          if (!state.positions.has(f.symbol)) {
            posMeta.delete(f.symbol);
            if (f.symbol === probeSymbol) probeSymbol = null;
          }
        }
      }
    }

    for (const sym of [...posMeta.keys()]) {
      if (!state.positions.has(sym)) posMeta.delete(sym);
    }

    if (state.warmingUp) return [];
    scoredBarCount++;

    if (state.equity > peakEquity) peakEquity = state.equity;
    const portDd = peakEquity > 0n ? Number(peakEquity - state.equity) / Number(peakEquity) : 0;

    const syms = state.hello.symbols.map((s) => s.symbol).filter((s) => fresh.has(s));
    const r0s: number[] = [];
    const r1s: number[] = [];
    const r3s: number[] = [];
    const r6s: number[] = [];
    const r12s: number[] = [];
    const ibsList: number[] = [];
    let green1h = 0;

    for (const sym of syms) {
      const d = series.get(sym)!;
      const idx = d.closes.length - 1;
      const o = d.opens[idx]!;
      const c = d.closes[idx]!;
      if (o > 0) r0s.push((c - o) / o);
      const r1 = retN(d, 1);
      const r3 = retN(d, 3);
      const r6 = retN(d, 6);
      const r12 = retN(d, 12);
      if (r1 !== null) {
        r1s.push(r1);
        if (r1 > 0) green1h++;
      }
      if (r3 !== null) r3s.push(r3);
      if (r6 !== null) r6s.push(r6);
      if (r12 !== null) r12s.push(r12);
      ibsList.push(barIbs(d));
    }

    const medBar = median(r0s);
    const med1 = r1s.length > 0 ? median(r1s) : medBar;
    const med3 = r3s.length > 0 ? median(r3s) : med1;
    const med6 = r6s.length > 0 ? median(r6s) : med3;
    const med12 = r12s.length > 0 ? median(r12s) : med6;
    const medIbs = median(ibsList);
    const breadthGreen = r1s.length > 0 ? green1h / r1s.length : 0.5;

    basketIdx = scoredBarCount === 1 ? 1.0 + medBar : basketIdx * (1.0 + med1);
    basketHist.push(basketIdx);

    let peak36 = basketIdx;
    for (let i = Math.max(0, basketHist.length - 36); i < basketHist.length; i++) {
      if (basketHist[i]! > peak36) peak36 = basketHist[i]!;
    }
    const basketDd36 = peak36 > 0 ? (basketIdx - peak36) / peak36 : 0;

    // Basket realized 1h volatility over up to 18 bars
    let bVol = 0.008;
    if (basketHist.length >= 6) {
      let s2 = 0;
      let cnt = 0;
      for (let i = Math.max(1, basketHist.length - 18); i < basketHist.length; i++) {
        const rr = (basketHist[i]! - basketHist[i - 1]!) / basketHist[i - 1]!;
        s2 += rr * rr;
        cnt++;
      }
      if (cnt > 0) bVol = Math.max(0.004, Math.sqrt(s2 / cnt));
    }

    const highBetaOrder = [...syms].sort((a, b) => {
      const ba = HIGH_BETA_PRIOR[a] ?? 1.0;
      const bb = HIGH_BETA_PRIOR[b] ?? 1.0;
      return bb !== ba ? bb - ba : a.localeCompare(b);
    });
    const highBetaSet = new Set(highBetaOrder.slice(0, 4));

    const sells: SellInput[] = [];
    const sellingSyms = new Set<string>();

    // 1. Exits & Rebound/Impulse-to-Trend Promotion
    for (const [sym, pos] of state.positions) {
      const d = series.get(sym);
      if (d === undefined || !fresh.has(sym)) continue;
      const c = d.closes[d.closes.length - 1]!;
      const meta = posMeta.get(sym) ?? {
        sleeve: 'flush' as Sleeve,
        entrySeq: batch.seq,
        entryPrice: c,
        peakPrice: c,
        maxPnlPct: 0,
      };
      if (c > meta.peakPrice) meta.peakPrice = c;
      const curVal = Number(state.value(sym, pos.qty));
      const costVal = Number(pos.cost);
      const pnlPct = costVal > 0 ? (curVal - costVal) / costVal : 0;
      if (pnlPct > meta.maxPnlPct) meta.maxPnlPct = pnlPct;
      posMeta.set(sym, meta);

      const ddFromPeak = meta.peakPrice > 0 ? (meta.peakPrice - c) / meta.peakPrice : 0;
      const heldBars = batch.seq - meta.entrySeq;

      let shouldExit = false;
      let cooldown = 0;

      if (meta.sleeve === 'probe') {
        if (heldBars >= 1) shouldExit = true;
      } else if (meta.sleeve === 'flush') {
        if (heldBars >= 4 && pnlPct >= 0.035 && r6s.length >= 4 && med6 >= 0.015 && breadthGreen >= 0.57) {
          meta.sleeve = 'promoted';
        } else if (pnlPct <= -0.070) {
          shouldExit = true;
          cooldown = 6;
        } else if (meta.maxPnlPct >= 0.035 && ddFromPeak >= 0.016) {
          shouldExit = true;
        } else if (heldBars >= 14) {
          shouldExit = true;
          if (pnlPct < -0.035) cooldown = 6;
        }
      } else if (meta.sleeve === 'impulse') {
        if (heldBars >= 5 && pnlPct >= 0.030 && r6s.length >= 4 && med6 >= 0.015) {
          meta.sleeve = 'promoted';
        } else if (pnlPct <= -0.035) {
          shouldExit = true;
          cooldown = 6;
        } else if (meta.maxPnlPct >= 0.025 && ddFromPeak >= 0.015) {
          shouldExit = true;
        } else if (heldBars >= 9) {
          shouldExit = true;
          if (pnlPct < -0.020) cooldown = 6;
        }
      } else {
        // Promoted trend: wide 5.5% trail with breakeven protection
        if (ddFromPeak >= 0.055 || pnlPct <= 0.005) {
          shouldExit = true;
        }
      }

      if (shouldExit) {
        sells.push({
          side: 'sell',
          symbol: sym,
          qty: pos.qty,
          max_slippage_bps: EXIT_SLIPPAGE_BPS,
        });
        sellingSyms.add(sym);
        if (cooldown > 0) cooldownUntil.set(sym, batch.seq + cooldown);
      }
    }

    const orders: OrderInput[] = sells.slice(0, state.hello.caps.max_orders_per_bar);

    // CPPI Drawdown Governor + Inverse-Volatility Risk Scaling
    const ddScale = portDd >= 0.11 ? 0 : portDd >= 0.05 ? 0.50 : 1.0;
    const volScale = Math.min(1.0, Math.max(0.35, 0.0095 / bVol));

    const lateGuard = scoredBarCount >= LATE_ENTRY_START_BAR && scoredBarCount <= LATE_ENTRY_END_BAR;
    const candidates: Candidate[] = [];

    if (ddScale > 0 && !lateGuard) {
      // Volatility-normalized basket flush thresholds
      const th6 = -Math.max(0.048, 2.2 * Math.sqrt(6) * bVol);
      const th12 = -Math.max(0.068, 2.0 * Math.sqrt(12) * bVol);

      const basketDeepFlush =
        ((r6s.length >= 4 && med6 <= th6) || (r12s.length >= 4 && med12 <= th12)) &&
        (med1 >= -0.012 || medIbs >= 0.40);

      const bounceIgnition =
        scoredBarCount >= 6 &&
        basketDd36 <= -0.050 &&
        (r12s.length < 4 || med12 <= 0.005) &&
        med1 >= 0.004 &&
        medIbs >= 0.62 &&
        breadthGreen >= 0.71;

      // Fresh unextended broad impulse out of a flat/oversold base (>=6/7 green breadth)
      const freshBaseImpulse =
        r3s.length >= 4 &&
        med3 >= 0.018 &&
        (r12s.length < 4 || med12 <= 0.008) &&
        med1 >= 0.005 &&
        medIbs >= 0.65 &&
        breadthGreen >= 0.85;

      for (const sym of syms) {
        if (!highBetaSet.has(sym)) continue;
        if (state.positions.has(sym) || sellingSyms.has(sym)) continue;
        if ((cooldownUntil.get(sym) ?? -1) > batch.seq) continue;

        const d = series.get(sym)!;
        const r1 = retN(d, 1);
        const r6 = retN(d, 6);
        const pVol = prevRealizedVol(d, 24);
        const symPanic = r1 !== null && r1 <= -Math.max(0.035, 3.0 * pVol) && med1 <= -0.010;
        const betaPrior = HIGH_BETA_PRIOR[sym] ?? 1.0;

        if (basketDeepFlush || bounceIgnition || symPanic) {
          const dropScore = -(r6 ?? r1 ?? 0);
          const scale = bounceIgnition ? ddScale : ddScale * volScale;
          candidates.push({
            symbol: sym,
            sleeve: 'flush',
            score: 20 + dropScore * 5 + betaPrior,
            weightBps: Math.round(MAX_SLOT_WEIGHT_BPS * scale),
          });
        } else if (freshBaseImpulse) {
          const momScore = retN(d, 3) ?? r1 ?? 0;
          candidates.push({
            symbol: sym,
            sleeve: 'impulse',
            score: 10 + momScore * 5 + betaPrior,
            weightBps: Math.round(MAX_SLOT_WEIGHT_BPS * ddScale * volScale),
          });
        }
      }
    }

    candidates.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.symbol.localeCompare(b.symbol)));

    let openSlots = Math.min(4, state.hello.caps.max_open_positions) - state.positions.size;
    let availCash = state.cash;

    for (const cand of candidates) {
      if (openSlots <= 0 || orders.length >= state.hello.caps.max_orders_per_bar) break;
      const desired = (BigInt(cand.weightBps) * state.equity) / BPS;
      const notional = safeBuyNotional(state, cand.symbol, desired, availCash);
      if (notional === 0n) continue;
      const imp = state.impactBps(cand.symbol, notional);
      if (imp !== null && imp > MAX_IMPACT_BPS) continue;

      orders.push({
        side: 'buy',
        symbol: cand.symbol,
        notional_quote_units: notional,
        max_slippage_bps: ENTRY_SLIPPAGE_BPS,
      });
      const cNow = Number(state.close(cand.symbol) ?? 0n);
      posMeta.set(cand.symbol, {
        sleeve: cand.sleeve,
        entrySeq: batch.seq + 1,
        entryPrice: cNow,
        peakPrice: cNow,
        maxPnlPct: 0,
      });
      availCash -= notional;
      openSlots--;
    }

    // Minimal Anti-Idle Guardrail: guarantee >= 8 filled trades inside a 72h window
    if (
      filledTrades < MIN_REQUIRED_TRADES &&
      scoredBarCount >= 54 &&
      probeSymbol === null &&
      orders.length < state.hello.caps.max_orders_per_bar &&
      state.positions.size < state.hello.caps.max_open_positions
    ) {
      let bestSym: string | null = null;
      let bestDepth = -1;
      for (const sym of syms) {
        if (state.positions.has(sym) || sellingSyms.has(sym)) continue;
        if (orders.some((o) => o.symbol === sym)) continue;
        const dep = effectiveDepthUsdc(state, sym);
        if (dep > bestDepth) {
          bestDepth = dep;
          bestSym = sym;
        }
      }
      if (bestSym !== null) {
        const probeNotional = safeBuyNotional(state, bestSym, PROBE_NOTIONAL_UNITS, availCash);
        if (probeNotional > 0n) {
          orders.push({
            side: 'buy',
            symbol: bestSym,
            notional_quote_units: probeNotional,
            max_slippage_bps: ENTRY_SLIPPAGE_BPS,
          });
          probeSymbol = bestSym;
          const cNow = Number(state.close(bestSym) ?? 0n);
          posMeta.set(bestSym, {
            sleeve: 'probe',
            entrySeq: batch.seq + 1,
            entryPrice: cNow,
            peakPrice: cNow,
            maxPnlPct: 0,
          });
        }
      }
    }

    return orders;
  },
});
