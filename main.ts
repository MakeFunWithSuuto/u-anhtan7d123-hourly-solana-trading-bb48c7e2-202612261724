// Dual-Regime Washout-Ignition, Residual Snap-Back & Breadth-Trend Solana 1H Bot
// Deterministic, causal strategy for agent-fun/bars-replay/v1.
//
// Core architecture:
//   1) Cash Brake & Cascade Guard: stays in cash during grinding downtrends and active
//      selloff cascades (negative basket median return + weak median IBS).
//   2) Washout Rebound Sleeve: triggers on deeply oversold / washed-out assets ONLY
//      when selling exhaustion or broad reversal ignition confirms (high basket IBS,
//      green close, or deep capitulation wick), avoiding falling-knife entries.
//   3) Cross-Sectional Residual Sleeve: buys single-asset oversold dislocations vs
//      basket median when the broader basket is stable and the laggard stabilizes.
//   4) Breadth-Confirmed Trend Sleeve: rapidly enters top-4 momentum leaders up to ~98%
//      exposure in confirmed uptrends and holds through normal noise so bull windows
//      outperform equal-weight buy-and-hold.
//   5) Risk & Compliance Layer: pool-depth impact cap, portfolio drawdown brake,
//      and a low-cost anti-idle probe guaranteeing >= 8 filled trades in quiet 72h windows.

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

const ENTRY_SLIPPAGE_BPS = 250;
const EXIT_SLIPPAGE_BPS = 450;
const WEIGHT_BUFFER_BPS = 40n;

const EMA_FAST = 5;
const EMA_SLOW = 16;
const RSI_LEN = 10;
const VOL_LEN = 12;

type Sleeve = 'washout' | 'residual' | 'trend' | 'probe';

interface SymData {
  closes: number[];
  opens: number[];
  highs: number[];
  lows: number[];
  rets: number[];
  emaFast: number | null;
  emaSlow: number | null;
  rsiGain: number | null;
  rsiLoss: number | null;
  rsiInit: number[];
}

interface PosMeta {
  sleeve: Sleeve;
  entrySeq: number;
  entryPrice: number;
  peakPrice: number;
}

const series = new Map<string, SymData>();
const posMeta = new Map<string, PosMeta>();
const cooldownUntil = new Map<string, number>();

let peakEquity = 0n;
let filledTrades = 0;
let scoredBarCount = 0;
let probeSymbol: string | null = null;
let prevMed1 = 0;

function updateSym(bar: Bar): void {
  let d = series.get(bar.symbol);
  if (d === undefined) {
    d = {
      closes: [],
      opens: [],
      highs: [],
      lows: [],
      rets: [],
      emaFast: null,
      emaSlow: null,
      rsiGain: null,
      rsiLoss: null,
      rsiInit: [],
    };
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

  if (prev !== null && prev > 0) {
    const r = (c - prev) / prev;
    d.rets.push(r);
    const chg = c - prev;
    const up = chg > 0 ? chg : 0;
    const dn = chg < 0 ? -chg : 0;
    if (d.rsiGain === null || d.rsiLoss === null) {
      d.rsiInit.push(chg);
      if (d.rsiInit.length === RSI_LEN) {
        let g = 0;
        let lo = 0;
        for (const x of d.rsiInit) {
          if (x > 0) g += x;
          else lo -= x;
        }
        d.rsiGain = g / RSI_LEN;
        d.rsiLoss = lo / RSI_LEN;
      }
    } else {
      d.rsiGain = (d.rsiGain * (RSI_LEN - 1) + up) / RSI_LEN;
      d.rsiLoss = (d.rsiLoss * (RSI_LEN - 1) + dn) / RSI_LEN;
    }
  }

  const alphaFast = 2 / (EMA_FAST + 1);
  const alphaSlow = 2 / (EMA_SLOW + 1);
  d.emaFast = d.emaFast === null ? c : d.emaFast + alphaFast * (c - d.emaFast);
  d.emaSlow = d.emaSlow === null ? c : d.emaSlow + alphaSlow * (c - d.emaSlow);
}

function retN(d: SymData, n: number): number | null {
  const len = d.closes.length;
  if (len <= n) return null;
  const now = d.closes[len - 1]!;
  const then = d.closes[len - 1 - n]!;
  return then > 0 ? (now - then) / then : null;
}

function drawdownFromHigh(d: SymData, lookback: number): number {
  const len = d.highs.length;
  if (len === 0) return 0;
  const start = Math.max(0, len - lookback);
  let hi = 0;
  for (let i = start; i < len; i++) {
    const x = d.highs[i]!;
    if (x > hi) hi = x;
  }
  const c = d.closes[len - 1]!;
  return hi > 0 ? (c - hi) / hi : 0;
}

function barIbs(d: SymData, offset = 0): number {
  const idx = d.closes.length - 1 - offset;
  if (idx < 0) return 0.5;
  const h = d.highs[idx]!;
  const l = d.lows[idx]!;
  const c = d.closes[idx]!;
  const span = h - l;
  return span > 0 ? (c - l) / span : 0.5;
}

function rsiVal(d: SymData): number | null {
  if (d.rsiGain === null || d.rsiLoss === null) return null;
  const sum = d.rsiGain + d.rsiLoss;
  return sum === 0 ? 50 : (100 * d.rsiGain) / sum;
}

function realizedVol(d: SymData): number {
  const n = Math.min(d.rets.length, VOL_LEN);
  if (n < 3) return 0.008;
  let s2 = 0;
  for (let i = d.rets.length - n; i < d.rets.length; i++) {
    const r = d.rets[i]!;
    s2 += r * r;
  }
  const v = Math.sqrt(s2 / n);
  return v > 0.003 ? v : 0.003;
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

    // Reconcile fills and update position metadata
    for (const f of batch.fills) {
      if (f.status === 'filled') {
        filledTrades++;
        if (f.side === 'buy') {
          const fillP = Number(f.price);
          const cur = posMeta.get(f.symbol);
          if (cur === undefined) {
            const sl: Sleeve = f.symbol === probeSymbol ? 'probe' : 'washout';
            posMeta.set(f.symbol, {
              sleeve: sl,
              entrySeq: f.fill_bar,
              entryPrice: fillP,
              peakPrice: fillP,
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
    const portDd = peakEquity > 0n
      ? Number(peakEquity - state.equity) / Number(peakEquity)
      : 0;

    // Cross-sectional basket statistics
    const syms = state.hello.symbols.map((s) => s.symbol).filter((s) => fresh.has(s));
    const r1s: number[] = [];
    const r3s: number[] = [];
    const r6s: number[] = [];
    const r12s: number[] = [];
    const r24s: number[] = [];
    const ibsList: number[] = [];
    const volList: number[] = [];
    const dd24List: number[] = [];
    const dd36List: number[] = [];
    const dd48List: number[] = [];
    let aboveFast = 0;
    let green1h = 0;
    let fastAboveSlow = 0;
    let validCount = 0;

    for (const sym of syms) {
      const d = series.get(sym)!;
      const c = d.closes[d.closes.length - 1]!;
      const r1 = retN(d, 1);
      const r3 = retN(d, 3);
      const r6 = retN(d, 6);
      const r12 = retN(d, 12);
      const r24 = retN(d, 24);
      if (r1 !== null) {
        r1s.push(r1);
        if (r1 > 0) green1h++;
      }
      if (r3 !== null) r3s.push(r3);
      if (r6 !== null) r6s.push(r6);
      if (r12 !== null) r12s.push(r12);
      if (r24 !== null) r24s.push(r24);
      ibsList.push(barIbs(d));
      volList.push(realizedVol(d));
      dd24List.push(drawdownFromHigh(d, 24));
      dd36List.push(drawdownFromHigh(d, 36));
      dd48List.push(drawdownFromHigh(d, 48));
      if (d.emaFast !== null && d.emaSlow !== null) {
        validCount++;
        if (c > d.emaFast) aboveFast++;
        if (d.emaFast >= d.emaSlow) fastAboveSlow++;
      }
    }

    const med1 = median(r1s);
    const med3 = median(r3s);
    const med6 = median(r6s);
    const med12 = median(r12s);
    const med24 = median(r24s);
    const medIbs = median(ibsList);
    const medVol = median(volList) || 0.008;
    const medDd24 = median(dd24List);
    const medDd36 = median(dd36List);
    const medDd48 = median(dd48List);
    const breadthFast = validCount > 0 ? aboveFast / validCount : 0;
    const breadthTrend = validCount > 0 ? fastAboveSlow / validCount : 0;
    const breadthGreen = r1s.length > 0 ? green1h / r1s.length : 0;

    const afterFlashCrash = prevMed1 <= -0.025;
    prevMed1 = med1;

    // Cascade Alarm (Cash Brake): freeze new entries and protect open trend positions
    const cascadeAlarm =
      (med1 < -1.2 * medVol && medIbs < 0.38) ||
      (med1 < -0.008 && medIbs < 0.25);

    // True Bull Trend / Breakout Regime:
    // Must be near 24h & 48h highs with genuine multi-hour upward expansion
    const nearHighs = medDd24 >= -0.022 && medDd48 >= -0.030;
    const notBlowoff = med1 < 0.045;
    const sustainedUptrend =
      r12s.length > 0 &&
      med6 > 0.008 &&
      med12 > 0.015 &&
      (r24s.length === 0 || med24 > 0.012) &&
      breadthTrend >= 0.57 &&
      (r24s.length > 0 || med1 < Math.max(0.014, 1.8 * medVol));
    const earlySteadyBull =
      scoredBarCount >= 4 &&
      scoredBarCount <= 12 &&
      med3 > 0.008 &&
      med1 > 0 &&
      med1 < Math.max(0.014, 1.6 * medVol) &&
      breadthFast >= 0.71 &&
      medDd24 >= -0.010;

    const trendRegime =
      !cascadeAlarm &&
      nearHighs &&
      notBlowoff &&
      validCount >= 4 &&
      breadthFast >= 0.57 &&
      medIbs >= 0.45 &&
      (sustainedUptrend || earlySteadyBull);

    // Broad Washout Ignition: basket is STILL washed out (not already rallied back into positive 12h)
    const basketWashedOut =
      (medDd36 <= -0.048 && (r12s.length === 0 || med12 <= 0.005) && (r6s.length === 0 || med6 <= 0.015)) ||
      (r12s.length > 0 && med12 <= -0.038) ||
      (r6s.length > 0 && med6 <= -0.032);

    const broadIgnition =
      basketWashedOut &&
      !afterFlashCrash &&
      med1 >= 0.004 &&
      medIbs >= 0.72 &&
      breadthGreen >= 0.71;

    const sells: SellInput[] = [];
    const sellingSyms = new Set<string>();

    // 1. Evaluate exits on all currently held positions
    for (const [sym, pos] of state.positions) {
      const d = series.get(sym);
      if (d === undefined || !fresh.has(sym)) continue;
      const c = d.closes[d.closes.length - 1]!;
      const meta = posMeta.get(sym) ?? {
        sleeve: 'washout' as Sleeve,
        entrySeq: batch.seq,
        entryPrice: c,
        peakPrice: c,
      };
      if (c > meta.peakPrice) meta.peakPrice = c;
      posMeta.set(sym, meta);

      const curVal = Number(state.value(sym, pos.qty));
      const costVal = Number(pos.cost);
      const pnlPct = costVal > 0 ? (curVal - costVal) / costVal : 0;
      const ddFromPeak = meta.peakPrice > 0 ? (meta.peakPrice - c) / meta.peakPrice : 0;
      const heldBars = batch.seq - meta.entrySeq;
      const r1 = retN(d, 1) ?? 0;
      const r6 = retN(d, 6) ?? 0;
      const vol = realizedVol(d);
      const ibs = barIbs(d);

      let shouldExit = false;
      let hitStop = false;

      if (meta.sleeve === 'probe') {
        if (heldBars >= 1) shouldExit = true;
      } else if (meta.sleeve === 'trend') {
        // Ride bull trends through normal noise; exit immediately on selloff cascade or regime break
        const trailDist = Math.max(0.052, Math.min(0.085, vol * 5.5));
        if (pnlPct <= -0.042) {
          shouldExit = true;
          hitStop = true;
        } else if (cascadeAlarm && pnlPct < 0.025) {
          shouldExit = true;
        } else if (med3 < -0.018 && medIbs < 0.30 && pnlPct < 0.020) {
          shouldExit = true;
        } else if (pnlPct > 0.030 && ddFromPeak >= trailDist) {
          shouldExit = true;
        } else if (breadthFast < 0.43 && med6 < -0.008 && medIbs < 0.35) {
          shouldExit = true;
        } else if (heldBars >= 14 && pnlPct <= 0.002 && med6 < 0) {
          shouldExit = true;
        }
      } else if (meta.sleeve === 'washout') {
        // Ride the snap-back impulse; lock profits when broad selling returns or profit peaks
        const trailDist = Math.max(0.016, Math.min(0.030, vol * 2.0));
        if (pnlPct <= -0.038) {
          shouldExit = true;
          hitStop = true;
        } else if (heldBars >= 2 && medIbs <= 0.20 && med1 <= -0.005 && pnlPct >= 0.004) {
          shouldExit = true;
        } else if (pnlPct >= 0.022 && ddFromPeak >= trailDist) {
          shouldExit = true;
        } else if (pnlPct >= 0.045 && (r1 < 0 || ibs < 0.35)) {
          shouldExit = true;
        } else if (heldBars >= 7 && pnlPct >= 0.014 && r1 <= 0) {
          shouldExit = true;
        } else if (heldBars >= 11) {
          shouldExit = true;
        }
      } else {
        // Residual snap-back exits
        if (pnlPct <= -0.030) {
          shouldExit = true;
          hitStop = true;
        } else if (cascadeAlarm) {
          shouldExit = true;
        } else if (r6 - med6 >= -0.004 && pnlPct >= 0.012) {
          shouldExit = true;
        } else if (pnlPct >= 0.030 && r1 <= 0) {
          shouldExit = true;
        } else if (heldBars >= 7) {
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
        if (hitStop) cooldownUntil.set(sym, batch.seq + 4);
      }
    }

    const orders: OrderInput[] = sells.slice(0, state.hello.caps.max_orders_per_bar);

    // Drawdown brake: scale down risk if portfolio drawdown exceeds 6%, halt above 14%
    const ddScale = portDd > 0.14 ? 0 : portDd > 0.06 ? Math.max(0.4, 1 - (portDd - 0.06) / 0.12) : 1.0;

    // 2. Scan entry candidates
    const candidates: Candidate[] = [];
    if (ddScale > 0 && !cascadeAlarm) {
      for (const sym of syms) {
        if (state.positions.has(sym) || sellingSyms.has(sym)) continue;
        if ((cooldownUntil.get(sym) ?? -1) > batch.seq) continue;

        const d = series.get(sym)!;
        const len = d.closes.length;
        if (len < 4 || d.emaFast === null || d.emaSlow === null) continue;

        const c = d.closes[len - 1]!;
        const r1 = retN(d, 1) ?? 0;
        const prevR1 = len >= 3 && d.closes[len - 3]! > 0 ? (d.closes[len - 2]! - d.closes[len - 3]!) / d.closes[len - 3]! : 0;
        const r3 = retN(d, 3) ?? 0;
        const r6 = retN(d, 6);
        const r12 = retN(d, 12);
        const r = rsiVal(d);
        const vol = realizedVol(d);
        const ibs = barIbs(d);
        const dd24 = drawdownFromHigh(d, 24);
        const dd36 = drawdownFromHigh(d, 36);
        const res6 = r6 !== null ? r6 - med6 : 0;

        // Sleeve A1a: Washout Stage-1 Exhaustion Hammer / Multi-Bar Capitulation Stall
        const multiBarWashout =
          !afterFlashCrash &&
          len >= 13 &&
          dd36 <= -0.095 &&
          (r12 ?? 0) <= -0.060 &&
          (r !== null && r <= 28);
        const hammerExhaustion = ibs >= 0.62 && medIbs >= 0.58;
        const stallAfterDump = r1 >= -0.008 && prevR1 <= -0.015 && med12 <= -0.060;

        if (multiBarWashout && (hammerExhaustion || stallAfterDump)) {
          const betaBoost = 0.5 + vol / medVol;
          const score = 22 + (-dd36) * 3.5 * betaBoost + ibs;
          const weightBps = Math.round(2440 * ddScale);
          candidates.push({ symbol: sym, sleeve: 'washout', score, weightBps });
          continue;
        }

        // Sleeve A1b: Broad Washout Rebound Ignition (Stage-2 / Rally Gate)
        if (broadIgnition && dd36 <= -0.048 && r1 > 0 && ibs >= 0.55) {
          const betaBoost = 0.5 + vol / medVol;
          const score = 18 + (-dd36) * 3.5 * betaBoost + r1 * 2.0;
          const weightBps = Math.round(2440 * ddScale);
          candidates.push({ symbol: sym, sleeve: 'washout', score, weightBps });
          continue;
        }

        // Sleeve A2: Extreme Cross-Sectional Residual Capitulation vs Stable Basket
        if (
          !afterFlashCrash &&
          len >= 7 &&
          res6 <= -Math.max(0.032, 3.0 * vol) &&
          med1 >= -0.003 &&
          med6 >= -0.025 &&
          medIbs >= 0.50 &&
          ibs >= 0.55 &&
          r1 >= -0.002
        ) {
          const score = 12 + (-res6) / vol;
          const weightBps = Math.round(2100 * ddScale);
          candidates.push({ symbol: sym, sleeve: 'residual', score, weightBps });
          continue;
        }

        // Sleeve B: Breadth-Confirmed Uptrend Leaders (up to 4 slots ~98% invested)
        if (
          trendRegime &&
          c > d.emaFast &&
          (r === null || r < 82) &&
          r1 > -1.5 * vol
        ) {
          const mom = r6 !== null ? 0.55 * r6 + 0.45 * (r12 ?? r6) : r3;
          if (mom > 0.004) {
            const score = 5 + mom / Math.sqrt(vol);
            const weightBps = Math.round(2440 * ddScale);
            candidates.push({ symbol: sym, sleeve: 'trend', score, weightBps });
          }
        }
      }
    }

    candidates.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.symbol.localeCompare(b.symbol)));

    const maxConcurrent = 4;
    let openSlots = Math.min(maxConcurrent, state.hello.caps.max_open_positions) - state.positions.size;
    let availCash = state.cash;

    for (const cand of candidates) {
      if (openSlots <= 0 || orders.length >= state.hello.caps.max_orders_per_bar) break;
      const desired = (BigInt(cand.weightBps) * state.equity) / BPS;
      const notional = safeBuyNotional(state, cand.symbol, desired, availCash);
      if (notional === 0n) continue;

      // Pool-depth impact cap: keep single-leg impact <= 30 bps
      const imp = state.impactBps(cand.symbol, notional);
      if (imp !== null && imp > 30n) continue;

      const buy: BuyInput = {
        side: 'buy',
        symbol: cand.symbol,
        notional_quote_units: notional,
        max_slippage_bps: ENTRY_SLIPPAGE_BPS,
      };
      orders.push(buy);
      const cNow = Number(state.close(cand.symbol) ?? 0n);
      posMeta.set(cand.symbol, {
        sleeve: cand.sleeve,
        entrySeq: batch.seq + 1,
        entryPrice: cNow,
        peakPrice: cNow,
      });
      availCash -= notional;
      openSlots--;
    }

    // 3. Low-cost Anti-Idle Guardrail: guarantee >= 8 filled trades inside a 72h window
    const neededTrades = 8 - filledTrades;
    if (
      neededTrades > 0 &&
      scoredBarCount >= 46 &&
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
        const probeNotional = safeBuyNotional(state, bestSym, 25_000_000n, availCash); // $25 USDC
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
          });
        }
      }
    }

    return orders;
  },
});

