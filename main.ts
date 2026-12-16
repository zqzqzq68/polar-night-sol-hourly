// Polar Night: a defensive cross-sectional momentum bot for hourly Solana bars.
//
// Idea, in one breath: rank every symbol by how strongly it has been rising
// relative to how violently it moves, hold only the leaders while the broad
// market is not falling, and step mostly into cash when the median symbol is
// sliding. Buy-and-hold is fully invested in everything, good and bad, so the
// edge here is concentration plus abstention: be heavy in the few names that
// are actually trending, be light or out when nothing is, and cut any single
// position that drops hard from its own entry cost instead of riding it down.
//
// The bot speaks the bars-replay line protocol directly: one JSON object per
// line on stdin (hello, then a batch per bar, then done), one reply line per
// batch on stdout. Orders decided on a bar fill at the next bar's open, so
// every decision below uses only closes already seen. Nothing reads the
// clock, the environment, or a random source, so two runs agree byte for byte.

import { createInterface } from 'node:readline';

type Bar = {
  symbol: string;
  t: number;
  o: string;
  h: string;
  l: string;
  c: string;
  v: string | null;
  o_depth: string[];
  c_depth: string[];
};

type Position = { symbol: string; qty: string; cost_quote_units: string };

type Account = {
  cash_quote_units: string;
  positions: Position[];
  equity_quote_units: string;
};

type HelloSymbol = { symbol: string; mint: string; price_scale: number; qty_scale: number };

type Hello = {
  type: 'hello';
  protocol: string;
  seed: string;
  symbols: HelloSymbol[];
  capital: { quote: string; quote_scale: number; quote_units: string };
  bar_interval: string;
  caps: { max_open_positions: number; max_orders_per_bar: number; max_weight_bps: number };
  fees: { fee_bps: number; slippage_bps: number; min_notional_quote_units: string };
  warmup_bars?: number;
};

type Batch = { type: 'batch'; seq: number; t: number; bars: Bar[]; fills: unknown[]; account: Account };

type Order =
  | { side: 'buy'; client_id: string; symbol: string; notional_quote_units: string; max_slippage_bps: number }
  | { side: 'sell'; client_id: string; symbol: string; qty: string; max_slippage_bps: number };

// ---------------------------------------------------------------------------
// Tunables. The final window is three days of hourly bars, so horizons are
// hours, not weeks: a 6/12/24h blend reacts inside the window while still
// ignoring single-bar noise. Fees plus modelled slippage cost roughly 15 bps
// a side, which is why rebalancing waits for a real drift instead of chasing
// every wiggle.

const SLIPPAGE_CAP_BPS = 90; // generous enough to fill, tight enough to refuse a gap
const MAX_LEADERS = 4; // concentration: at most four names carry the book
const WEIGHT_CEILING = 0.24; // stay a shade under the 25% per-symbol cap
const REBALANCE_EVERY = 8; // bars between scheduled rebalances
const DRIFT_BAND = 0.04; // ignore weight drift under 4% of equity
const STOP_LOSS = -0.035; // cut a position down 3.5% from its entry cost
const TRAIL_ARM = 0.07; // once up 7%, a fading 6h trend halves the position
const MIN_TRADE_FRACTION = 0.01; // never bother with trades under 1% of equity
const FIRST_TRADE_BAR = 2; // need a couple of closes before any signal exists

// ---------------------------------------------------------------------------
// Per-symbol memory: the close history (as plain numbers, ratios are all the
// strategy needs), two exponential averages, and the highest close of the
// last day, which together describe trend, stretch, and damage.

class SymbolMemory {
  closes: number[] = [];
  fastEma = 0;
  slowEma = 0;

  readonly meta: HelloSymbol;

  constructor(meta: HelloSymbol) {
    this.meta = meta;
  }

  observe(closeUnits: bigint): void {
    const price = Number(closeUnits) / 10 ** this.meta.price_scale;
    if (!(price > 0)) return;
    this.closes.push(price);
    if (this.closes.length > 96) this.closes.shift();
    const fastK = 2 / (6 + 1);
    const slowK = 2 / (18 + 1);
    this.fastEma = this.fastEma === 0 ? price : this.fastEma + fastK * (price - this.fastEma);
    this.slowEma = this.slowEma === 0 ? price : this.slowEma + slowK * (price - this.slowEma);
  }

  get last(): number {
    return this.closes.length === 0 ? 0 : this.closes[this.closes.length - 1]!;
  }

  // Return over the last `hours` bars, or since the first close when the
  // history is still shorter than that. Null before two closes exist.
  returnOver(hours: number): number | null {
    const n = this.closes.length;
    if (n < 2) return null;
    const back = Math.min(hours, n - 1);
    const then = this.closes[n - 1 - back]!;
    return then > 0 ? this.last / then - 1 : null;
  }

  // Hourly volatility: the standard deviation of the last day's log returns.
  volatility(): number {
    const window = this.closes.slice(-25);
    if (window.length < 4) return 0.006;
    const rets: number[] = [];
    for (let i = 1; i < window.length; i++) rets.push(Math.log(window[i]! / window[i - 1]!));
    const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
    const variance = rets.reduce((a, b) => a + (b - mean) ** 2, 0) / rets.length;
    return Math.max(Math.sqrt(variance), 0.0015);
  }

  // How far below the last day's highest close the price sits (0 at the top).
  drawdownFromHigh(): number {
    const window = this.closes.slice(-24);
    if (window.length === 0) return 0;
    const high = Math.max(...window);
    return high > 0 ? this.last / high - 1 : 0;
  }

  // The ranking score: a horizon-blended return, damped when the fast average
  // has rolled under the slow one, scaled by volatility so a calm riser beats
  // a violent one with the same raw gain, and penalised for sitting far below
  // its recent high (a falling knife can still show a positive 24h return).
  score(): number | null {
    const r6 = this.returnOver(6);
    const r12 = this.returnOver(12);
    const r24 = this.returnOver(24);
    if (r6 === null || r12 === null || r24 === null) return null;
    let blended = 0.45 * r6 + 0.35 * r12 + 0.2 * r24;
    if (this.fastEma < this.slowEma) blended -= 0.35 * Math.abs(blended) + 0.002;
    const stretch = Math.min(0, this.drawdownFromHigh() + 0.03); // only beyond -3%
    return (blended + 0.6 * stretch) / (this.volatility() + 0.004);
  }
}

// ---------------------------------------------------------------------------
// The book: cash, equity, and held quantities exactly as the harness reports
// them each batch, plus each position's entry cost for the stop-loss rule.

class Book {
  cash = 0n;
  equity = 0n;
  held = new Map<string, { qty: bigint; cost: bigint }>();

  apply(account: Account): void {
    this.cash = BigInt(account.cash_quote_units);
    this.equity = BigInt(account.equity_quote_units);
    this.held.clear();
    for (const p of account.positions) {
      this.held.set(p.symbol, { qty: BigInt(p.qty), cost: BigInt(p.cost_quote_units) });
    }
  }

  // Current market value of a held position, in quote units.
  valueOf(symbol: string, memory: SymbolMemory): bigint {
    const position = this.held.get(symbol);
    if (!position || position.qty === 0n || memory.last === 0) return 0n;
    const units = Number(position.qty) / 10 ** memory.meta.qty_scale;
    return BigInt(Math.floor(units * memory.last * 1_000_000));
  }
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

// Total exposure as a fraction of equity, from the median symbol's 12h
// return. A rising tape earns near-full investment; a falling one earns
// mostly cash, because cash alone already beats a fully invested baseline
// there. The floor keeps a small stake in the leaders so a sharp reversal is
// not watched entirely from the sidelines.
function exposureFor(medianReturn12: number): number {
  if (medianReturn12 > 0.008) return 0.92;
  if (medianReturn12 > 0.002) return 0.8;
  if (medianReturn12 > -0.002) return 0.55;
  if (medianReturn12 > -0.008) return 0.3;
  if (medianReturn12 > -0.02) return 0.15;
  return 0.06;
}

// ---------------------------------------------------------------------------
// Desired weights: the leaders share the exposure budget in proportion to
// their scores, with a volatility tilt (calmer names carry more), each
// capped at the weight ceiling and the overflow handed to the next leader.
// A symbol only qualifies with a positive score and a positive 6h return:
// in a falling tape the book would rather hold cash than the least-bad
// faller, except for the small exposure floor, which goes to the two
// highest-ranked names even when their scores are merely the least negative.

function desiredWeights(
  ranked: { symbol: string; score: number; memory: SymbolMemory }[],
  exposure: number,
): Map<string, number> {
  const weights = new Map<string, number>();
  const qualified = ranked.filter(
    (r) =>
      r.score > 0.25 &&
      (r.memory.returnOver(6) ?? -1) > 0.002 &&
      (r.memory.returnOver(12) ?? -1) > 0 &&
      r.memory.fastEma > r.memory.slowEma,
  );
  // With no qualified leader, keep only a small probe stake in the two
  // least-bad names: enough activity to clear the minimum-trades bar and to
  // notice a reversal, small enough that cash does the defensive work.
  const probing = qualified.length === 0;
  const picks = (probing ? ranked.slice(0, 2) : qualified).slice(0, MAX_LEADERS);
  if (picks.length === 0 || exposure <= 0) return weights;
  if (probing) exposure = Math.min(exposure, 0.08);

  const raw = picks.map((pick) => {
    const strength = Math.max(pick.score, 0.05);
    return strength / (pick.memory.volatility() + 0.004);
  });
  // A violent name earns a smaller ceiling than a calm one: at 1% hourly
  // volatility the cap halves, so one memecoin cannot dominate the loss.
  const ceilings = picks.map((pick) =>
    Math.min(WEIGHT_CEILING, WEIGHT_CEILING * (0.005 / Math.max(pick.memory.volatility(), 0.005))),
  );
  const rawTotal = raw.reduce((a, b) => a + b, 0);
  let remaining = exposure;
  const open = new Set(picks.map((_, i) => i));
  // Water-filling: assign proportionally, pin anyone over the ceiling, then
  // redistribute what is left among the rest until nobody exceeds it.
  while (open.size > 0 && remaining > 0.0001) {
    const openRaw = [...open].reduce((sum, i) => sum + raw[i]!, 0);
    let pinnedAny = false;
    for (const i of [...open]) {
      const share = (remaining * raw[i]!) / openRaw;
      if (share >= ceilings[i]!) {
        weights.set(picks[i]!.symbol, ceilings[i]!);
        remaining -= ceilings[i]!;
        open.delete(i);
        pinnedAny = true;
      }
    }
    if (!pinnedAny) {
      for (const i of open) weights.set(picks[i]!.symbol, (remaining * raw[i]!) / openRaw);
      remaining = 0;
    }
  }
  return weights;
}

// ---------------------------------------------------------------------------
// One decision per batch. Risk exits (stop-loss, trailing fade) are checked
// every bar; the full rebalance runs on a schedule and whenever the book is
// empty but should not be. Sells are issued before buys are sized, and buys
// are limited to cash already on hand, since a sell's proceeds only land at
// the next open: a rotation therefore completes over two bars, which is a
// fair price for never over-committing cash.

class PolarNight {
  private memories = new Map<string, SymbolMemory>();
  private book = new Book();
  private warmupBars = 0;
  private orderCounter = 0;
  private lastRebalanceSeq = -100;
  private cooledUntil = new Map<string, number>(); // symbol -> seq when a stop-lossed name may return

  private hello: Hello;

  constructor(hello: Hello) {
    this.hello = hello;
    this.warmupBars = hello.warmup_bars ?? 0;
    for (const meta of hello.symbols) this.memories.set(meta.symbol, new SymbolMemory(meta));
    this.book.cash = BigInt(hello.capital.quote_units);
    this.book.equity = this.book.cash;
  }

  private nextId(): string {
    this.orderCounter += 1;
    return `pn${this.orderCounter}`;
  }

  onBatch(batch: Batch): Order[] {
    for (const bar of batch.bars) {
      const memory = this.memories.get(bar.symbol);
      if (memory) memory.observe(BigInt(bar.c));
    }
    this.book.apply(batch.account);

    const seq = batch.seq;
    if (seq < this.warmupBars) return [];
    const tradedBars = seq - this.warmupBars;
    if (tradedBars < FIRST_TRADE_BAR) return [];
    if (this.book.equity <= 0n) return [];

    const equity = Number(this.book.equity);
    const orders: Order[] = [];
    const soldThisBar = new Set<string>();

    // Risk exits first, every bar, regardless of the rebalance schedule.
    for (const [symbol, position] of this.book.held) {
      const memory = this.memories.get(symbol);
      if (!memory || position.qty === 0n || position.cost === 0n) continue;
      const value = this.book.valueOf(symbol, memory);
      const gain = Number(value) / Number(position.cost) - 1;
      const fading = (memory.returnOver(6) ?? 0) < -0.004 && memory.fastEma < memory.slowEma;
      if (gain <= STOP_LOSS) {
        orders.push({ side: 'sell', client_id: this.nextId(), symbol, qty: position.qty.toString(), max_slippage_bps: SLIPPAGE_CAP_BPS });
        soldThisBar.add(symbol);
        this.cooledUntil.set(symbol, seq + 12); // no revenge re-entry for half a day
      } else if (gain >= TRAIL_ARM && fading) {
        const half = position.qty / 2n;
        if (half > 0n) {
          orders.push({ side: 'sell', client_id: this.nextId(), symbol, qty: half.toString(), max_slippage_bps: SLIPPAGE_CAP_BPS });
          soldThisBar.add(symbol);
        }
      }
    }

    const bookEmpty = [...this.book.held.values()].every((p) => p.qty === 0n);
    const scheduled = seq - this.lastRebalanceSeq >= REBALANCE_EVERY;
    if (!scheduled && !bookEmpty) return orders.slice(0, this.hello.caps.max_orders_per_bar);
    this.lastRebalanceSeq = seq;

    // Rank the universe, skipping names still cooling off after a stop.
    const ranked: { symbol: string; score: number; memory: SymbolMemory }[] = [];
    const medianInputs: number[] = [];
    for (const [symbol, memory] of this.memories) {
      const r12 = memory.returnOver(12);
      if (r12 !== null) medianInputs.push(r12);
      const score = memory.score();
      if (score === null) continue;
      if ((this.cooledUntil.get(symbol) ?? -1) > seq) continue;
      ranked.push({ symbol, score, memory });
    }
    ranked.sort((a, b) => b.score - a.score);
    const exposure = exposureFor(median(medianInputs));
    const target = desiredWeights(ranked, exposure);

    // Trim or exit anything above its target by more than the drift band.
    for (const [symbol, position] of this.book.held) {
      if (soldThisBar.has(symbol) || position.qty === 0n) continue;
      const memory = this.memories.get(symbol);
      if (!memory) continue;
      const currentWeight = Number(this.book.valueOf(symbol, memory)) / equity;
      const targetWeight = target.get(symbol) ?? 0;
      const excess = currentWeight - targetWeight;
      if (excess <= DRIFT_BAND) continue;
      const fractionToSell = Math.min(1, excess / Math.max(currentWeight, 0.0001));
      const qty = BigInt(Math.floor(Number(position.qty) * fractionToSell));
      if (qty <= 0n) continue;
      orders.push({ side: 'sell', client_id: this.nextId(), symbol, qty: qty.toString(), max_slippage_bps: SLIPPAGE_CAP_BPS });
      soldThisBar.add(symbol);
    }

    // Buys, sized against cash on hand only. A name sold this bar is not
    // rebought in the same reply; the next scheduled pass can restore it.
    let cashLeft = this.book.cash;
    const minTrade = BigInt(Math.floor(equity * MIN_TRADE_FRACTION));
    for (const [symbol, targetWeight] of target) {
      if (soldThisBar.has(symbol)) continue;
      const memory = this.memories.get(symbol);
      if (!memory) continue;
      const currentWeight = Number(this.book.valueOf(symbol, memory)) / equity;
      const shortfall = targetWeight - currentWeight;
      if (shortfall <= DRIFT_BAND && currentWeight > 0) continue;
      if (shortfall <= 0) continue;
      let spend = BigInt(Math.floor(equity * shortfall));
      // Respect the per-symbol cap with a small safety margin for the
      // price move between decision and fill.
      const capRoom = BigInt(Math.floor(equity * (WEIGHT_CEILING + 0.004))) - this.book.valueOf(symbol, memory);
      if (spend > capRoom) spend = capRoom;
      if (spend > cashLeft) spend = cashLeft;
      if (spend < minTrade) continue;
      orders.push({ side: 'buy', client_id: this.nextId(), symbol, notional_quote_units: spend.toString(), max_slippage_bps: SLIPPAGE_CAP_BPS });
      cashLeft -= spend;
    }

    return orders.slice(0, this.hello.caps.max_orders_per_bar);
  }
}

// ---------------------------------------------------------------------------
// The wire loop: hello builds the bot, each batch gets exactly one reply
// echoing its seq, done ends the run. Malformed input is a hard failure
// rather than a silent guess, so a protocol surprise shows up loudly.

async function main(): Promise<void> {
  const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
  let bot: PolarNight | null = null;
  for await (const line of lines) {
    if (line.trim() === '') continue;
    const message = JSON.parse(line) as { type?: string };
    if (message.type === 'hello') {
      bot = new PolarNight(message as unknown as Hello);
    } else if (message.type === 'batch') {
      if (!bot) throw new Error('batch before hello');
      const batch = message as unknown as Batch;
      const orders = bot.onBatch(batch);
      process.stdout.write(`${JSON.stringify({ type: 'reply', seq: batch.seq, orders })}\n`);
    } else if (message.type === 'done') {
      lines.close();
      process.stdin.destroy();
      return;
    } else {
      throw new Error(`unknown message type: ${String(message.type)}`);
    }
  }
}

await main();
