// pumpfun-sprint-7-bot
// ====================
//
// A deterministic paper-trading bot for fresh pump.fun launches.
//
// The whole strategy fits in three sentences:
//
//   1. Only look at launches that are at most four slots old, where the
//      creator has not bought heavily, only a handful of other wallets
//      have bought, the creator has not sold, and the curve already holds
//      a modest amount of *real* SOL.
//   2. Risk a fixed 0.08 SOL per launch, never more, and never chase a
//      mint twice.
//   3. Leave fast: on a creator sell, after twelve slots, at +18%, or
//      at -10%, whichever happens first.
//
// Determinism is a hard requirement, not a nicety. This file reads no
// clock, rolls no dice, opens no sockets, and consults no environment
// variables. Given the same replay of batches it emits byte-identical
// orders, which is what makes the paper result reproducible and the
// strategy honestly comparable across runs.
//
// One subtlety is worth calling out before the code: pump.fun curves
// carry both virtual and real reserves. The virtual quote reserve starts
// near 30 SOL even when nobody has put a lamport in, so filtering on it
// would wave through empty launches. Every entry decision below uses
// real_quote_reserves. Virtual reserves are used only to mark an open
// position to market for the take-profit / stop-loss check, which is
// exactly what a constant-product curve price is for.

import {
  runBot,
  LAMPORTS_PER_SOL,
  type Batch,
  type BotState,
  type Curve,
  type OrderInput,
  type Pubkey,
} from './vendor/makefun-bot.ts';

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------
//
// All money is handled in lamports as bigint end to end. SOL amounts in
// comments are for humans; the code never touches floating point, so a
// boundary comparison can never wobble because of rounding.

/** Lamports in one SOL, normalised to bigint whatever the SDK exports. */
const ONE_SOL: bigint = BigInt(LAMPORTS_PER_SOL);

/** Fixed stake per entry: 0.08 SOL. Small, flat, never martingaled. */
const STAKE_LAMPORTS: bigint = (ONE_SOL * 8n) / 100n;

/**
 * A creator who buys more than 2 SOL of their own launch is either
 * propping the price up or loading a bag to dump. Either way: skip.
 */
const MAX_CREATOR_BUY_LAMPORTS: bigint = ONE_SOL * 2n;

/**
 * Real-reserve band for entry, inclusive on both ends.
 *
 * Below 0.3 SOL of real quote reserves the launch has essentially no
 * committed money behind it and our own 0.08 SOL would be the market.
 * Above 30 SOL the easy early move is gone and we would be exit
 * liquidity for whoever got in first.
 */
const MIN_REAL_QUOTE_LAMPORTS: bigint = (ONE_SOL * 3n) / 10n; // 0.3 SOL
const MAX_REAL_QUOTE_LAMPORTS: bigint = ONE_SOL * 30n; // 30 SOL

/** Enter only while the launch is at most this many slots old. */
const MAX_ENTRY_AGE_SLOTS = 4;

/**
 * At most this many distinct non-creator buyers before us. Zero buyers
 * can still pass (the reserve band proves real money is in), but a
 * crowd means the slot-0 game is already over.
 */
const MAX_OTHER_BUYERS = 4;

/** Hard time exit: twelve slots after the entry decision, we are out. */
const MAX_HOLD_SLOTS = 12;

/** Take profit once the marked value reaches 118% of cost. */
const TAKE_PROFIT_PERCENT: bigint = 118n;

/** Stop loss once the marked value falls to 90% of cost. */
const STOP_LOSS_PERCENT: bigint = 90n;

/**
 * Forget launch records older than this many slots unless we hold or
 * are trading the mint. Keeps memory flat over a long replay without
 * ever dropping state that an exit decision still needs.
 */
const PRUNE_AFTER_SLOTS = 60;

/**
 * Slippage tolerance in basis points. Buys get 15%: fresh curves move
 * violently and a too-tight cap just means never filling. Sells get
 * 30% because when an exit trigger fires, getting out matters more
 * than squeezing the last lamport.
 */
const BUY_SLIPPAGE_BPS = 1500;
const SELL_SLIPPAGE_BPS = 3000;

// ---------------------------------------------------------------------------
// Per-mint bookkeeping
// ---------------------------------------------------------------------------

/**
 * Everything we remember about one mint.
 *
 * A record is created the first time any event mentions the mint, then
 * enriched as create/trade events arrive. Fields that decide entries
 * start in their most conservative state (unknown creator, unknown
 * creation slot) so a mint we only half-observed cannot sneak through.
 */
interface LaunchRecord {
  /** The token mint this record describes. */
  mint: Pubkey;
  /** Creator wallet from the create event, null until observed. */
  creator: Pubkey | null;
  /** Slot the launch was created in, null until observed. */
  createdSlot: number | null;
  /** Total quote lamports the creator has spent buying their own token. */
  creatorBuyLamports: bigint;
  /** Distinct non-creator wallets seen buying. */
  otherBuyers: Set<Pubkey>;
  /** True once the creator is seen selling. Permanent red flag. */
  creatorSold: boolean;
  /** True once the curve completes (graduates). No fresh entries after. */
  completed: boolean;
  /**
   * True once we have sent (or filled) a buy for this mint. One attempt
   * per mint, ever: re-entering a launch we already traded is how a
   * disciplined bot turns into a revenge trader.
   */
  bought: boolean;
  /** True once we have sent a sell. Guards against duplicate exits. */
  sellSent: boolean;
  /**
   * Slot in which the entry decision was made. The twelve-slot clock
   * runs from the decision, not from the fill, so a slow fill can never
   * extend the holding period.
   */
  entryDecisionSlot: number | null;
}

/** All launch records, keyed by mint, in first-observed order. */
const launches = new Map<Pubkey, LaunchRecord>();

/** Fetch the record for a mint, creating a blank one on first sight. */
function recordFor(mint: Pubkey): LaunchRecord {
  let record = launches.get(mint);
  if (record === undefined) {
    record = {
      mint,
      creator: null,
      createdSlot: null,
      creatorBuyLamports: 0n,
      otherBuyers: new Set<Pubkey>(),
      creatorSold: false,
      completed: false,
      bought: false,
      sellSent: false,
      entryDecisionSlot: null,
    };
    launches.set(mint, record);
  }
  return record;
}

// ---------------------------------------------------------------------------
// Event observation
// ---------------------------------------------------------------------------

/**
 * The fields of a chain event that this strategy reads. The runner may
 * attach more; anything not listed here is deliberately ignored.
 * `quote_amount` is a U64 serialised as a string, parsed with BigInt
 * so large values survive exactly.
 */
interface ObservedEvent {
  event: 'CreateEvent' | 'TradeEvent' | 'CompleteEvent';
  mint: Pubkey;
  creator?: Pubkey;
  user?: Pubkey;
  is_buy?: boolean;
  quote_amount?: string;
  slot?: number;
}

/** Parse a U64 string into bigint, treating garbage as zero. */
function parseQuoteAmount(raw: string | undefined): bigint {
  if (raw === undefined) return 0n;
  try {
    const value = BigInt(raw);
    return value > 0n ? value : 0n;
  } catch {
    // A malformed amount must never take the whole batch down with it.
    return 0n;
  }
}

/** Fold one chain event into the per-mint record it belongs to. */
function observeEvent(rawEvent: unknown, batchSlot: number): void {
  const event = rawEvent as ObservedEvent;
  if (!event || typeof event.mint !== 'string') return;
  const record = recordFor(event.mint);

  switch (event.event) {
    case 'CreateEvent': {
      if (event.creator !== undefined) record.creator = event.creator;
      // Prefer the event's own slot; fall back to the batch slot, which
      // is the slot we first could have seen the launch either way.
      record.createdSlot = typeof event.slot === 'number' ? event.slot : batchSlot;
      break;
    }
    case 'CompleteEvent': {
      record.completed = true;
      break;
    }
    case 'TradeEvent': {
      if (event.user === undefined) break;
      const isCreator = record.creator !== null && event.user === record.creator;
      if (event.is_buy === true) {
        if (isCreator) {
          record.creatorBuyLamports += parseQuoteAmount(event.quote_amount);
        } else {
          record.otherBuyers.add(event.user);
        }
      } else if (event.is_buy === false && isCreator) {
        record.creatorSold = true;
      }
      break;
    }
    default:
      // Unknown event kinds are ignored by design: the strategy only
      // reacts to launches, trades, and completions.
      break;
  }
}

// ---------------------------------------------------------------------------
// Reading runner state
// ---------------------------------------------------------------------------

/** True while an order of the given side for this mint is in flight. */
function hasPendingOrder(state: BotState, mint: Pubkey, side: 'buy' | 'sell'): boolean {
  for (const pending of state.pending.values()) {
    if (pending.order.mint === mint && pending.order.side === side) return true;
  }
  return false;
}

/** True if we hold the mint or have any order in flight for it. */
function isEngaged(state: BotState, mint: Pubkey): boolean {
  return (
    state.positions.has(mint) ||
    hasPendingOrder(state, mint, 'buy') ||
    hasPendingOrder(state, mint, 'sell')
  );
}

/**
 * Mark a token amount to market through the virtual curve:
 * value = tokens * virtual_quote / virtual_token. Integer division
 * truncates toward zero, which slightly understates value; for a
 * take-profit that is conservative and for a stop-loss it errs on the
 * side of leaving early. Both directions are acceptable.
 */
function markedValueLamports(tokenAmount: bigint, curve: Curve): bigint {
  if (tokenAmount <= 0n || curve.virtual_token_reserves <= 0n) return 0n;
  return (tokenAmount * curve.virtual_quote_reserves) / curve.virtual_token_reserves;
}

// ---------------------------------------------------------------------------
// Exit logic
// ---------------------------------------------------------------------------

/** Why a position is being closed; null means keep holding. */
type ExitReason = 'creator-sold' | 'max-hold' | 'take-profit' | 'stop-loss';

/**
 * Decide whether an open position should be closed this batch.
 *
 * Checks run cheapest-and-most-urgent first: a creator sell is the
 * strongest possible signal on a fresh launch, the age cap is absolute,
 * and only then do we bother marking to market. Percentage comparisons
 * are cross-multiplied (value * 100 versus cost * percent) so the
 * decision stays in exact integer arithmetic.
 */
function exitReason(
  record: LaunchRecord,
  batchSlot: number,
  tokenAmount: bigint,
  costLamports: bigint,
  curve: Curve | undefined,
): ExitReason | null {
  if (record.creatorSold) return 'creator-sold';

  if (
    record.entryDecisionSlot !== null &&
    batchSlot - record.entryDecisionSlot >= MAX_HOLD_SLOTS
  ) {
    return 'max-hold';
  }

  if (curve !== undefined && costLamports > 0n) {
    const value = markedValueLamports(tokenAmount, curve);
    if (value * 100n >= costLamports * TAKE_PROFIT_PERCENT) return 'take-profit';
    if (value * 100n <= costLamports * STOP_LOSS_PERCENT) return 'stop-loss';
  }

  return null;
}

/**
 * Build sell orders for every position whose exit trigger has fired.
 * The whole token amount is sold in one order; partial exits would
 * only leave dust riding a curve we have already decided to leave.
 * A mint is sold at most once: the sellSent flag plus the pending-order
 * check together make a duplicate exit impossible.
 */
function planExits(state: BotState, batchSlot: number, orderBudget: number): OrderInput[] {
  const orders: OrderInput[] = [];
  // Sorted mints keep the order of exits stable across replays.
  const heldMints = [...state.positions.keys()].sort();

  for (const mint of heldMints) {
    if (orders.length >= orderBudget) break;
    const position = state.positions.get(mint);
    if (position === undefined || position.token_amount <= 0n) continue;

    const record = recordFor(mint);
    if (record.sellSent) continue;
    if (hasPendingOrder(state, mint, 'sell')) continue;

    const reason = exitReason(
      record,
      batchSlot,
      position.token_amount,
      position.cost_lamports,
      state.curves.get(mint),
    );
    if (reason === null) continue;

    record.sellSent = true;
    orders.push({
      side: 'sell',
      mint,
      token_amount: position.token_amount,
      max_slippage_bps: SELL_SLIPPAGE_BPS,
    });
  }

  return orders;
}

// ---------------------------------------------------------------------------
// Entry logic
// ---------------------------------------------------------------------------

/**
 * The full entry filter. Every condition must hold; they are ordered
 * from cheapest to most state-dependent so the common rejections
 * (already traded, too old, creator misbehaving) cost almost nothing.
 */
function passesEntryFilter(state: BotState, record: LaunchRecord, batchSlot: number): boolean {
  // One attempt per mint, and never while already engaged with it.
  if (record.bought || record.sellSent) return false;
  if (isEngaged(state, record.mint)) return false;

  // Freshness: creation slot must be known and at most four slots back.
  // A negative age means inconsistent data; treat it as not fresh.
  if (record.createdSlot === null) return false;
  const ageSlots = batchSlot - record.createdSlot;
  if (ageSlots < 0 || ageSlots > MAX_ENTRY_AGE_SLOTS) return false;

  // Creator behaviour: known creator, modest own-buy, no selling yet.
  // Requiring a known creator matters: without one we cannot tell the
  // creator's trades from everyone else's, so the other checks would
  // be measuring the wrong thing.
  if (record.creator === null) return false;
  if (record.creatorBuyLamports > MAX_CREATOR_BUY_LAMPORTS) return false;
  if (record.creatorSold) return false;
  if (record.completed) return false;

  // Crowd check: still early enough that few others have bought.
  if (record.otherBuyers.size > MAX_OTHER_BUYERS) return false;

  // Curve check on REAL reserves (see the header note): the launch
  // must hold between 0.3 and 30 SOL of actual quote money, inclusive,
  // and must not have completed.
  const curve = state.curves.get(record.mint);
  if (curve === undefined || curve.complete) return false;
  if (curve.real_quote_reserves < MIN_REAL_QUOTE_LAMPORTS) return false;
  if (curve.real_quote_reserves > MAX_REAL_QUOTE_LAMPORTS) return false;

  // The runner's own per-mint ceiling must accommodate our full stake;
  // a clipped stake would quietly change the risk profile.
  if (STAKE_LAMPORTS > state.maxBuyLamports(record.mint)) return false;

  return true;
}

/**
 * Rank entry candidates deterministically: freshest launch first, then
 * fewest other buyers (quietest curve), then mint string so ties can
 * never depend on map iteration order.
 */
function compareCandidates(a: LaunchRecord, b: LaunchRecord): number {
  const byFreshness = (b.createdSlot ?? 0) - (a.createdSlot ?? 0);
  if (byFreshness !== 0) return byFreshness;
  const byCrowd = a.otherBuyers.size - b.otherBuyers.size;
  if (byCrowd !== 0) return byCrowd;
  if (a.mint < b.mint) return -1;
  if (a.mint > b.mint) return 1;
  return 0;
}

/**
 * Build buy orders from the candidates that pass the filter, honouring
 * three separate budgets: the per-batch order cap (shared with exits,
 * which already spent from it), the open-position cap, and free cash
 * including the transaction fee for every planned buy.
 */
function planEntries(state: BotState, batchSlot: number, orderBudget: number): OrderInput[] {
  const orders: OrderInput[] = [];
  if (orderBudget <= 0) return orders;

  const candidates = [...launches.values()]
    .filter((record) => passesEntryFilter(state, record, batchSlot))
    .sort(compareCandidates);

  const positionCap = state.hello.caps.max_open_positions;
  const alreadyCommitted = state.committedPositionCount();
  const freeCash = state.freeCashLamports();
  const costPerBuy = STAKE_LAMPORTS + state.txFeeLamports();

  for (const record of candidates) {
    if (orders.length >= orderBudget) break;
    if (alreadyCommitted + orders.length >= positionCap) break;
    if (freeCash < costPerBuy * BigInt(orders.length + 1)) break;

    // Mark before pushing: from this instant the mint counts as traded,
    // whatever the fill outcome, and the holding clock starts now.
    record.bought = true;
    record.entryDecisionSlot = batchSlot;
    orders.push({
      side: 'buy',
      mint: record.mint,
      quote_lamports: STAKE_LAMPORTS,
      max_slippage_bps: BUY_SLIPPAGE_BPS,
    });
  }

  return orders;
}

// ---------------------------------------------------------------------------
// Housekeeping
// ---------------------------------------------------------------------------

/**
 * Drop records for launches older than sixty slots that we neither hold
 * nor have orders on. Records for engaged mints are kept however old
 * they get, because exit logic still reads them; a record with an
 * unknown creation slot is kept too, since we cannot prove it is stale.
 */
function pruneStaleLaunches(state: BotState, batchSlot: number): void {
  for (const [mint, record] of launches) {
    if (record.createdSlot === null) continue;
    if (batchSlot - record.createdSlot <= PRUNE_AFTER_SLOTS) continue;
    if (isEngaged(state, mint)) continue;
    launches.delete(mint);
  }
}

// ---------------------------------------------------------------------------
// Batch handler
// ---------------------------------------------------------------------------

/**
 * One batch of chain activity in, one list of orders out.
 *
 * Order of operations matters:
 *   1. Observe events first, so a creator sell in this very batch can
 *      trigger an exit in this very batch.
 *   2. Note buy fills, so a filled mint is marked traded even if the
 *      record somehow missed the original decision.
 *   3. Plan exits before entries, and let exits spend from the shared
 *      per-batch order cap first. Risk reduction always outranks new
 *      risk.
 *   4. Plan entries with whatever order budget remains.
 *   5. Prune stale records last, after every decision has read them.
 */
function onBatch(state: BotState, batch: Batch): OrderInput[] {
  for (const event of batch.events) {
    observeEvent(event, batch.slot);
  }

  for (const fill of batch.fills) {
    if (fill.side === 'buy') {
      recordFor(fill.mint).bought = true;
    }
    if (fill.side === 'sell' && fill.status !== 'filled') {
      // A rejected/failed sell must not block the exit forever: clear
      // sellSent so the exit can be retried. A failed buy stays
      // one-shot; bought is never reset.
      recordFor(fill.mint).sellSent = false;
    }
  }

  const rawOrderCap = state.hello.caps.max_orders_per_batch;
  const orderCap = Number.isFinite(rawOrderCap) ? Math.max(0, Math.floor(rawOrderCap)) : 0;
  const exits = planExits(state, batch.slot, orderCap);
  const entries = planEntries(state, batch.slot, orderCap - exits.length);

  pruneStaleLaunches(state, batch.slot);
  return [...exits, ...entries];
}

// Hand the handler to the runner and let it drive the replay.
await runBot({ onBatch });
