# The variables the run reads, priced by the tree

`cargo run --release --bin hier matrix` — A 28 · D 16 · MAXLEN 36 · k 8528 cell · k active 8016 cell · V 68224 byte

The line that built it, so the file is re-runnable: 

```
ALPHABET=28 D=16 FF=128 MAXLEN=36 CONV=0 GATE=0 SHARE=0 LAYERS=1 RELBIAS=0 SPAN=12 JEPA=0 LAMBDA=0
```

The price, once: `V = 8·loose_cells + packed_values + packed_scales = 8·8528 + 0 + 0 = 68224 byte`, which is `Weights::store_bytes` — the field `J = H*N + 8*V` is charged on. A quantized field is `6` bits a cell plus a `64`-bit scale a group, and the shape path is priced before a quantizer runs.

The probe: a count one higher, a real that is zero set to `1` and any other real doubled, anything else `1`. Each row is a child process, so a key behind a `OnceLock` is read fresh.

| key | now | probe | Δk cell | Δk active cell | ΔV byte | price |
| --- | --- | --- | --- | --- | --- | --- |
| `LAYERS` | `1` | `2` | +4240 | +4240 | +33920 | 8 B/cell |
| `SHARE` | `0` | `1` | -1024 | -1024 | -8192 | 8 B/cell |
| `D` | `16` | `17` | +712 | +646 | +5696 | 8 B/cell |
| `GATE` | `0` | `1` | +256 | +256 | +2048 | 8 B/cell |
| `CONV` | `0` | `1` | +48 | +48 | +384 | 8 B/cell |
| `FF` | `128` | `129` | +33 | +33 | +264 | 8 B/cell |
| `ALPHABET` | `28` | `29` | +32 | +32 | +256 | 8 B/cell |
| `MAXLEN` | `36` | `37` | +16 | +16 | +128 | 8 B/cell |
| `RELBIAS` | `0` | `1` | +13 | +13 | +104 | 8 B/cell |
| `JEPA` | `0` | `1` | 0 | +256 | 0 | 8 B/cell |
| `LAMBDA` | `0.0` | `1` | 0 | +256 | 0 | 8 B/cell |
| `AGREE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `ALLOCS` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `ALPHA` | `0.15` | `0.3` | 0 | 0 | 0 | 8 B/cell |
| `ALPHABET_FILE` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `BATCH` | `1` | `2` | 0 | 0 | 0 | 8 B/cell |
| `BLOCK` | `16` | `17` | 0 | 0 | 0 | 8 B/cell |
| `BLOCKS` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `BOOTS` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CALIB_CHARS` | `4000` | `4001` | 0 | 0 | 0 | 8 B/cell |
| `CALLS` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CAL_DUMP` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CHARMASK` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CLIP` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CONF` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CORPUS` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `COUNTCUT` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `COUNTDUMP` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CURVE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CUT` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CYCLE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CYCLE_SEED` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `CYCLE_STARTS` | `1000` | `1001` | 0 | 0 | 0 | 8 B/cell |
| `DECAY` | `0.01` | `0.02` | 0 | 0 | 0 | 8 B/cell |
| `DESTINY_T` | `0.01` | `0.02` | 0 | 0 | 0 | 8 B/cell |
| `DIAG` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `ENTRY_BITS` | `26.0` | `52` | 0 | 0 | 0 | 8 B/cell |
| `ESCAPE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `EVAL` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `EVAL_AT` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `EVAL_CHARS` | `20000` | `20001` | 0 | 0 | 0 | 8 B/cell |
| `EVAL_CHUNK` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `EVAL_OUT` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `EVAL_WARM` | `8` | `9` | 0 | 0 | 0 | 8 B/cell |
| `EXCLMODE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `FFSTAT` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `FOLD` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `FROZENCOUNTER` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `GIT_COMMIT` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `GRADCHECK` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `GROUND_D` | `20` | `21` | 0 | 0 | 0 | 8 B/cell |
| `HALF` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `HALLUC` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `HEADOUT` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `HISTO` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `JEPA_DIST` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `JEPA_RATIO` | `0.10` | `0.2` | 0 | 0 | 0 | 8 B/cell |
| `JEPA_SHUFFLE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `K` | `1` | `2` | 0 | 0 | 0 | 8 B/cell |
| `KEYS_APPLY` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `KEYS_DUMP` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `KEYS_FILE` | `keys.bin` | `1` | 0 | 0 | 0 | 8 B/cell |
| `KEYS_M` | `2` | `3` | 0 | 0 | 0 | 8 B/cell |
| `KEYS_MAX` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `KEYS_SAVE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `KEYS_SPAN` | `3` | `4` | 0 | 0 | 0 | 8 B/cell |
| `KEYS_SPLIT` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `LAMBDANORM` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `LAMBDAWORD` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `LAMORDERS` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `LEAK` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `LOAD` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `LOWRANK` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `LYAP` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `MATP` | `61` | `62` | 0 | 0 | 0 | 8 B/cell |
| `MATSPEC` | `2,4,1,0,3,2,1,-1,-1,1,-1,13,54,18,15` | `1` | 0 | 0 | 0 | 8 B/cell |
| `MIX` | `0.8` | `1.6` | 0 | 0 | 0 | 8 B/cell |
| `MIXALPHA` | `0.001` | `0.002` | 0 | 0 | 0 | 8 B/cell |
| `MIXETA` | `0.2` | `0.4` | 0 | 0 | 0 | 8 B/cell |
| `MIXFORGET` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `MIXGATE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `MIXGATEWIN` | `1024` | `1025` | 0 | 0 | 0 | 8 B/cell |
| `MIXONLINE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `MIXRHO` | `0.999` | `1.998` | 0 | 0 | 0 | 8 B/cell |
| `MIXSTEP` | `0.02` | `0.04` | 0 | 0 | 0 | 8 B/cell |
| `MIXTABLE` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `MIXU` | `0.2` | `0.4` | 0 | 0 | 0 | 8 B/cell |
| `ORDERS` | `4` | `5` | 0 | 0 | 0 | 8 B/cell |
| `ORDONLINE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `PAIRS` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `PERTURB` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `PERTURB_IN` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `PRECISE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `PRICE_DUMP` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `PRICE_WORDS` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `PROFILE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `PRUNE` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `QUANT` | `8` | `9` | 0 | 0 | 0 | 8 B/cell |
| `QUANT_GRAN` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `QUANT_SCOPE` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `RATE` | `3e-4` | `0.0006` | 0 | 0 | 0 | 8 B/cell |
| `RESUME` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `ROWPROBE` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `SAVE` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `SAY` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `SCHED` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `SCHED_END` | `0.1` | `0.2` | 0 | 0 | 0 | 8 B/cell |
| `SEED` | `11` | `12` | 0 | 0 | 0 | 8 B/cell |
| `SENS` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `SHAPE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `SLOTSLOG` | `20` | `21` | 0 | 0 | 0 | 8 B/cell |
| `SOLVE` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `SOLVE_TARGET` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `SOLVE_WORDS` | `20000` | `20001` | 0 | 0 | 0 | 8 B/cell |
| `SPACEWORD` | `1` | `2` | 0 | 0 | 0 | 8 B/cell |
| `SPAN` | `12` | `13` | 0 | 0 | 0 | 8 B/cell |
| `STEPS` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `TEMPERATURE` | `1.2` | `2.4` | 0 | 0 | 0 | 8 B/cell |
| `TIE` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `TIEAVG` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `TOPN` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `TOTAL` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `TRAIN_CHARS` | `4000000` | `4000001` | 0 | 0 | 0 | 8 B/cell |
| `TRAIN_OUT` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `UNKNOWN` | `1` | `2` | 0 | 0 | 0 | 8 B/cell |
| `VOLUME` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `WARMUP` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `WEIGHTPRICE` | `` | `1` | 0 | 0 | 0 | 8 B/cell |
| `WEIGHTWINDOW` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `WINDOW` | `8` | `9` | 0 | 0 | 0 | 8 B/cell |
| `WR` | `0` | `1` | 0 | 0 | 0 | 8 B/cell |
| `ZEROS` | `` | `1` | 0 | 0 | 0 | 8 B/cell |

A key that is only read behind another key's switch prints a zero here, because this table moves one key at a time: `SPAN` is read only when `RELBIAS` is on, so `SPAN` at `RELBIAS=0` moves nothing and the interaction is not in this table.

A `ΔV` of `0` with a `Δk` of `0` is a key the shape path does not read. It is not a key that does nothing: the price path, the text and the optimiser read keys the shape does not, and this table prices the shape.

## The alphabet, priced

| A | k cell | k active cell | V byte | Δk cell | ΔV byte | 8·ΔV bit | 8·ΔV/N bit a position |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 28 | 8528 | 8016 | 68224 | 0 | 0 | 0 | 0/N |
| 95 | 10672 | 10160 | 85376 | +2144 | +17152 | +137216 | 137216/N |
| 256 | 15824 | 15312 | 126592 | +7296 | +58368 | +466944 | 466944/N |

`8·ΔV` is the store's cost in bits and it is the tree's: `store_bytes` is the field `J = H*N + 8*V` is charged on. It pays for itself when `ΔH > 8·ΔV/N`, so the break-even is `N > 8·ΔV/ΔH` — and `ΔH` is a run's number and `N` is a run's number, so the last column is the division and not its value.
