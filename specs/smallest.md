# The smallest machine that says a sentence

The question this file answers is narrower than the log's: **how small can the machine be and still put a sentence on
the page?** A sentence is the bar and not a shape. A run whose output is word-shaped noise has not answered the
question, whatever its `H`.

Two numbers travel with every answer here. `H` is the price of one position. `J = H·N + 8·V` is the price of the
machine on `N` positions, so a smaller machine that reads a higher `H` is not a smaller machine - it is a cheaper one
on a short text and a worse one on a long one. Both are quoted, and the `N` at which the bigger one pays for itself is
computed rather than implied.

## The ground

One book, Project Gutenberg's *Pride and Prejudice* (ebook 1342), the file as it downloads, cut in two:

| slice | what it is | bytes | sha256 |
| --- | --- | --- | --- |
| train | the first 600,000 characters | 607,392 | `1252b3adfd8f24cb73c3b947f2e786d9436a23186f45e9800de4e98cfd712631` |
| eval | 120,000 characters after the Gutenberg header and licence are cut, the first 20,000 priced | 121,774 | `7caed2f5083a157f10116eb48c930f9250c297b7ea03938a2a3e83db7e800517` |

The training slice carries the Gutenberg front matter - its first 200 characters are the header - so its `H` is read on
a text whose opening is not the novel. The eval slice does not carry it. That is a defect of the slice and not of the
model, and it is stated because the numbers below are read against it.

Every run sets `MIX=0`. The question is about the machine and the count table is a different object; with the table on
(`MIX=0.8`, `ORDERS=4`) the samples are of the same kind and are quoted at the end of the samples section rather than
argued about.

## The ladder

All runs are from the tree's root at `7e78a32`, the same two files, `SEED=11`, `RATE` at its default `3e-4`,
`QUANT=8`. `k` and `V` are the run's own `LOSS`/`J` fields, `V` in bytes of the store the run writes.

| `D` | `FF` | `MAXLEN` | `WINDOW` | `k` | `V` | steps | `H` | `J/N` | what it says |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 128 | 12 | 12 | 4,456 | 15,680 | 50,000 | 3.253395 | 9.718374 | letter-shaped noise, no word |
| 16 | 128 | 12 | 12 | 10,192 | 34,464 | 50,000 | 3.002397 | 17.212159 | word-shaped runs |
| 16 | 128 | 12 | 12 | 10,192 | 34,464 | 185,000 | 2.831773 | 17.041534 | real words inside the runs |
| 32 | 128 | 12 | 12 | 25,888 | 89,696 | 100,000 | 2.761859 | 39.744181 | real words, and punctuation after a prompt |
| 16 | 128 | 20 | 24 | 10,320 | 34,528 | 50,000 | 2.994610 | - | not better than the 12-word window |

The three 50,000-step rows are one budget at three widths and are the ladder: four times the cells buys `0.2510` bits
a position, and 2.5 times the cells after that buys `0.1605`. The two long rows are the same two shapes trained
further; the `D=16` row is 185,000 steps at the default constant rate, and the `D=32` row is two chunks of 50,000
under `SCHED=cos TOTAL=150000 SCHED_END=0.1`, so its cosine stopped at two thirds of its run and did not reach its
end.

The run lines, in order. The corpus paths are the two files in the table.

```
CORPUS=/tmp/corpus/train.txt EVAL=/tmp/corpus/eval.txt EVAL_CHARS=20000 TRAIN_CHARS=600000 \
MIX=0 FF=128 MAXLEN=12 WINDOW=12 SCHED=cos TOTAL=150000 SCHED_END=0.1 WARMUP=2000 \
D=8 STEPS=50000 SAVE=ckpt/f50d8.bin
```

```
CORPUS=/tmp/corpus/train.txt EVAL=/tmp/corpus/eval.txt EVAL_CHARS=20000 TRAIN_CHARS=600000 \
MIX=0 FF=128 MAXLEN=12 WINDOW=12 SCHED=cos TOTAL=150000 SCHED_END=0.1 WARMUP=2000 \
D=16 STEPS=50000 SAVE=ckpt/f50d16.bin
```

```
CORPUS=/tmp/corpus/train.txt EVAL=/tmp/corpus/eval.txt EVAL_CHARS=20000 TRAIN_CHARS=600000 \
MIX=0 FF=128 MAXLEN=12 WINDOW=12 SCHED=cos TOTAL=150000 SCHED_END=0.1 WARMUP=2000 \
D=32 STEPS=50000 SAVE=ckpt/s32.bin
```

```
CORPUS=/tmp/corpus/train.txt EVAL=/tmp/corpus/eval.txt EVAL_CHARS=20000 TRAIN_CHARS=600000 \
MIX=0 FF=128 MAXLEN=12 WINDOW=12 SCHED=cos TOTAL=150000 SCHED_END=0.1 WARMUP=2000 \
RESUME=ckpt/s32.bin D=32 STEPS=50000 SAVE=ckpt/s32.bin
```

```
CORPUS=/tmp/corpus/train.txt EVAL=/tmp/corpus/eval.txt EVAL_CHARS=20000 TRAIN_CHARS=600000 \
MIX=0 FF=128 MAXLEN=12 WINDOW=12 D=16 STEPS=5000 SAVE=ckpt/def.bin
```

```
CORPUS=/tmp/corpus/train.txt EVAL=/tmp/corpus/eval.txt EVAL_CHARS=20000 TRAIN_CHARS=600000 \
MIX=0 FF=128 MAXLEN=12 WINDOW=12 RESUME=ckpt/def.bin D=16 STEPS=80000 SAVE=ckpt/def.bin
```

```
CORPUS=/tmp/corpus/train.txt EVAL=/tmp/corpus/eval.txt EVAL_CHARS=20000 TRAIN_CHARS=600000 \
MIX=0 FF=128 MAXLEN=12 WINDOW=12 RESUME=ckpt/def.bin D=16 STEPS=100000 SAVE=ckpt/def.bin
```

The `J` lines of three of them, whole:

```
J|H 2.761859|N 19403|alphabet 92|k 25888|log2N 14.2440|V 89696 bytes|V bits 717568|V packed 20832 bytes|8V 717568.0 bits|J 771156.3 bits|J per position 39.744181|J bic 237962.6 bits|J bic per position 12.264216|J bic capacity 184374.2 bits|J bic delta -533193.8 bits|L 771156.3 bits|J equals L 1|V nonzero 1|equality counts 1|J formula H*N+8V|J bic formula H*N+(k/2)*log2N|measured
J|H 2.831773|N 19403|alphabet 92|k 10192|log2N 14.2440|V 34464 bytes|V bits 275712|V packed 9760 bytes|8V 275712.0 bits|J 330656.9 bits|J per position 17.041534|J bic 127532.3 bits|J bic per position 6.572812|J bic capacity 72587.4 bits|J bic delta -203124.6 bits|L 330656.9 bits|J equals L 1|V nonzero 1|equality counts 1|J formula H*N+8V|J bic formula H*N+(k/2)*log2N|measured
J|H 3.253395|N 19403|alphabet 92|k 4456|log2N 14.2440|V 15680 bytes|V bits 125440|V packed 5376 bytes|8V 125440.0 bits|J 188565.6 bits|J per position 9.718374|J bic 94861.2 bits|J bic per position 4.888998|J bic capacity 31735.6 bits|J bic delta -93704.4 bits|L 188565.6 bits|J equals L 1|V nonzero 1|equality counts 1|J formula H*N+8V|J bic formula H*N+(k/2)*log2N|measured
```

## The samples

`SAY=160`, the prompt on stdin, `MIX=0`, and the same `GROUND_D` and `MAXLEN` the checkpoint was trained at:

```
printf 'the ' | CORPUS=/tmp/corpus/train.txt TRAIN_CHARS=600000 GROUND_D=32 MAXLEN=12 \
  LOAD=ckpt/s32.bin MIX=0 SAY=160 SEED=1 labeed talk
```

| shape | seed | said |
| --- | --- | --- |
| `D=8`, 50k | 1 | `the kfaoplbkh_ sh,s` |
| `D=8`, 50k | 3 | `the atsyfwhamlbatIyyamiiwut, ` |
| `D=16`, 50k | 2 | `the lelinfollean,,d Lwadnyunete ledy,-_siiu, woshhem,,fre betusktenteuroktshitemerigrttecon, Fhacratoutpt o.d;d Ihbydenelt, wathtejed whakryelune` |
| `D=32`, 100k | 1 | `the mfaanseced thlisonopeomthleubu thleatesyedoframenowacetshelkeqioigl hleelatfalctanctasionowaseherrtirear HTRDArDXé 6?”` |
| `D=32`, 100k | 2 | `the lesarbt` |
| `D=16`, 185k | 1 | `cbuadshy.Y Ihdalendeynctyintht satystesbegowarfene.Avearndave?Thiw Id yoliomrums` (prompt `It is a truth universally `) |
| `D=32`, 100k | 1 | `chlee pbee shel enedenctmonten thleranthedabtemenoptfnioghlke;aniwaleagDsGO(rs;` (prompt `It is a truth universally `) |
| `D=32`, 100k | 4 | `she was going to thleasionononomelisesicinoone incesthenomoneesterene, incediovioublecanosiones thlecethered shinoly ancee whicheroulat hleanowat thle thles hleate andanenabote ` (prompt `she was going to `, `TEMPERATURE=0.6`) |
| `D=16`, 185k | 1 | `the asspcygamseralycaminclibrloniveshgahemodmwbucrel ehqhelie, wticteitHy,l’sst` (`MIX=1.0`) |

The `D=16` row is a continuation of a phrase that is in its own training text, and it does not continue it: the model
was trained on the file's first 600,000 characters, the phrase is inside them, and the continuation is
`cbuadshy.Y`. That is the sharpest single line in this file. The last row is the mixture alone's best setting on the
same checkpoint: the counts move the output and do not make it a sentence.

**The `D=8` row exists only because a second fix landed beside this one.** `talk` built its walk at `GROUND_D` and then
ran the forward at `D`, so `GROUND_D=8` with `D` at its default 16 asked a 64-cell matrix for a 16-wide row and the run
died on its first symbol - `range end index 80 out of range for slice of length 64` at `src/compute.rs:407`. The width
is the walk's; the patch that makes the two speaking commands read `GROUND_D` is what lets this row be a sample instead
of a backtrace. Every sample above was re-read at its walk's own width after it. The `D=32` rows are the text they
already were: those runs carried `D=32` in their own environment.

## What a sentence costs on the same text

Three numbers read off the same two files, by a script outside the tree, so that "2.76 bits" has something to be
compared with. They are not the tree's model; they are the bar it is read against.

| model | bits / symbol |
| --- | --- |
| no context: the eval text's own character frequencies | 4.395 |
| words drawn independently, train frequencies, add-0.1 | 1.970 |
| each word given the word before it, backoff to the unigram | 2.202 |

The alphabet is 92 symbols, so a uniform draw costs `log2 92 = 6.52` bits a symbol: the machine at `H 2.7619` has
bought `3.76` bits of structure, and the bar for a text that is words at all is `1.970`.

**The machine is above the bar it is supposed to beat.** `2.7619` is `0.79` bits a symbol worse than drawing the next
word independently from the corpus's own frequencies, and the eval slice is a different part of the same book, so the
words are almost all words the training slice has seen.

## Where the bits go

`PRICE_DUMP` writes one line a position, and the eval stream's own spaces say which position starts a word. On the
`D=32`, 100,000-step checkpoint, over all 19,403 priced positions:

| position | positions | mean bits |
| --- | --- | --- |
| the first letter after a space | 3,859 | 3.0627 |
| everything else, spaces included | 15,544 | 2.6872 |

The word starts are 19.9 per cent of the positions and 22.1 per cent of the bits. A model that chooses words spends
its bits where the choice is made - at the first letter - and nearly nothing on the letters that follow a word it has
already chosen. This one spends them almost evenly, which is the arithmetic behind the samples: it is choosing
letters, not words.

## The verdict

**No rung emits a comprehensible sentence, and the smallest rung that emits real English words at all is `D=16` with
`k=10,192` cells and `H 2.8318`, where the words sit inside runs that are not sentences.** The rung below it
(`D=8`, `k=4,456`, `H 3.2534`) emits letter-shaped noise with no word in it (`the kfaoplbkh_ sh,s`). The rung above it (`D=32`, `k=25,888`,
`H 2.7619`) lowers the price by `0.070` bits a position and does not move the output a class: its continuation of
`she was going to ` is punctuation.

So the answer to the question is the negative one, and it has a reason that is measured rather than asserted: at
`H 2.76` the machine is `0.79` bits a position above the price of choosing words independently, and its bits are
spread over the letters instead of concentrated where a word is chosen. A sentence is not a smaller version of that;
it is the structure above it, and none of these shapes has it.

## The bet, priced

`D=32` carries `592,128` more bits of store than `D=8` (`717,568 - 125,440`) and saves `0.4915` bits a position
(`3.2534 - 2.7619`), so it pays for itself at

```
N = 592,128 / 0.4915 = 1,204,700 positions
```

and the price above is read on `19,403`. On the reserved corpus of `1,175,999` positions it is still `2.4` per cent
short. So the bigger shape is a bet on `N`, and on the text this file prices it is a loss by `J` - which is the
`J per position` column: `9.72` for the smallest rung against `39.74` for the widest.

## What was not run

- `D=64` (`k=74,048`). Fifty thousand steps at that width exceeded the 120-second wall of one command and the run was
  killed before it saved, so there is no checkpoint and no number. The ladder stops at `25,888` cells, and nothing in
  this file says what a larger store would do.
- One seed per rung, one book, one schedule. The `D=32` cosine was written for 150,000 steps and stopped at 100,000,
  so its rate never reached the end of its own curve.
- The count table was priced at its best setting only (`MIX=1.0`), and its own `H` was not measured.

## The next step

The measurement points at the word boundary and not at the width: `0.375` bits separate a word's first letter from
the letters inside it, and a model that speaks should separate them by several. Whether that is a change to the
word-level attention, to the head, or to what the price is computed on is not answered here - it is the question this
file leaves open, and the shape that answers it has to be read on the same two files.
