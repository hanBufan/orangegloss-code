# Glossing system of Team Hsiaosuan (Field Matters 2027 shared task)

This is the code behind our entry to the Field Matters 2027 Shared Task on Automatic Interlinear Glossing, described in
"Team Hsiaosuan at the Field Matters 2027 Shared Task: OrangeGloss, Fine-Tuning ByT5 and Qwen on Synthetic Glosses". Claude, run through
the Claude Code CLI, glosses public unglossed text in each language (the silver corpus). Open-weight students are then trained
on the shared-task gold plus that silver: ByT5-large and ByT5-XL models, an LLM glosser (Qwen3.5-9B with LoRA and retrieved
examples), and two fusion models in which Qwen reads the byte states of a frozen ByT5 encoder through gated cross-attention.
Seven of these models vote, and a lexicon step corrects the vote on the existing_set languages. The surprise track uses a
single ByT5-large model.

The repository holds code only. Data and model weights are released separately:

- Silver dataset: https://huggingface.co/datasets/hsiaosuan/orangegloss-corpora (machine-annotated, 54,063 sentences, 9 languages)
- Model weights: https://huggingface.co/hsiaosuan/orangegloss-models (public after the shared task closes)

## Results

Test MER of the main submissions (official scorer, lower is better):

| Track | Languages | System | MER |
|---|---|---|---|
| existing_set | Gitksan, Hokkaido Ainu, Lezgi, Natügu, Nyangbo | 7-model vote (morpheme level) + lexicon step | 0.106 |
| new_set | Amis, Even, Japhug, Mukri Kurdish, Tsou | 7-model vote (morpheme level) | 0.244 |
| surprise | Sakha, Shughni | one ByT5-large model | 0.445 |

## Repository layout

```
silver/           teacher annotation: unlabelled-text builders, annotation scripts (claude -p), usage guard,
                  teacher evaluation, label-convention mapping
silver/guides/    per-language annotation guides; each goes into the teacher's system prompt
data_build/       gold, test and training-set builds (the final build is called v6), retrieval prompts, leak checks
models/           prompt formats shared by all models
models/byt5/      ByT5-large / ByT5-XL training and prediction
models/llm/       fp16 patch used to train the LLM glosser on a V100
models/fusion/    Qwen3.5-9B trainer (LLM glosser = design 0, fusion glosser = design 2), ByT5 state cache, hints
ensemble/         word- and morpheme-level vote, lexicon step, scoring
submission/       prediction jsonl -> shared-task CSVs, with validation
surprise/         Sakha and Shughni data for the surprise track
```

## Setup

Python 3.11 was used. Install the packages in `requirements.txt` (klpt with `--no-deps`). Training needs a CUDA GPU; the
data and silver steps run on a CPU. The silver steps also need the Claude Code CLI (`claude`) installed and logged in.

All scripts read and write data under one work directory, given by the environment variable `GLOSS_WORK` (default: the
current directory). Nothing in this repository is data; you fetch every source yourself. The work directory looks like this:

```
$GLOSS_WORK/
  ST2027/                         clone of https://github.com/field-matters/ST2027 (train, dev, test, surprise files)
  hf_data/polygloss-corpus/       PolyGloss from Hugging Face (only its train split is used)
  hf_data/glosslm-corpus/         GlossLM from Hugging Face (for the overlap exclusions)
  data/external/<source>/         raw downloads, one directory per source
  data/unlabelled/  data/dictionaries/  data/silver/<lang>/  data/runs/  data/notes/
  training/build/  training/runs/
```

Below, `REL` is the path of this repository. Training and prediction commands are run from `$GLOSS_WORK/training`, where
the build files live; data and silver scripts can run from anywhere once `GLOSS_WORK` is set.

## Reproducing the system

### 1. Silver corpus

The teacher is Claude, called as `claude -p` with a fixed system prompt (task, guide, gold examples; prompt-cached) and a user
prompt holding a batch of sentences plus retrieved examples. Every annotation script writes append-only JSONL to
`data/silver/<lang>/`, skips finished ids on a rerun, stores a structural check per row, and uses the `Guard` from
`silver/usage_probe.py`, which reads the CLI's five-hour and seven-day usage windows and stops or waits before a set share
(`--max-5h 0.80 --wait-reset`). `python silver/usage_probe.py` prints the current windows.

First write the list of external rows that overlap the test sets, then build the unlabelled text and annotate:

```
python silver/build_glosslm_exclusions.py                  # -> data/notes/test_overlap_exclusions.csv

python silver/build_formosan_unlabelled.py                 # Amis, Tsou (FormosanBank and dictionaries)
python silver/build_dictionaries.py ; python silver/dict_gloss_en.py --lang amis --merge
python silver/formosan_select_more.py --lang tsu --n 10000 --write
python silver/annotate_formosan.py --lang ami --n 15000 --model claude-opus-5-5 --workers 2 --max-5h 0.80 --wait-reset
python silver/annotate_formosan.py --lang tsu --n 10000 --model claude-opus-5-5 --workers 2 --max-5h 0.80 --wait-reset

python silver/japhug_download_pangloss.py ; python silver/japhug_build_unlabelled.py
python silver/japhug_annotate.py --n 8000 --fixed 300 --k 4 --workers 4 --max-5h 0.80 --wait-reset

python silver/build_lowres_unlabelled.py                   # Even and Mukri web text
python silver/even_build_selected.py
python silver/even_annotate.py --total 3000 --workers 3 --max-5h 0.80 --wait-reset
python silver/even_build_selected2.py                      # extra Even pool (member 4 of the vote)
python silver/even_annotate.py --selection even_selected2.parquet --out annotations_pool2.jsonl --total 4000 --keep-order

python silver/build_mukri_unlabelled.py
python silver/annotate_mukri.py --n 5000 --workers 3 --max-5h 0.80 --wait-reset
python silver/mann_ocr.py --pages 103-404 --workers 3 --max-5h 0.80 --wait-reset     # Mann (1906), OCR by the teacher
python silver/build_mukri_mann.py
python silver/annotate_mukri_mann.py --total 5000 --effort medium --workers 3 --max-5h 0.80 --wait-reset

python silver/gitksan_download.py ; python silver/gitksan_build_unlabelled.py
python silver/gitksan_ocr.py ; python silver/gitksan_build_sentences_unlabelled.py    # textbook OCR (pdftoppm + tesseract), then sentences
python silver/gitksan_papers_igt.py ; python silver/gitksan_papers_strip.py        # paper examples, linguists' glosses removed
python silver/gitksan_annotate.py --workers 4                                       # phrase books
python silver/gitksan_annotate.py --input sentences --workers 4
python silver/gitksan_annotate.py --input papers --workers 4

python silver/lezgi_build_unlabelled.py ; python silver/lezgi_make_guide.py
python silver/lezgi_annotate.py --n 1000 --workers 2 --max-5h 0.80 --wait-reset
```

The numbers of sentences above are those of our run (see the paper's appendix for the counts after filtering). The teacher
model is set with `--model`: Amis, Tsou, Japhug, Gitksan and Lezgi were glossed mostly by Claude Opus 5.5, Even, Mukri
Kurdish, Sakha and Shughni by Claude Fable 5.2. Each script's docstring lists its inputs and options. Some sources
(the Gitksan papers and phrase books, the Mann scans, several dictionaries) have to be downloaded by hand into
`data/external/`; the docstrings name them.

Helper modules imported by the scripts above: `silver/convention_map.py` (maps silver labels to the shared-task
conventions; it uses the rule converter in `silver/gitksan_build_sentences.py`), `silver/lezgi_common.py`, `silver/mann_render.py`
(page cutting for `mann_ocr.py`), `silver/shughni_cyr2lat.py` (Cyrillic to Latin Shughni), `models/prompt_format.py`,
`models/llm_prompts.py` and `data_build/common.py`.

Before a large run, measure the teacher against gold on held-out sentences: `python silver/teacher_eval.py`,
`python silver/japhug_annotate.py --eval 80 ...`, `python silver/gitksan_annotate.py --eval`, `python silver/lezgi_eval.py`.

The silver is filtered later, in the data build: rows that fail the structural check (word and morpheme counts,
segmentation spelling the transcription) are dropped, and so is any row whose text equals or nearly equals a dev or test
sentence. Speech-format Amis and Tsou rows (pause marks, fillers, false starts as in the official dev rows) are made by rule
with `data_build/build_speech_aug.py`; no model is called.

### 2. Training data

```
python data_build/pg_split.py                 # PolyGloss train/dev split as used by its authors
python data_build/build_gold.py               # gold train and eval rows, leak-filtered
python data_build/build_test.py               # test inputs (no glosses), inference only
python data_build/build_v4.py                 # first gold+silver build; fixes the 240 held-out silver rows
python data_build/build_byt5l_pretrain.py     # PolyGloss train minus our ten languages (ByT5 pre-training)
python data_build/build_addback.py            # vetted Ainu PolyGloss rows; train_v4_teststory.jsonl
python data_build/build_v5.py v6 --no-pakendorf
python data_build/build_speech_aug.py v6 3000
ADD=build/v5d/add_allin.jsonl TAGNAME=v6all python data_build/build_v5_ts.py v6    # ByT5 and fusion training set
python data_build/build_v5_ts.py v6 silver_mukri_mann                              # LLM glosser training set (tag v6x)
python data_build/build_v6_gold.py            # gold-only rows (control model and lexicon)
python data_build/fk_build.py                 # prompts for the first fusion model
python data_build/check_no_pakendorf.py $GLOSS_WORK/training/build/v6/*.jsonl
```

`add_allin.jsonl` holds the rows added on top of the v6 build for the main training set: Japhug silver beyond the 3,000
cap, the Japhug grammar examples and IMTVault rows repeated, Lezgi silver, and 3,000 speech-format rows each for Amis and
Tsou. It is a plain concatenation of rows in the training format; the script that wrote it is not part of this release.
`train_v6allp_ts.jsonl` (member 4) is `train_v6all_ts.jsonl` plus the Even pool rows (`annotations_pool2.jsonl` after the
build filters).

### 3. ByT5 models

`models/byt5/byt5l_sft.py` trains in two phases: `1a` mixes PolyGloss (one example per row) with our data, `1b` trains on our
data alone, two examples per row (interleaved target and glosses only). It saves resumable checkpoints and, with `--eval` /
`--test`, writes beam-2 predictions. Rerunning a command with `--no-train` only predicts.

```
cd $GLOSS_WORK/training
B=$REL/models/byt5/byt5l_sft.py
# ByT5-large: PolyGloss phase, then the earlier build, then the final build
python $B --phase 1a --init google/byt5-large --a build/byt5l/pretrain_pg.jsonl --b build/v4/train_v4.jsonl \
          --a-cap 400000 --a-epochs 2 --b-mult 3 --lr 2e-4 --bs 32 --tok 10000 --out runs/sft1a
python $B --phase 1b --init runs/sft1a/final --b build/byt5l/train_v4_teststory.jsonl --epochs 2 --lr 5e-5 --bs 16 --out runs/sft1b2
python $B --phase 1b --init runs/sft1b2/final --b build/v6/train_v6all_ts.jsonl --epochs 1 --lr 5e-5 --bs 16 --tok 12000 \
          --out runs/sft_v6all --eval build/v6/eval_v6.jsonl --test build/test/test.jsonl              # member 7
python $B --phase 1b --init runs/sft_v6all/final --b build/v6/train_v6all_ts.jsonl --epochs 1 --lr 5e-5 --bs 16 --seed 1 \
          --tok 12000 --out runs/sft_v6all_e2 --eval build/v6/eval_v6.jsonl --test build/test/test.jsonl  # member 3
python $B --phase 1b --init runs/sft_v6all/final --b build/v6/train_v6allp_ts.jsonl --epochs 1 --lr 5e-5 --bs 16 --seed 1 \
          --tok 5000 --out runs/sft_v6allp_e2 --eval build/v6/eval_v6.jsonl --test build/test/test.jsonl  # member 4
# ByT5-XL: PolyGloss (200k rows) mixed with the final build once, then two epochs on the final build
python $B --phase 1a --init google/byt5-xl --a build/byt5l/pretrain_pg.jsonl --b build/v6/train_v6all_ts.jsonl \
          --a-cap 200000 --a-epochs 1 --b-mult 1 --lr 2e-4 --bs 32 --tok 7000 --out runs/xl1a
python $B --phase 1b --init runs/xl1a/final --b build/v6/train_v6all_ts.jsonl --epochs 2 --lr 5e-5 --bs 16 --tok 7000 \
          --ebs 16 --out runs/xl1b --eval build/v6/eval_v6.jsonl --test build/test/test.jsonl          # member 2
```

`--tok` is the padded-token budget of a micro-batch; lower it on smaller GPUs (it changes the packing, not the batch size).
The gold-only control of the paper is the ByT5-XL recipe with `--b build/v6/train_v6all_gold.jsonl`.

### 4. LLM glosser (member 6)

The LLM glosser is `models/fusion/fk_qwen.py --design 0`: Qwen3.5-9B with a rank-64 LoRA, three BM25-retrieved examples and a
segmentation hint in the prompt. The hint is the gold segmentation in training and a ByT5 prediction at dev and test time.
It was trained on a V100 in fp16, with the patch in `models/llm/`:

```
cp $REL/models/fusion/fk_qwen.py $REL/models/fusion/fk_qwen_fp16.py
python $REL/models/llm/patch_fkq.py $REL/models/fusion/fk_qwen_fp16.py
H=$REL/models/fusion/fk_hints.py
python $H --rows build/fk/eval_v6x_rag.jsonl --pred runs/sft_v6all/pred_eval.jsonl --out build/fk/eval_v6x_ctx.jsonl
python $H --rows build/fk/test_v6x_rag.jsonl --pred runs/sft_v6all/pred_test.jsonl --out build/fk/test_v6x_ctx.jsonl
Q="FKQ_DTYPE=float16 FKQ_LSCALE=256"
ARGS="--design 0 --model Qwen/Qwen3.5-9B --train build/fk/train_ctx_v6x.jsonl --rank 64 --epochs 1 --micro 4096 --save-every 100 --out runs/qwen_v6x"
env $Q python $REL/models/fusion/fk_qwen_fp16.py $ARGS
env $Q python $REL/models/fusion/fk_qwen_fp16.py $ARGS --eval build/fk/eval_v6x_ctx.jsonl --test build/fk/test_v6x_ctx.jsonl --ebs 16
```

The dev and test hints come from member 7 (`runs/sft_v6all` above), whose predictions `byt5l_sft.py` writes when given
`--eval` and `--test`. On a GPU with bf16, `fk_qwen.py` can be used unpatched.
`FKQ_STOP_SEC=N` makes the patched script save and exit after N seconds; the same command resumes it.

### 5. Fusion glossers (members 1 and 5)

`fk_byt5_cache.py` stores the frozen ByT5 encoder states of each sentence; `fk_qwen.py --design 2` adds gated cross-attention
blocks after Qwen layers 7, 15, 23 and 31. A cache directory must hold `train`, `eval` and `test` caches built from the same
row files that the trainer reads. Fusion-L was trained in two steps: first on the earlier build with the earlier ByT5-large,
then on the final build with member 7 as encoder and hint source.

```
C=$REL/models/fusion/fk_byt5_cache.py; F=$REL/models/fusion/fk_qwen.py
# step 1: first fusion model on the earlier build
python $C --rows build/fk/train_ctx.jsonl --name train --out cache/v4 --init runs/sft1b2/final
python $F --design 2 --rank 16 --plr 1e-4 --glr 3e-3 --xlayers 7,15,23,31 --epochs 2 --train build/fk/train_ctx.jsonl \
          --bcache cache/v4 --save-every 250 --out runs/d2r
# step 2: Fusion-L (member 1), warm start from step 1
python $H --rows build/fk/eval_v6all_rag.jsonl --pred runs/sft_v6all/pred_eval.jsonl --out build/fk/eval_v6all_ctx.jsonl
python $H --rows build/fk/test_v6all_rag.jsonl --pred runs/sft_v6all/pred_test.jsonl --out build/fk/test_v6all_ctx.jsonl
for s in train:build/fk/train_ctx_v6all.jsonl eval:build/fk/eval_v6all_ctx.jsonl test:build/fk/test_v6all_ctx.jsonl; do
  python $C --rows ${s#*:} --name ${s%%:*} --out cache/v6all --init runs/sft_v6all/final; done
FL="--design 2 --rank 16 --xlayers 7,15,23,31 --train build/fk/train_ctx_v6all.jsonl --bcache cache/v6all --lr 2e-4 --plr 5e-5 --glr 1e-3 --epochs 1 --init-from runs/d2r --out runs/d2v6all"
python $F $FL --save-every 300
python $F $FL --eval build/fk/eval_v6all_ctx.jsonl --test build/fk/test_v6all_ctx.jsonl
# Fusion-XL (member 5): ByT5-XL states and hints, LoRA from Fusion-L, new blocks (width 2560)
python $H --rows build/fk/eval_v6all_rag.jsonl --pred runs/xl1b/pred_eval.jsonl --out build/fk/eval_xl_ctx.jsonl
python $H --rows build/fk/test_v6all_rag.jsonl --pred runs/xl1b/pred_test.jsonl --out build/fk/test_xl_ctx.jsonl
for s in train:build/fk/train_ctx_v6all.jsonl eval:build/fk/eval_xl_ctx.jsonl test:build/fk/test_xl_ctx.jsonl; do
  python $C --rows ${s#*:} --name ${s%%:*} --out cache/xl --init runs/xl1b/final --bs 32; done
FX="--design 2 --rank 16 --xlayers 7,15,23,31 --train build/fk/train_ctx_v6all.jsonl --bcache cache/xl --lr 2e-4 --plr 1e-4 --glr 3e-3 --epochs 1 --init-from runs/d2v6all --init-lora-only --out runs/d2xl6"
python $F $FX --save-every 300
python $F $FX --eval build/fk/eval_xl_ctx.jsonl --test build/fk/test_xl_ctx.jsonl
```

A run that is restarted with the same arguments resumes from its last checkpoint; once `OUT/final` exists, the same
command with `--eval` / `--test` only predicts.

### 6. Vote, lexicon step, scoring

Each model writes `pred_eval.jsonl` and `pred_test.jsonl` with `id`, `glottocode`, `gold`, `raw` (interleaved output) and
`pred` (gloss line). The members are listed best first, because ties go to the earlier member:

```
M="runs/d2v6all/pred_test.jsonl runs/xl1b/pred_test.jsonl runs/sft_v6all_e2/pred_test.jsonl runs/sft_v6allp_e2/pred_test.jsonl
   runs/d2xl6/pred_test.jsonl runs/qwen_v6x/pred_test.jsonl runs/sft_v6all/pred_test.jsonl"
python $REL/ensemble/vote_morph.py runs/test_vote.jsonl $M          # submitted vote (ensemble/vote.py is the word-level vote)
python $REL/ensemble/lexfix.py runs/test_vote.jsonl runs/test_vote_lex.jsonl --src build/test/test.jsonl
python $REL/ensemble/score.py runs/sft_v6all/pred_eval.jsonl       # official MER per language on dev rows
```

The lexicon step changes only the five existing_set languages (its default `--langs`), with a lexicon taken from the gold
training rows (`build/v6/train_v6all_gold.jsonl`). On the new_set languages it did not help on dev.

### 7. Submission files

```
cd $GLOSS_WORK
python $REL/submission/make_submission.py build --pred training/runs/test_vote_lex.jsonl --out submission/vote
python $REL/submission/make_submission.py check --out submission/vote
```

This writes `existing_set.csv` and `new_set.csv`, filled copies of the test CSVs with row and column order kept. `--members`
(best first) also fills the optional segmentation column from the members' interleaved outputs. For Codabench, rename a CSV
to `predictions.csv` and zip it on its own.

### Surprise track

```
python $REL/silver/sakha_build_selected.py ; python $REL/silver/sakha_fetch_fineweb.py ; python $REL/silver/sakha_build_selected2.py
python $REL/silver/sakha_annotate.py --total 1200 --workers 4 --max-5h 0.80 --max-week 0.90 --wait-reset
python $REL/silver/shughni_build_selected.py ; python $REL/silver/shughni_build_selected2.py
python $REL/silver/shughni_annotate.py --total 1500 --workers 4 --max-5h 0.80 --max-week 0.90 --wait-reset
python $REL/silver/shughni_closed_class.py
python $REL/surprise/build_surprise.py
python $REL/surprise/build_surprise_silver.py ; python $REL/surprise/build_surprise_silver.py --batch2
python $REL/surprise/build_data2.py
cd $GLOSS_WORK/training
MAXIN=768 python $REL/models/byt5/byt5l_sft.py --phase 1b --init runs/sft_v6all/final --b build/surprise/train_B2.jsonl \
          --epochs 6 --lr 5e-5 --bs 16 --seed 0 --tok 5000 --out runs/surprise --test build/surprise/test_in.jsonl
```

The second selections are annotated with `--selection sakha_selected2.parquet --out annotations2.jsonl` (and the same for
Shughni). The surprise model starts from member 7 and has no vote and no lexicon step. Its 194 predictions (Sakha, then
Shughni) go into one CSV in the order of the two test files.

## Hardware

Each model was trained on one GPU and predicted on the same GPU: an NVIDIA RTX PRO 6000 Blackwell (96 GB) for most ByT5 and
fusion runs, an A100 (40 GB) for member 4, part of Fusion-L and the surprise model, and a V100 (32 GB) for the LLM glosser.
All models of the submissions together took about 42 GPU-hours of training; the paper gives the time per model. ByT5-XL
needs about 90 GB at our token budget; the Qwen runs need about 26 GB (LoRA, gradient checkpointing).

## Data and licences

The code is under the MIT licence (`LICENSE`). Data and models are not covered by it.

The silver data is machine-annotated: Claude produced the glosses, the segmentation and some translations. It is not gold
and should be marked as machine-annotated wherever it is used. The source texts keep their own licences, and several of them
are non-commercial (for example parts of FormosanBank and one Shughni Bible excerpt, which is CC BY-NC-ND and was used for
training only). The download scripts here fetch public sources; respect each source's terms, robots rules and licence, and
get the hand-downloaded sources yourself. The guides in `silver/guides/` quote glossed examples from the shared-task
training and dev data, which keep the shared task's terms.

The shared-task test sets were never pseudo-labelled or used for training; test files are read only for model inputs and
to remove overlaps. Dev and test sentences, and near-duplicates of them, are removed from every training build, external
glossed corpora are filtered with `data/notes/test_overlap_exclusions.csv`, and only the train split of PolyGloss is used.
For Amis and Tsou no text of the NTU Corpus of Formosan Languages (the source of their test stories) is used.

## Citation

```bibtex
@inproceedings{han-2027-hsiaosuan,
  title     = {Team Hsiaosuan at the Field Matters 2027 Shared Task: {OrangeGloss}, Fine-Tuning {ByT5} and {Qwen} on Synthetic Glosses},
  author    = {Han, Bufan},
  booktitle = {TODO: proceedings of the Field Matters 2027 workshop},
  year      = {2027},
  note      = {TODO: pages, publisher, URL}
}
```
