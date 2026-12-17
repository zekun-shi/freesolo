#!/bin/bash
# scripts/cpt_freesolo_b_743m.sh (two-stage far-recall weighted continued pretraining of a FreeSolo 743M checkpoint)
# run through experiments/recall_cpt/train_cpt_synth.py, so that synthetic chunks and / or the TLCE mask can be added.
# The trainer flags are those of scripts/cpt_freesolo_b_743m.sh, unchanged. With SYNTH_P=0 and TLCE_THRESH=0 this
# is that script (the control arm), except for the three launch options listed under "Env" below.
#
# Arms reported in ../README.md (all: INIT_FROM = FreeSolo-743M):
#   control                     : (nothing set)
#   + 20% synthetic recall      : SYNTH_P=0.2  SYNTH_MODULE=synth_recall          (dose arms: SYNTH_P=0.1 / 0.4)
#   + recall, varied separators : SYNTH_P=0.2  SYNTH_MODULE=synth_recall_sep      (dose arm: SYNTH_P=0.1)
#   + confusable keys           : SYNTH_P=0.2  SYNTH_MODULE=synth_confusable
#   + recall/aggregation mix    : SYNTH_P=0.2  SYNTH_MODULE=synth_mix_recall_agg
#   + three-way mix             : SYNTH_P=0.3  SYNTH_MODULE=synth_mix3
#   TLCE                        : TLCE_THRESH=1.0                                 (switch term off in both stages)
#   TLCE + 20% synthetic recall : TLCE_THRESH=1.0 SYNTH_P=0.2 SYNTH_MODULE=synth_recall
#   second seed pair            : SEED1=52 SEED2=53
#   loss weight 3               : BETA=3 BETA_SW1=3 BETA_SW2=16
#
# Env: INIT_FROM (required), DATA (required), RUN, RUNS, and every variable of scripts/cpt_freesolo_b_743m.sh; plus
#   NPROC         number of GPUs (default 8, the reference). Keep NPROC * ACCUM = 64 for 262144 tok/step.
#                 The runs in ../README.md used NPROC=4 ACCUM=16.
#   CORPUS_BYTES  expected byte size of DATA (default 77960195380, the 40bt corpus, as in the reference script).
#                 Set CORPUS_BYTES=0 to skip the check; the runs in ../README.md used other corpus files.
#   SYNTH_P, SYNTH_MODULE, TLCE_THRESH  see train_cpt_synth.py.
set -u
RUN=${RUN:-cpt_freesolo_b_743m}
INIT_FROM=${INIT_FROM:?set INIT_FROM to the base FreeSolo 743M checkpoint dir (stage 1 weights-only warm start)}
DATA=${DATA:?set DATA to the pretokenized corpus .bin}
TOPK=${TOPK:-16}; PER_GPU=1
NPROC=${NPROC:-8}; ACCUM=${ACCUM:-8}
SEQLEN=4096; VOCAB=32000
LR=${LR:-4e-5}; MINLR=${MINLR:-4e-6}; WARMUP=${WARMUP:-20}
MAXSTEPS=${MAXSTEPS:-800}                              # per stage; warmup+cosine LR -> MINLR, fresh each stage
export SYNTH_P=${SYNTH_P:-0} SYNTH_MODULE=${SYNTH_MODULE:-synth_recall} TLCE_THRESH=${TLCE_THRESH:-0}
TLCE_ON=$(python3 -c "import sys; print(int(float(sys.argv[1]) > 0))" "$TLCE_THRESH")
BETA=${BETA:-9}
if [ "$TLCE_ON" = 1 ]; then BETA_SW1=0; BETA_SW2=0     # TLCE mask: weight 1 + BETA on key tokens, no switch term
else BETA_SW1=${BETA_SW1:-9}; BETA_SW2=${BETA_SW2:-49}; fi
SEED1=${SEED1:-42}; SEED2=${SEED2:-43}
SAVE_EVERY=${SAVE_EVERY:-200}                          # must divide MAXSTEPS: stage 2 loads ${RUN}_s1_step$MAXSTEPS
PORT=${PORT:-29621}
RUNS=${RUNS:-./runs}
CORPUS_BYTES=${CORPUS_BYTES:-77960195380}
if [ -e "$DATA" ] && [ "$CORPUS_BYTES" != 0 ]; then
  [ "$(stat -c %s "$DATA")" = "$CORPUS_BYTES" ] || { echo "refusing: $DATA does not have $CORPUS_BYTES bytes (CORPUS_BYTES=0 skips the check)"; exit 2; }
fi
[ -s "$INIT_FROM/model.safetensors" ] || { echo "refusing: no $INIT_FROM/model.safetensors"; exit 2; }
echo "tokens/step = $((PER_GPU * NPROC * ACCUM * SEQLEN)) (reference 262144); synth_p=$SYNTH_P module=$SYNTH_MODULE tlce=$TLCE_THRESH"
export WANDB_MODE=${WANDB_MODE:-disabled}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}   # the tokenizer must be cached when SYNTH_P > 0
export FS_FUSED_ATTN=1 FS_STRICT_CAUSAL=1
export FS_PRUNE_KERNEL=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NPROC - 1)))}
C="--config 800m --attn_type fsattn --long_range_variant cell_topk --cell_select score --cell_topk $TOPK --cell_stride 32 \
--sel_strict_causal 1 --fs_nope_longrange --fs_uniform_sr --window_size 512 --max_seq_len $SEQLEN --vocab $VOCAB \
--per_gpu_batch_size $PER_GPU --grad_accum_steps $ACCUM --max_steps $MAXSTEPS --lr $LR --min_lr $MINLR --warmup_steps $WARMUP \
--weight_decay 0.1 --grad_clip 1.0 --save_every $SAVE_EVERY --eval_every 999999 \
--pretokenized $DATA"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO" || { echo "cd failed"; exit 1; }
TRAIN=experiments/recall_cpt/train_cpt_synth.py
set -e
accelerate launch --num_machines 1 --num_processes "$NPROC" --main_process_port "$PORT" --mixed_precision bf16 \
  $TRAIN $C --far_recall_beta "$BETA" --far_recall_switch_beta "$BETA_SW1" --seed "$SEED1" \
  --init_from "$INIT_FROM" --run_name "${RUN}_s1" --output_dir "$RUNS/${RUN}_s1"
S1="$RUNS/${RUN}_s1/${RUN}_s1_step${MAXSTEPS}"
[ -s "$S1/model.safetensors" ] || { echo "refusing: stage 1 left no $S1 (SAVE_EVERY must divide MAXSTEPS)"; exit 1; }
accelerate launch --num_machines 1 --num_processes "$NPROC" --main_process_port "$PORT" --mixed_precision bf16 \
  $TRAIN $C --far_recall_beta "$BETA" --far_recall_switch_beta "$BETA_SW2" --seed "$SEED2" \
  --init_from "$S1" --run_name "${RUN}_s2" --output_dir "$RUNS/${RUN}_s2"
echo "done: ${RUN}_s1 (beta_sw $BETA_SW1, seed $SEED1) -> ${RUN}_s2 (beta_sw $BETA_SW2, seed $SEED2)"
