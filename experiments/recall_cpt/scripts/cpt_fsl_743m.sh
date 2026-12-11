#!/bin/bash
# scripts/cpt_freesolo_l_743m_2node.sh (continued pretraining producing FreeSolo-L 743M: bounded cell pool enabled,
# LR re-warmed to 4e-4, cosine decay to 4e-5, 3000 steps of 524288 tokens) run through
# experiments/recall_cpt/train_cpt_synth.py so that synthetic chunks can be added. Trainer flags unchanged.
#
# Arms reported in ../README.md (INIT_FROM = FreeSolo-743M, SEED 42):
#   control                : (nothing set)
#   + 20% synthetic recall : SYNTH_P=0.2 SYNTH_MODULE=synth_recall
#
# Env: as scripts/cpt_freesolo_l_743m_2node.sh, plus
#   ACCUM, GPUS_PER_NODE, NNODES   keep NNODES * GPUS_PER_NODE * ACCUM = 128 for 524288 tok/step. Reference: 2 x 8 x 8.
#                                  The runs in ../README.md used one node: NNODES=1 GPUS_PER_NODE=4 ACCUM=32
#                                  (and SAVE_EVERY=500).
#   SEED (default 42, the trainer's default), SYNTH_P, SYNTH_MODULE, TLCE_THRESH (see train_cpt_synth.py; TLCE was
#   not run with this recipe and needs --far_recall_beta, which this recipe does not use).
set -u
RUN=${RUN:-freesolo_l_743m_cpt}
INIT_FROM=${INIT_FROM:?set INIT_FROM to the dense-trained FreeSolo 743M checkpoint (weights-only warm start)}
PER_GPU=1; ACCUM=${ACCUM:-8}        # 1 * 16 GPUs * accum 8 * 4096 = 524288 tok/step
SEQLEN=4096; VOCAB=32000; TOPK=4
COMPILE=${COMPILE:-0}; CF=""; [ "$COMPILE" = "1" ] && CF="--compile"
MAXSTEPS=${MAXSTEPS:-3000}                    # cosine 4e-4 -> 4e-5 over 3000 steps (~1.57B tokens)
LR=${LR:-4e-4}; MINLR=${MINLR:-4e-5}; WARMUP=${WARMUP:-300}
SAVE_EVERY=${SAVE_EVERY:-50}
EVAL_EVERY=${EVAL_EVERY:-999999}
SEED=${SEED:-42}
NNODES=${NNODES:-2}; NODE_RANK=${NODE_RANK:-0}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}; NPROC=$((NNODES * GPUS_PER_NODE))
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}; MASTER_PORT=${MASTER_PORT:-29534}
DATA=${DATA:-./data/fineweb_edu_llama32k_40bt.bin}
RUNS=${RUNS:-./runs}
export SYNTH_P=${SYNTH_P:-0} SYNTH_MODULE=${SYNTH_MODULE:-synth_recall} TLCE_THRESH=${TLCE_THRESH:-0}
echo "tokens/step = $((PER_GPU * NPROC * ACCUM * SEQLEN)) (reference 524288); synth_p=$SYNTH_P module=$SYNTH_MODULE"
export WANDB_MODE=${WANDB_MODE:-disabled}
export FS_FUSED_ATTN=1 FS_STRICT_CAUSAL=1
export FS_PRUNE_KERNEL=1 FS_PRUNE_POOL=64 FS_PRUNE_WINDOW=8 FS_PRUNE_BLKCHUNK=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((GPUS_PER_NODE - 1)))}
C="--config 800m --attn_type fsattn --long_range_variant cell_topk --cell_select score --cell_topk $TOPK --cell_stride 32 \
--sel_strict_causal 1 --fs_nope_longrange --fs_uniform_sr --window_size 512 --max_seq_len $SEQLEN --vocab $VOCAB \
--per_gpu_batch_size $PER_GPU --grad_accum_steps $ACCUM --max_steps $MAXSTEPS --lr $LR --min_lr $MINLR --warmup_steps $WARMUP \
--weight_decay 0.1 --grad_clip 1.0 --save_every $SAVE_EVERY --eval_every $EVAL_EVERY $CF --seed $SEED \
--init_from $INIT_FROM \
--pretokenized $DATA"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO" || { echo "cd failed"; exit 1; }
TRAIN=experiments/recall_cpt/train_cpt_synth.py
if [ "$NNODES" = 1 ]; then
  accelerate launch --num_machines 1 --num_processes "$NPROC" --main_process_port "$MASTER_PORT" --mixed_precision bf16 \
    $TRAIN $C --run_name "$RUN" --output_dir "$RUNS/$RUN"
else
  accelerate launch --num_machines "$NNODES" --num_processes "$NPROC" --machine_rank "$NODE_RANK" \
    --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" --same_network --mixed_precision bf16 \
    $TRAIN $C --run_name "$RUN" --output_dir "$RUNS/$RUN"
fi
