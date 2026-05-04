# For RTX 5090, bz=52 for single GPU, but bz=400 with 8-gpu doesn't work (384 is the limit).
# If training a 10m model, one GPU can accommodate 800 samples.
logdir=runs/cifar10-10m
bz=800

# python \
torchrun \
  --standalone --nproc_per_node=8 \
train.py \
  --dataset cifar10 \
  --img_size 32 \
  --channel_size 3 \
  --patch_size 2 \
  --channels 224 \
  --blocks 4 \
  --layers_per_block 4 \
  --head_dim 32 \
  --noise_std 0.05 \
  --batch_size $bz \
  --epochs 16000 \
  --lr 1e-4 \
  --nvp \
  --sample_freq 50 \
  --logdir $logdir
