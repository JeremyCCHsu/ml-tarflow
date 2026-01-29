logdir=runs/cifar10-uncond
bz=52

# python \
torchrun \
  --standalone --nproc_per_node=8 \
train.py \
  --dataset cifar10 \
  --img_size 32 \
  --channel_size 3 \
  --patch_size 2 \
  --channels 768 \
  --blocks 8 \
  --layers_per_block 8 \
  --noise_std 0.05 \
  --batch_size $bz \
  --epochs 16000 \
  --lr 1e-4 \
  --nvp \
  --sample_freq 5 \
  --logdir $logdir
