#!/bin/sh
# Copy the model code, tokenizers, checkpoints and result files into this app,
# so the folder can be deployed on its own.
set -e
cd "$(dirname "$0")"

# MiniGPT (Assignment 3)
cp ../src/model.py minigpt.py
cp ../tokenizer/urdu_unigram.model ../tokenizer/urdu_unigram.vocab assets/
cp ../checkpoints/best.pt assets/
for f in accuracy.json test.json training.json sweep.json sweep2.json; do
  [ -f "../results/$f" ] && cp "../results/$f" assets/
done

# Urdu DiffusionLM (Assignment 4)
mkdir -p assets/diffusion
for f in corruption.py mask_tokenizer.py diffusion_model.py sampler.py; do
  cp "../diffusion/$f" .
done
cp ../tokenizer/urdu_unigram_mask.model assets/diffusion/
cp ../checkpoints/diffusion/best.pt assets/diffusion/
for f in training_best.json comparison.json schedules.png loss_curve.png attention.png; do
  cp "../results/diffusion/$f" assets/diffusion/
done
echo "assets synced"
