$ErrorActionPreference = "Stop"

python -m celeba_lab.prepare_faces `
  --data-root . `
  --output-dir data\celeba_faces_64 `
  --image-size 64 `
  --method landmark

python -m celeba_lab.train `
  --data-root . `
  --prepared-dir data\celeba_faces_64 `
  --mode unconditional `
  --out-dir outputs\unconditional `
  --device cuda `
  --batch-size 64 `
  --feature-maps 64 `
  --latent-dim 128 `
  --critic-steps 5 `
  --max-train-seconds 6600 `
  --sample-every 500 `
  --checkpoint-every 10000 `
  --num-workers 2 `
  --amp

python -m celeba_lab.train `
  --data-root . `
  --prepared-dir data\celeba_faces_64 `
  --mode conditional `
  --out-dir outputs\conditional `
  --device cuda `
  --batch-size 64 `
  --feature-maps 64 `
  --latent-dim 128 `
  --critic-steps 5 `
  --max-train-seconds 6600 `
  --sample-every 500 `
  --checkpoint-every 10000 `
  --num-workers 2 `
  --amp `
  --init-from-unconditional outputs\unconditional\checkpoints\last.pt

python -m celeba_lab.evaluate `
  --data-root . `
  --prepared-dir data\celeba_faces_64 `
  --checkpoint outputs\unconditional\checkpoints\last.pt `
  --device cuda `
  --num-real 3000 `
  --num-fake 3000 `
  --batch-size 64 `
  --out outputs\unconditional

python -m celeba_lab.evaluate `
  --data-root . `
  --prepared-dir data\celeba_faces_64 `
  --checkpoint outputs\conditional\checkpoints\last.pt `
  --device cuda `
  --num-real 3000 `
  --num-fake 3000 `
  --batch-size 64 `
  --out outputs\conditional

python -m celeba_lab.plot_logs --log outputs\unconditional\logs\train_unconditional.csv --out outputs\unconditional\curves.png
python -m celeba_lab.plot_logs --log outputs\conditional\logs\train_conditional.csv --out outputs\conditional\curves.png
