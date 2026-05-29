$ErrorActionPreference = "Stop"

python -m celeba_lab.prepare_faces `
  --data-root . `
  --output-dir data\smoke_faces_64 `
  --image-size 64 `
  --max-images 256 `
  --overwrite

python -m celeba_lab.train `
  --data-root . `
  --prepared-dir data\smoke_faces_64 `
  --mode unconditional `
  --out-dir outputs\smoke_unconditional `
  --device auto `
  --batch-size 16 `
  --feature-maps 16 `
  --latent-dim 32 `
  --critic-steps 1 `
  --max-steps 4 `
  --sample-every 2 `
  --checkpoint-every 4 `
  --num-workers 0

python -m celeba_lab.train `
  --data-root . `
  --prepared-dir data\smoke_faces_64 `
  --mode conditional `
  --out-dir outputs\smoke_conditional `
  --device auto `
  --batch-size 16 `
  --feature-maps 16 `
  --latent-dim 32 `
  --critic-steps 1 `
  --max-steps 4 `
  --sample-every 2 `
  --checkpoint-every 4 `
  --num-workers 0 `
  --init-from-unconditional outputs\smoke_unconditional\checkpoints\last.pt
