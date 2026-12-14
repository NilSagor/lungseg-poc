.PHONY: install lint test overfit baseline diffusion eval experiments benchmark-sampling joint-warmup joint-alt joint-e2e multiseed baselines uncertainty aggregate-multiseed calibration-figure clean

SEED0 ?= 42

install:
	pip install -e ".[dev]"

lint:
	ruff check src scripts tests

test:
	pytest -q

overfit:
	python scripts/train_baseline.py --config configs/poc.yaml --debug --max_epochs 50

baseline:
	python scripts/train_baseline.py --config configs/poc.yaml

diffusion:
	python scripts/train_diffusion.py --config configs/poc.yaml \
		--baseline-ckpt outputs/baseline/best.pt

eval:
	python scripts/evaluate.py --config configs/poc.yaml \
		--baseline-ckpt outputs/baseline/best.pt \
		--out outputs/eval_baseline.json

experiments:
	bash scripts/run_experiments.sh

benchmark-sampling:
	python scripts/benchmark_sampling.py --config configs/poc.yaml

joint-warmup:
	python scripts/train_joint.py --config configs/poc.yaml --mode warmup \
		--baseline-ckpt outputs/e0_unet/best.pt --out outputs/joint_warmup

joint-alt:
	python scripts/train_joint.py --config configs/poc.yaml --mode alternating \
		--baseline-ckpt outputs/e0_unet/best.pt --out outputs/joint_alt

joint-e2e:
	python scripts/train_joint.py --config configs/poc.yaml --mode end_to_end \
		--baseline-ckpt outputs/e0_unet/best.pt --out outputs/joint_e2e

multiseed:
	bash scripts/run_multiseed.sh

baselines:
	bash scripts/run_baselines.sh

# uncertainty:
# 	python scripts/evaluate_uncertainty.py --config configs/poc.yaml \
# 		--baseline-ckpt outputs/e0_unet_seed0/best.pt \
# 		--refiner-ckpt outputs/e2_diffusion_seed0/last.pt \
# 		--out outputs/e2_diffusion_seed0_uncertainty

uncertainty:
	python scripts/evaluate_uncertainty.py --config configs/poc.yaml \
		--baseline-ckpt outputs/e0_unet_seed$(SEED0)/best.pt \
		--refiner-ckpt outputs/e2_diffusion_seed$(SEED0)/last.pt \
		--out outputs/e2_diffusion_seed$(SEED0)_uncertainty


aggregate-multiseed:
	python scripts/aggregate_multiseed.py

calibration-figure:
	python analysis/plot_calibration.py \
		--summary outputs/e2_diffusion_seed$(SEED0)_uncertainty/summary.json


clean:
	rm -rf outputs checkpoints .pytest_cache .ruff_cache

gate-uncertainty:
	python scripts/gate_uncertainty.py --config configs/poc.yaml \
		--ckpt outputs/e0_unet_seed42/best.pt --split train --n 5

gate-refiner:
	python scripts/gate_refiner.py --config configs/poc.yaml \
		--refiner-ckpt outputs/e2_diffusion_seed42/best.pt --n 5

gate-c1:
	python scripts/gate_c1.py --config configs/poc.yaml \
		--baseline-ckpt outputs/e0_unet_seed42/best.pt \
		--refiner-ckpt outputs/e2_diffusion_seed42/best.pt --n 5

gate-c2:
	python scripts/gate_c2.py --config configs/poc.yaml \
		--baseline-ckpt outputs/e0_unet_seed42/best.pt \
		--refiner-ckpt outputs/e2_diffusion_seed42/best.pt --n 13

sweep:
	for s in 42 123 456 789 1010; do \
		python scripts/run_policy_sweep.py --config configs/poc.yaml \
			--baseline-ckpt outputs/e0_unet_seed$$s/best.pt \
			--refiner-ckpt outputs/e2_diffusion_seed$$s/best.pt \
			--seed $$s --out outputs/policy_sweep_seed$$s; done

tables:
	python analysis/make_tables.py