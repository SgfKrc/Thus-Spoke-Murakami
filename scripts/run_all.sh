#!/usr/bin/env bash
# 一键流水线：数据 → 训练 → 评估 → 解耦测试
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 1/4 构造数据集 ==="
python -m data.build_dataset

echo "=== 2/4 训练判别器 ==="
python -m train.train_classifier

echo "=== 3/4 评估 ==="
python -m eval.evaluate

echo "=== 4/4 解耦测试 ==="
python -m eval.decouple_tests
