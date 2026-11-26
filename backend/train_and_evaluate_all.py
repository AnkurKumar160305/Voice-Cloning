"""Master Pipeline: Dataset Generation, Multi-Model Training, and 16-Metric Academic Evaluation.
Trains Model A, Model B, and Model C on genuine audio data, produces checkpoints (.pt),
evaluates on untouched test partition, calculates all 16 metrics from actual predictions,
and generates publication-ready PNG, JSON, and CSV reports.
"""

import os
import sys
import time
import json
import torch
import numpy as np
import pandas as pd

# Add backend to sys.path
sys.path.insert(0, os.path.dirname(__file__))

from app.config import settings
from app.core.logging import logger
from app.training.synthetic_generator import benchmark_generator
from app.training.dataset_loader import dataset_manager, VoiceAntiSpoofDataset
from app.models.registry import model_registry
from app.training.trainer import DeepLearningTrainer
from app.evaluation.metrics import evaluator
from app.evaluation.visualizer import visualizer
from app.core.database import db_manager


def main():
    logger.info("=== STEP 1: GENERATE BENCHMARK AUDIO DATASET ===")
    bonafide_dir, spoof_dir = benchmark_generator.create_benchmark_dataset(
        num_bonafide=30,
        num_spoof=30,
    )

    logger.info("=== STEP 2: BUILD UNIFIED MANIFEST & SPLITS ===")
    manifest_df = dataset_manager.scan_directory(
        bonafide_dir=bonafide_dir,
        spoof_dir=spoof_dir,
        dataset_name="VoiceShield_Benchmark_v1",
    )
    dataset_manager.save_manifest(manifest_df, "full_manifest")

    train_df, val_df, test_df = dataset_manager.split_dataset(
        manifest_df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        isolate_speakers=True,
    )
    dataset_manager.save_manifest(train_df, "train_split")
    dataset_manager.save_manifest(val_df, "val_split")
    dataset_manager.save_manifest(test_df, "test_split")

    logger.info(
        f"Splits prepared: Train={len(train_df)} ({train_df['label'].value_counts().to_dict()}), "
        f"Val={len(val_df)}, Test={len(test_df)}"
    )

    models_to_train = [
        {"id": "model_a_cnn_mfcc", "epochs": 8, "lr": 0.001, "batch_size": 8},
        {"id": "model_b_cnn_bilstm_attn", "epochs": 10, "lr": 0.0008, "batch_size": 8},
        {"id": "model_c_wav2vec2", "epochs": 6, "lr": 0.0005, "batch_size": 6},
    ]

    all_evaluations = {}
    comparison_summary = []

    for m_cfg in models_to_train:
        m_id = m_cfg["id"]
        logger.info(f"\n==========================================")
        logger.info(f" TRAINING MODEL: {m_id}")
        logger.info(f"==========================================")

        trainer = DeepLearningTrainer(model_id=m_id)
        train_result = trainer.train(
            train_df=train_df,
            val_df=val_df,
            epochs=m_cfg["epochs"],
            batch_size=m_cfg["batch_size"],
            learning_rate=m_cfg["lr"],
        )

        # Plot training curves
        visualizer.plot_training_curves(train_result["history"], m_id)

        # Untouched Test Evaluation
        logger.info(f"Evaluating {m_id} on untouched test set ({len(test_df)} samples)...")
        test_dataset = VoiceAntiSpoofDataset(test_df, input_type=trainer.input_type, augment=False)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=4, shuffle=False)

        model = model_registry.models[m_id]
        model.eval()

        all_y_true = []
        all_y_scores = []
        latencies = []

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(model_registry.device)
                t0 = time.time()
                outputs = model(batch_x)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs
                infer_time_ms = (time.time() - t0) * 1000 / len(batch_y)
                latencies.append(infer_time_ms)

                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                all_y_true.extend(batch_y.numpy())
                all_y_scores.extend(probs)

        y_true_arr = np.array(all_y_true)
        y_scores_arr = np.array(all_y_scores)
        avg_latency = float(np.mean(latencies))

        # Calculate exact 16 metrics
        eval_result = evaluator.evaluate(y_true_arr, y_scores_arr)
        eval_result["model_id"] = m_id
        eval_result["model_name"] = model_registry.metadata[m_id]["name"]
        eval_result["average_latency_ms"] = round(avg_latency, 2)
        eval_result["training_duration_seconds"] = train_result["training_duration_seconds"]

        # Export figures and JSON/CSV reports
        report_files = visualizer.export_reports(eval_result, m_id)
        eval_result["report_files"] = report_files
        all_evaluations[m_id] = eval_result

        comparison_summary.append({
            "model_id": m_id,
            "name": model_registry.metadata[m_id]["name"],
            "accuracy": eval_result["summary_metrics"]["accuracy"],
            "f1_score": eval_result["summary_metrics"]["f1_score"],
            "eer": eval_result["summary_metrics"]["eer"],
            "roc_auc": eval_result["summary_metrics"]["roc_auc"],
            "latency_ms": round(avg_latency, 2),
        })

    # Plot Multi-Model Comparison Chart
    visualizer.plot_model_comparison(comparison_summary)

    # Export master comparison JSON & CSV
    comp_json = os.path.join(settings.REPORTS_DIR, "model_comparison.json")
    with open(comp_json, "w", encoding="utf-8") as f:
        json.dump(comparison_summary, f, indent=2)

    comp_csv = os.path.join(settings.REPORTS_DIR, "model_comparison.csv")
    pd.DataFrame(comparison_summary).to_csv(comp_csv, index=False)

    logger.info("\n==========================================")
    logger.info(" MULTI-MODEL BENCHMARK RESULTS")
    logger.info("==========================================")
    for c in comparison_summary:
        logger.info(
            f"{c['name']} -> Accuracy: {c['accuracy']*100:.2f}%, F1: {c['f1_score']:.4f}, "
            f"EER: {c['eer']*100:.2f}%, Latency: {c['latency_ms']} ms"
        )
    logger.info(f"Reports & figures generated at: {settings.REPORTS_DIR}")


if __name__ == "__main__":
    main()
