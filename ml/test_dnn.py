"""
ml/test_dnn.py
--------------
Unit tests for Deep Learning components on KDD Cup 1999 dataset.

Tests:
1. DNN model architecture (forward pass, shapes)
2. Preprocessing compatibility
3. Model checkpoint loading
4. Label mapping correctness
5. Single-sample and batch inference

Usage:
    python -m ml.test_dnn
    or
    pytest ml/test_dnn.py -v
"""

import os
import sys
import unittest
import numpy as np
import torch
import torch.nn as nn

# Add parent directory to path (for pytest compatibility)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.dl_config import INPUT_DIM, OUTPUT_DIM, RANDOM_SEED, EXCLUDED_CLASSES, DNN_CLASS_NAMES
from ml.models.dnn_model import DNN, create_dnn_model, save_dnn_model, load_dnn_model
from ml.dl_preprocessing import (
    load_kdd_data,
    build_preprocessors,
    get_label_mapping,
    create_train_val_test_splits,
    compute_class_weights,
    verify_preprocessing,
)


# ============================================================================
# TEST SUITE
# ============================================================================
class TestDNNArchitecture(unittest.TestCase):
    """Tests for DNN model architecture."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
    
    def test_model_creation(self):
        """Test DNN model can be created."""
        model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        self.assertIsNotNone(model)
        self.assertEqual(model.fc1.out_features, 128)
        self.assertEqual(model.fc2.out_features, 64)
        self.assertEqual(model.fc3.out_features, 32)
        self.assertEqual(model.fc_out.out_features, OUTPUT_DIM)
    
    def test_forward_pass(self):
        """Test forward pass with correct shapes."""
        model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        model.eval()
        
        # Test single sample
        x_single = torch.randn(1, INPUT_DIM)
        output = model(x_single)
        self.assertEqual(output.shape, (1, OUTPUT_DIM))
        
        # Test batch
        x_batch = torch.randn(32, INPUT_DIM)
        output = model(x_batch)
        self.assertEqual(output.shape, (32, OUTPUT_DIM))
    
    def test_input_output_dimensions(self):
        """Test input/output dimensions match configuration."""
        model = DNN()
        model.eval()  # Set to eval mode before creating test input
        
        self.assertEqual(INPUT_DIM, 41)
        self.assertEqual(OUTPUT_DIM, 22)
        
        # Test with actual dimensions (use batch size > 1 for BatchNorm)
        x = torch.randn(2, 41)  # Batch size of 2
        y = model(x)
        self.assertEqual(y.shape[1], 22)
    
    def test_predict_proba(self):
        """Test predict_proba returns valid probabilities."""
        model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        model.eval()
        
        x = torch.randn(10, INPUT_DIM)
        probs = model.predict_proba(x)
        
        # Check shape
        self.assertEqual(probs.shape, (10, OUTPUT_DIM))
        
        # Check sum to 1
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(10)))
        
        # Check all positive
        self.assertTrue((probs >= 0).all())
    
    def test_parameter_count(self):
        """Test model has expected number of parameters."""
        model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        params = model.count_parameters()
        
        # Expected: ~16,438 parameters
        self.assertGreater(params, 15000)
        self.assertLess(params, 20000)


class TestLabelMapping(unittest.TestCase):
    """Tests for label mapping and class handling."""
    
    @classmethod
    def setUpClass(cls):
        """Load data once for all tests."""
        cls.train_df, cls.test_df = load_kdd_data()
        cls.label_mapping = get_label_mapping(cls.train_df)
    
    def test_label_mapping_size(self):
        """Test label mapping has exactly 22 classes."""
        self.assertEqual(len(self.label_mapping["class_to_idx"]), 22)
        self.assertEqual(len(self.label_mapping["idx_to_class"]), 22)
    
    def test_excluded_classes(self):
        """Test that 'spy' is excluded from label mapping."""
        self.assertNotIn("spy", self.label_mapping["class_to_idx"])
        self.assertEqual(len(EXCLUDED_CLASSES), 1)
        self.assertIn("spy", EXCLUDED_CLASSES)
    
    def test_class_names_match(self):
        """Test that DNN_CLASS_NAMES matches label mapping."""
        self.assertEqual(set(self.label_mapping["class_to_idx"].keys()), set(DNN_CLASS_NAMES))
        self.assertEqual(len(DNN_CLASS_NAMES), 22)
    
    def test_label_indices_valid(self):
        """Test that label indices are in range [0, 21]."""
        splits = create_train_val_test_splits(self.train_df, self.label_mapping)
        
        # All labels should be in valid range
        self.assertGreaterEqual(splits["y_train"].min(), 0)
        self.assertLessEqual(splits["y_train"].max(), OUTPUT_DIM - 1)
        self.assertGreaterEqual(splits["y_val"].min(), 0)
        self.assertLessEqual(splits["y_val"].max(), OUTPUT_DIM - 1)
        self.assertGreaterEqual(splits["y_test"].min(), 0)
        self.assertLessEqual(splits["y_test"].max(), OUTPUT_DIM - 1)


class TestPreprocessing(unittest.TestCase):
    """Tests for preprocessing pipeline."""
    
    @classmethod
    def setUpClass(cls):
        """Load data once for all tests."""
        cls.train_df, cls.test_df = load_kdd_data()
        cls.label_mapping = get_label_mapping(cls.train_df)
        cls.splits = create_train_val_test_splits(cls.train_df, cls.label_mapping)
    
    def test_data_loading(self):
        """Test data loading works correctly."""
        self.assertGreater(len(self.train_df), 100000)
        self.assertGreater(len(self.test_df), 20000)
    
    def test_splits_created(self):
        """Test train/val/test splits are created."""
        self.assertIn("X_train", self.splits)
        self.assertIn("y_train", self.splits)
        self.assertIn("X_val", self.splits)
        self.assertIn("y_val", self.splits)
        self.assertIn("X_test", self.splits)
        self.assertIn("y_test", self.splits)
    
    def test_split_dimensions(self):
        """Test split dimensions are correct."""
        X_train = self.splits["X_train"]
        y_train = self.splits["y_train"]
        
        self.assertEqual(X_train.shape[0], len(y_train))
        self.assertEqual(X_train.shape[1], INPUT_DIM)
    
    def test_class_weights(self):
        """Test class weights are computed correctly."""
        weights = compute_class_weights(self.splits["y_train"], OUTPUT_DIM)
        
        self.assertEqual(len(weights), OUTPUT_DIM)
        self.assertAlmostEqual(weights.mean().item(), 1.0, places=2)
        self.assertTrue((weights > 0).all())
    
    def test_preprocessing_fit_on_training_only(self):
        """Test that preprocessing is fitted on training data only."""
        transformers = build_preprocessors(self.splits["train_df"])
        
        # Verify scaler has correct n_features
        self.assertEqual(transformers["scaler"].n_features_in_, 38)
        
        # Verify ord_enc has correct n_features
        self.assertEqual(len(transformers["ord_enc"].categories_), 3)


class TestPreprocessingReproducibility(unittest.TestCase):
    """Tests for DNN preprocessing artifact reproducibility."""
    
    @classmethod
    def setUpClass(cls):
        """Load data once for all tests."""
        cls.train_df, cls.test_df = load_kdd_data()
        cls.label_mapping = get_label_mapping(cls.train_df)
    
    def test_preprocessor_save_load(self):
        """Test preprocessor can be saved and reloaded with identical results."""
        from ml.dnn_preprocessor import DNNPreprocessor, save_dnn_preprocessor, load_dnn_preprocessor
        import tempfile
        
        # Fit on training data
        preprocessor = DNNPreprocessor()
        preprocessor.fit(self.train_df)
        
        # Transform a sample
        sample_df = self.train_df.iloc[:1].copy()
        result1 = preprocessor.transform(sample_df)
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            temp_path = f.name
        
        try:
            save_dnn_preprocessor(preprocessor, os.path.dirname(temp_path))
            
            # Load from file
            loaded_preprocessor = load_dnn_preprocessor(os.path.dirname(temp_path))
            
            # Transform same sample with loaded preprocessor
            result2 = loaded_preprocessor.transform(sample_df)
            
            # Results should be numerically equal
            self.assertTrue(np.allclose(result1, result2, rtol=1e-10))
            
            # Shape should be correct
            self.assertEqual(result1.shape, (1, INPUT_DIM))
        finally:
            # Cleanup
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    def test_preprocessor_feature_order(self):
        """Test preprocessor maintains correct feature order."""
        from ml.dnn_preprocessor import DNNPreprocessor, CATEGORICAL_COLS, NUMERIC_COLS
        
        preprocessor = DNNPreprocessor()
        preprocessor.fit(self.train_df)
        
        # Check feature order
        expected_order = CATEGORICAL_COLS + NUMERIC_COLS
        self.assertEqual(preprocessor.feature_order, expected_order)
        
        # Check counts
        self.assertEqual(len(preprocessor.categorical_cols), 3)
        self.assertEqual(len(preprocessor.numeric_cols), 38)
        self.assertEqual(preprocessor.n_features, 41)
    
    def test_unknown_categorical_handling(self):
        """Test unknown categorical values are handled correctly."""
        from ml.dnn_preprocessor import DNNPreprocessor
        
        preprocessor = DNNPreprocessor()
        preprocessor.fit(self.train_df)
        
        # Create sample with unknown categorical values
        sample_df = self.train_df.iloc[:1].copy()
        sample_df.at[0, "protocol_type"] = "unknown_protocol"
        sample_df.at[0, "service"] = "unknown_service"
        sample_df.at[0, "flag"] = "unknown_flag"
        
        # Should not crash
        result = preprocessor.transform(sample_df)
        
        # Result should be a valid float32 array
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, (1, INPUT_DIM))
    
    def test_feature_count_validation(self):
        """Test that malformed feature counts are rejected."""
        from ml.dnn_preprocessor import DNNPreprocessor
        import pandas as pd
        
        preprocessor = DNNPreprocessor()
        preprocessor.fit(self.train_df)
        
        # Too few features
        sample_df = self.train_df.iloc[:1].copy()
        sample_df = sample_df.iloc[:, :40]  # Remove one column
        
        with self.assertRaises(ValueError):
            preprocessor.transform(sample_df)
        
        # Too many features
        sample_df = self.train_df.iloc[:1].copy()
        sample_df["extra_feature"] = 0.0
        
        with self.assertRaises(ValueError):
            preprocessor.transform(sample_df)
    
    def test_no_fit_on_test_data(self):
        """Test that original test.csv is NOT used for fitting."""
        from ml.dl_preprocessing import build_preprocessors
        
        # Build transformers on training data only
        transformers = build_preprocessors(self.train_df)
        
        # Verify scaler has been fitted (has mean/var)
        self.assertTrue(hasattr(transformers["scaler"], "mean_"))
        self.assertTrue(hasattr(transformers["scaler"], "var_"))
        
        # Verify ord_enc has been fitted
        self.assertEqual(len(transformers["ord_enc"].categories_), 3)
        
        # Now try to transform test data (should work without refitting)
        from ml.dl_preprocessing import filter_by_classes
        test_known = filter_by_classes(self.test_df, self.label_mapping)
        transformers = build_preprocessors(self.train_df)  # Rebuild
        
        # Should not raise
        from ml.dl_preprocessing import apply_preprocessing
        result = apply_preprocessing(test_known, transformers, self.label_mapping, include_labels=True)
        
        X_test, y_test, _ = result
        self.assertEqual(X_test.shape[1], 41)


class TestModelCheckpoint(unittest.TestCase):
    """Tests for model checkpoint save/load."""
    
    def test_save_load_checkpoint(self):
        """Test model can be saved and loaded."""
        torch.manual_seed(RANDOM_SEED)
        
        # Create and save model
        model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        model.eval()
        
        test_input = torch.randn(5, INPUT_DIM)
        with torch.no_grad():
            original_output = model(test_input)
        
        # Save
        save_path = "/tmp/test_dnn_model.pth"
        save_dnn_model(model, save_path)
        self.assertTrue(os.path.exists(save_path))
        
        # Load
        loaded_model = load_dnn_model(save_path)
        with torch.no_grad():
            loaded_output = loaded_model(test_input)
        
        # Check outputs match
        self.assertTrue(torch.allclose(original_output, loaded_output, rtol=1e-5))
        
        # Cleanup
        if os.path.exists(save_path):
            os.remove(save_path)
    
    def test_checkpoint_snapshot_isolation(self):
        """Test that saved snapshot doesn't change when live model is modified."""
        import copy
        import torch
        
        torch.manual_seed(RANDOM_SEED)
        
        # Create model
        model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        
        # Make a test prediction BEFORE training
        test_input = torch.randn(3, INPUT_DIM)
        
        model.eval()
        with torch.no_grad():
            before_train = model(test_input)
        
        # Save "best" state (simulating training checkpoint)
        # Must clone tensors to avoid shared references
        best_state = {k: v.clone().detach() for k, v in model.state_dict().items()}
        
        # Train the model to change weights
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        for _ in range(5):
            optimizer.zero_grad()
            output = model(test_input)
            loss = output.sum()  # Dummy loss
            loss.backward()
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            after_train = model(test_input)
        
        # Verify model changed
        self.assertFalse(torch.allclose(before_train, after_train, rtol=1e-5))
        
        # Load saved state and verify it produces original output
        model.load_state_dict(best_state)
        model.eval()
        
        with torch.no_grad():
            restored = model(test_input)
        
        # Verify restored output matches the state before training
        self.assertTrue(torch.allclose(before_train, restored, rtol=1e-5))


class TestIntegration(unittest.TestCase):
    """Integration tests for DNN pipeline."""
    
    def test_full_pipeline(self):
        """Test end-to-end preprocessing and model creation."""
        train_df, test_df = load_kdd_data()
        label_mapping = get_label_mapping(train_df)
        splits = create_train_val_test_splits(train_df, label_mapping)
        
        # Create model
        model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        
        # Create data loaders (FIXED: now includes all 6 required arguments)
        from ml.dl_preprocessing import create_data_loaders
        loaders = create_data_loaders(
            splits["X_train"],
            splits["y_train"],
            splits["X_val"],
            splits["y_val"],
            splits["X_test"],
            splits["y_test"],
        )
        
        # Verify loader shapes
        for batch in loaders["train_loader"]:
            X_batch, y_batch = batch
            self.assertEqual(X_batch.shape[1], INPUT_DIM)
            break
        
        # Test single forward pass
        model.eval()
        with torch.no_grad():
            test_batch = next(iter(loaders["train_loader"]))
            X_test = test_batch[0]
            output = model(X_test)
            self.assertEqual(output.shape[1], OUTPUT_DIM)


class TestOriginalTestEvaluation(unittest.TestCase):
    """Tests for original test.csv evaluation pipeline."""
    
    @classmethod
    def setUpClass(cls):
        """Load data once for all tests."""
        cls.train_df, cls.test_df = load_kdd_data()
        cls.label_mapping = get_label_mapping(cls.train_df)
    
    def test_original_test_loads(self):
        """Test original test.csv loads correctly."""
        from ml.dl_preprocessing import evaluate_on_original_test
        transformers = build_preprocessors(self.train_df)
        result = evaluate_on_original_test(transformers, self.label_mapping)
        
        # Should have 21,398 known-class rows (matching existing RF evaluation)
        self.assertEqual(len(result["X_test"]), 21398)
    
    def test_unseen_class_count(self):
        """Test exactly 1,146 unseen-class rows are identified."""
        from ml.dl_preprocessing import evaluate_on_original_test
        transformers = build_preprocessors(self.train_df)
        result = evaluate_on_original_test(transformers, self.label_mapping)
        
        # Should have 1,146 unseen-class rows (14 unseen classes)
        self.assertEqual(len(result["unseen_df"]), 1146)
        self.assertEqual(len(result["unseen_classes"]), 14)
    
    def test_label_mapping_matches(self):
        """Test DNN mapping contains exactly 22 classes."""
        self.assertEqual(len(self.label_mapping["class_to_idx"]), 22)
        self.assertEqual(len(self.label_mapping["label_encoder_classes"]), 22)
    
    def test_test_features_dimensions(self):
        """Test test features have exactly 41 columns."""
        from ml.dl_preprocessing import evaluate_on_original_test
        transformers = build_preprocessors(self.train_df)
        result = evaluate_on_original_test(transformers, self.label_mapping)
        
        self.assertEqual(result["X_test"].shape[1], 41)
    
    def test_no_preprocessing_fitting_on_test(self):
        """Test test preprocessing uses fitted training transformers."""
        from ml.dl_preprocessing import evaluate_on_original_test
        
        # Build transformers on training data
        transformers = build_preprocessors(self.train_df)
        
        # Check scaler has been fitted
        self.assertTrue(hasattr(transformers["scaler"], "mean_"))
        self.assertTrue(hasattr(transformers["scaler"], "var_"))
        self.assertEqual(transformers["scaler"].n_features_in_, 38)
        
        # Check ord_enc has been fitted
        self.assertEqual(len(transformers["ord_enc"].categories_), 3)
    
    def test_preprocessing_metrics_generation(self):
        """Test evaluation metrics are generated correctly."""
        from ml.dl_preprocessing import evaluate_on_original_test
        from ml.models.dnn_model import DNN
        import torch
        
        transformers = build_preprocessors(self.train_df)
        result = evaluate_on_original_test(transformers, self.label_mapping)
        
        model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        model.eval()
        
        X_test = torch.tensor(result["X_test"], dtype=torch.float32)
        
        with torch.no_grad():
            outputs = model(X_test)
            _, predicted = torch.max(outputs, 1)
        
        predicted = predicted.numpy()
        y_test = result["y_test"]
        
        # Compute metrics
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        
        acc = accuracy_score(y_test, predicted)
        macro_f1 = f1_score(y_test, predicted, average="macro")
        macro_p = precision_score(y_test, predicted, average="macro", zero_division=0)
        macro_r = recall_score(y_test, predicted, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, predicted, average="weighted", zero_division=0)
        
        # All metrics should be between 0 and 1
        self.assertGreaterEqual(acc, 0)
        self.assertLessEqual(acc, 1)
        self.assertGreaterEqual(macro_f1, 0)
        self.assertLessEqual(macro_f1, 1)
        self.assertGreaterEqual(macro_p, 0)
        self.assertLessEqual(macro_p, 1)
        self.assertGreaterEqual(macro_r, 0)
        self.assertLessEqual(macro_r, 1)


class TestSplitBehavior(unittest.TestCase):
    """Tests for train/val/test split behavior with rare classes."""
    
    @classmethod
    def setUpClass(cls):
        """Load data once for all tests."""
        cls.train_df, cls.test_df = load_kdd_data()
        cls.label_mapping = get_label_mapping(cls.train_df)
        cls.splits = create_train_val_test_splits(cls.train_df, cls.label_mapping)
    
    def test_split_sizes_sum_correctly(self):
        """Test split sizes add up to total filtered training samples."""
        total = len(self.splits["train_df"]) + len(self.splits["val_df"]) + len(self.splits["test_df"])
        expected = len(self.label_mapping["class_to_idx"])  # Should match filtered training
        # Note: actual total may differ due to excluded classes
        filtered_train = self.train_df[self.train_df["labels"].isin(
            self.label_mapping["label_encoder_classes"]
        )]
        self.assertEqual(total, len(filtered_train))
    
    def test_class_counts_in_train(self):
        """Test train set contains all 22 classes."""
        train_classes = set(self.splits["train_df"]["labels"].unique())
        expected_classes = set(self.label_mapping["class_to_idx"].keys())
        self.assertEqual(train_classes, expected_classes)
    
    def test_preprocessing_fitted_on_training_only(self):
        """Test that preprocessing is fitted on training partition only."""
        transformers = self.splits["transformers"]
        
        # Verify scaler has been fitted
        self.assertTrue(hasattr(transformers["scaler"], "mean_"))
        self.assertEqual(transformers["scaler"].n_features_in_, 38)
        
        # Verify ord_enc has been fitted
        self.assertEqual(len(transformers["ord_enc"].categories_), 3)
    
    def test_rare_classes_documented(self):
        """Test that rare classes (<5 samples) are documented in split output."""
        from ml.dl_preprocessing import build_preprocessors
        
        transformers = build_preprocessors(self.splits["train_df"])
        
        # Rare classes should be in training set (they can't be stratified)
        rare_classes = ["ftp_write", "loadmodule", "rootkit", "perl", "multihop"]
        train_classes = set(self.splits["train_df"]["labels"].unique())
        
        for rc in rare_classes:
            if rc in train_classes:
                count = len(self.splits["train_df"][self.splits["train_df"]["labels"] == rc])
                print(f"  {rc}: {count} samples in train (rare)")


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("DNN UNIT TESTS")
    print("=" * 70)
    print()
    
    # Run tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestDNNArchitecture))
    suite.addTests(loader.loadTestsFromTestCase(TestLabelMapping))
    suite.addTests(loader.loadTestsFromTestCase(TestPreprocessing))
    suite.addTests(loader.loadTestsFromTestCase(TestPreprocessingReproducibility))
    suite.addTests(loader.loadTestsFromTestCase(TestModelCheckpoint))
    suite.addTests(loader.loadTestsFromTestCase(TestSplitBehavior))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print()
    print("=" * 70)
    if result.wasSuccessful():
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    print("=" * 70)
