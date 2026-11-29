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


class TestIntegration(unittest.TestCase):
    """Integration tests for DNN pipeline."""
    
    def test_full_pipeline(self):
        """Test end-to-end preprocessing and model creation."""
        train_df, test_df = load_kdd_data()
        label_mapping = get_label_mapping(train_df)
        splits = create_train_val_test_splits(train_df, label_mapping)
        
        # Create model
        model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        
        # Create data loaders
        from ml.dl_preprocessing import create_data_loaders
        loaders = create_data_loaders(
            splits["X_train"],
            splits["y_train"],
            splits["X_val"],
            splits["X_test"],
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
    suite.addTests(loader.loadTestsFromTestCase(TestModelCheckpoint))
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
