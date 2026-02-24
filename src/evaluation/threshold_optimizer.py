"""
Threshold Optimization for Ordinal Classification.

For Quadratic Weighted Kappa (QWK) metric optimization in diabetic retinopathy
detection. Converts continuous regression outputs to discrete classes by finding
optimal threshold cut-points.

This is a CRITICAL technique used by APTOS 2019 winner and all top competitors.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score
from typing import List, Tuple


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray, max_rating: int = 4) -> float:
    """
    Calculate Quadratic Weighted Kappa (QWK).
    
    QWK measures agreement between two ratings while accounting for:
      - Ordinal nature of classes (0 < 1 < 2 < 3 < 4)
      - Quadratic penalty for larger errors
    
    Args:
        y_true: True labels (integers 0-4)
        y_pred: Predicted labels (integers 0-4)
        max_rating: Maximum rating value (4 for DR: 0,1,2,3,4)
        
    Returns:
        QWK score in range [-1, 1], where 1 is perfect agreement
    """
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


class ThresholdOptimizer:
    """
    Optimize thresholds for converting continuous predictions to discrete classes.
    
    Used after training a regression model (output: [0.0, 4.0]) to find optimal
    cut-points for maximum QWK on validation set.
    
    Example:
        predictions = [0.2, 1.7, 2.3, 3.8, 4.1]  # Continuous
        optimized_thresholds = [0.5, 1.5, 2.5, 3.5]
        classes = np.digitize(predictions, optimized_thresholds)
        # → [0, 1, 2, 3, 4]
    """
    
    def __init__(
        self,
        num_classes: int = 5,
        method: str = "nelder-mead",
        max_iter: int = 1000,
    ):
        """
        Args:
            num_classes: Number of discrete classes (5 for DR: 0,1,2,3,4)
            method: Optimization method for scipy.optimize.minimize
            max_iter: Maximum iterations for optimization
        """
        self.num_classes = num_classes
        self.method = method
        self.max_iter = max_iter
        self.optimal_thresholds = None
    
    def optimize(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
    ) -> np.ndarray:
        """
        Find optimal thresholds to maximize QWK.
        
        Args:
            predictions: Continuous predictions from regression model (shape: [N])
            targets: Ground truth labels (integers 0 to num_classes-1)
            
        Returns:
            Optimal thresholds array (shape: [num_classes - 1])
        """
        # Initialize thresholds (evenly spaced)
        initial_thresholds = np.linspace(
            predictions.min(),
            predictions.max(),
            self.num_classes + 1
        )[1:-1]  # Exclude endpoints
        
        # Objective: minimize negative QWK
        def objective(thresholds):
            discrete_preds = self._apply_thresholds(predictions, thresholds)
            qwk = quadratic_weighted_kappa(targets, discrete_preds, max_rating=self.num_classes - 1)
            return -qwk  # Negative because we minimize
        
        # Optimize
        result = minimize(
            objective,
            x0=initial_thresholds,
            method=self.method,
            options={"maxiter": self.max_iter, "disp": False},
        )
        
        # Store and return
        self.optimal_thresholds = np.sort(result.x)  # Ensure sorted order
        return self.optimal_thresholds
    
    def predict(self, predictions: np.ndarray) -> np.ndarray:
        """
        Apply optimal thresholds to convert continuous predictions to classes.
        
        Args:
            predictions: Continuous predictions (shape: [N])
            
        Returns:
            Discrete class predictions (shape: [N])
        """
        if self.optimal_thresholds is None:
            raise ValueError("Must call optimize() first to find thresholds")
        
        return self._apply_thresholds(predictions, self.optimal_thresholds)
    
    @staticmethod
    def _apply_thresholds(predictions: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
        """Convert continuous predictions to discrete classes using thresholds."""
        return np.digitize(predictions, thresholds)
    
    def evaluate(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
    ) -> dict:
        """
        Evaluate QWK with optimal thresholds.
        
        Args:
            predictions: Continuous predictions
            targets: Ground truth labels
            
        Returns:
            Dict with QWK score and confusion matrix
        """
        if self.optimal_thresholds is None:
            raise ValueError("Must call optimize() first")
        
        discrete_preds = self.predict(predictions)
        qwk = quadratic_weighted_kappa(targets, discrete_preds, max_rating=self.num_classes - 1)
        
        # Confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(targets, discrete_preds, labels=list(range(self.num_classes)))
        
        return {
            "qwk": qwk,
            "thresholds": self.optimal_thresholds.tolist(),
            "confusion_matrix": cm.tolist(),
        }


def compare_thresholds(
    predictions: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 5,
) -> dict:
    """
    Compare QWK with naive vs. optimized thresholds.
    
    Args:
        predictions: Continuous predictions
        targets: Ground truth labels
        num_classes: Number of classes
        
    Returns:
        Dict with comparison results
    """
    # Naive thresholds (evenly spaced: [0.5, 1.5, 2.5, 3.5])
    naive_thresholds = np.arange(0.5, num_classes - 0.5, 1.0)
    naive_preds = np.digitize(predictions, naive_thresholds)
    naive_qwk = quadratic_weighted_kappa(targets, naive_preds, max_rating=num_classes - 1)
    
    # Optimized thresholds
    optimizer = ThresholdOptimizer(num_classes=num_classes)
    optimal_thresholds = optimizer.optimize(predictions, targets)
    optimal_preds = optimizer.predict(predictions)
    optimal_qwk = quadratic_weighted_kappa(targets, optimal_preds, max_rating=num_classes - 1)
    
    improvement = optimal_qwk - naive_qwk
    
    return {
        "naive_thresholds": naive_thresholds.tolist(),
        "naive_qwk": naive_qwk,
        "optimal_thresholds": optimal_thresholds.tolist(),
        "optimal_qwk": optimal_qwk,
        "improvement": improvement,
    }


# Example usage
if __name__ == "__main__":
    # Simulate regression predictions and true labels
    np.random.seed(42)
    
    # True labels: 0, 1, 2, 3, 4
    targets = np.random.randint(0, 5, size=1000)
    
    # Simulated predictions: regression output with noise
    predictions = targets.astype(float) + np.random.normal(0, 0.5, size=1000)
    predictions = np.clip(predictions, 0, 4)
    
    # Compare thresholds
    results = compare_thresholds(predictions, targets)
    
    print("=" * 60)
    print("Threshold Optimization Results")
    print("=" * 60)
    print(f"Naive thresholds:    {results['naive_thresholds']}")
    print(f"Naive QWK:           {results['naive_qwk']:.4f}")
    print()
    print(f"Optimal thresholds:  {results['optimal_thresholds']}")
    print(f"Optimal QWK:         {results['optimal_qwk']:.4f}")
    print()
    print(f"Improvement:         +{results['improvement']:.4f}")
    print("=" * 60)
    
    # Detailed evaluation
    optimizer = ThresholdOptimizer()
    optimizer.optimize(predictions, targets)
    eval_results = optimizer.evaluate(predictions, targets)
    
    print(f"\nQWK: {eval_results['qwk']:.4f}")
    print(f"Optimized thresholds: {eval_results['thresholds']}")
