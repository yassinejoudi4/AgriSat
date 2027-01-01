"""Generate the full comparison report."""
import cost
import curves
import errors
import metrics
import test_results

if __name__ == "__main__":
    for module in (metrics, errors, curves, cost, test_results):
        module.main()