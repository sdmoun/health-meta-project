#!/bin/bash
# Final pipeline: Run after MAML training completes
# Usage: bash notebooks/run_final_pipeline.sh

echo "========================================================================"
echo "FINAL EVALUATION & FINALIZATION PIPELINE"
echo "========================================================================"

# Check if maml_improved.pth exists
if [ ! -f "results/models/maml_improved.pth" ]; then
    echo "ERROR: maml_improved.pth not found!"
    echo "Please wait for MAML training to complete first."
    exit 1
fi

echo ""
echo "Step 1: Evaluating models..."
echo "========================================================================"
python notebooks/evaluate_models.py

if [ $? -ne 0 ]; then
    echo "ERROR: Evaluation failed!"
    exit 1
fi

echo ""
echo "Step 2: Finalizing improvements and updating app..."
echo "========================================================================"
python notebooks/finalize_improvements.py

if [ $? -ne 0 ]; then
    echo "ERROR: Finalization failed!"
    exit 1
fi

echo ""
echo "========================================================================"
echo "PIPELINE COMPLETE!"
echo "========================================================================"
echo ""
echo "Next steps:"
echo "1. Run: streamlit run app.py"
echo "2. Test both Demo Mode and Upload Mode"
echo "3. Verify stress detection improvements"
echo ""
