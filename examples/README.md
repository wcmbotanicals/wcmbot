# WCMBot Examples

This directory contains example scripts demonstrating various features of WCMBot.

## AI Matching Demo

**File:** `ai_matching_demo.py`

Demonstrates how to use AI-powered feature matching as an alternative to traditional template matching.

**Prerequisites:**
```bash
# For AI matching, install vismatch
pip install -e ".[ai]"

# Or for GPU support
pip install -e ".[gpu]"
```

**Usage:**
```bash
python examples/ai_matching_demo.py
```

The script will:
1. Run traditional template matching on a sample piece
2. Run AI matching (SIFT-LightGlue) on the same piece
3. Compare the results

**Note:** Adjust the file paths in the script if needed to match your setup.
