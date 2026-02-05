#!/usr/bin/env python3
"""
Example script demonstrating AI matching with wcmbot.

This script shows how to use the AI-powered feature matching
as an alternative to traditional template matching.
"""

import sys
from pathlib import Path

from wcmbot.matcher import build_matcher_config, find_piece_in_template


def main():
    # Example piece and template paths
    # Adjust these to your actual file paths
    piece_path = "media/pieces/sample_puzzle/piece_1.jpg"
    template_path = "media/templates/sample_puzzle.png"

    print("=" * 60)
    print("WCMBot AI Matching Example")
    print("=" * 60)

    # Check if files exist
    if not Path(piece_path).exists():
        print(f"Error: Piece image not found at {piece_path}")
        print("Please adjust the paths in this script to match your setup.")
        sys.exit(1)

    if not Path(template_path).exists():
        print(f"Error: Template image not found at {template_path}")
        print("Please adjust the paths in this script to match your setup.")
        sys.exit(1)

    # Example 1: Traditional template matching (default)
    print("\n1. Running with traditional template matching...")
    config_template = build_matcher_config()
    payload_template = find_piece_in_template(
        piece_path,
        template_path,
        knobs_x=0,
        knobs_y=0,
        auto_align=False,
        infer_knobs=True,
        matcher_config=config_template,
    )
    match = payload_template.matches[0]
    print(
        f"   Found at grid position: row={match['row']}, col={match['col']}, "
        f"rotation={match['rot']}°, score={match['score']:.3f}"
    )

    # Example 2: AI matching with SIFT-LightGlue
    print("\n2. Running with AI matching (SIFT-LightGlue)...")
    try:
        config_ai = build_matcher_config(
            overrides={
                "use_ai_matching": True,
                "ai_model": "sift-lightglue",
                "ai_device": "cpu",  # Change to "cuda" if you have GPU
            }
        )
        payload_ai = find_piece_in_template(
            piece_path,
            template_path,
            knobs_x=0,
            knobs_y=0,
            auto_align=False,
            infer_knobs=True,
            matcher_config=config_ai,
        )
        match_ai = payload_ai.matches[0]
        print(
            f"   Found at grid position: row={match_ai['row']}, col={match_ai['col']}, "
            f"rotation={match_ai['rot']}°, score={match_ai['score']:.3f}"
        )
        if "num_inliers" in match_ai:
            print(f"   Number of inlier matches: {match_ai['num_inliers']}")
    except ImportError as e:
        print(f"   AI matching not available: {e}")
        print(
            "   Install vismatch with: pip install vismatch or pip install -e '.[ai]'"
        )

    print("\n" + "=" * 60)
    print("Example complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
