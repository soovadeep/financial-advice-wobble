#!/usr/bin/env bash
# Rebuild every result, table and figure from the recorded model answers (no API calls).
# Run from anywhere after `python3 src/fetch_data.py`; add --pdf to also compile paper/main.pdf.
set -euo pipefail
cd "$(dirname "$0")"

for s in scf_panel_retest rating_retest life_changes swing benchmark who_bears mechanisms extra_checks \
         corrected_benchmark benchmark_checks facts_change clarify_check dialogue_check label_check format_check scorecard_models; do
    echo "== src/$s.py"
    python3 "src/$s.py" > /dev/null
done
echo "== src/bench.py score"
python3 src/bench.py score > /dev/null
for s in harder reply_pairs full_profile chat_variants same_question_panels trust_notes; do
    echo "== src/$s.py"
    python3 "src/$s.py" > /dev/null
done
echo "== src/llm_robust.py analyze"
python3 src/llm_robust.py analyze > /dev/null
echo "== paper/make_assets.py"
python3 paper/make_assets.py > /dev/null

if [[ "${1:-}" == "--pdf" ]]; then
    cd paper
    pdflatex -interaction=batchmode main > /dev/null
    bibtex main > /dev/null
    pdflatex -interaction=batchmode main > /dev/null
    pdflatex -interaction=batchmode main > /dev/null
    echo "== paper/main.pdf"
fi
