#!/usr/bin/env bash
# Creates the RAG project folders and their __init__.py files inside src/.
# Usage: run from your project root -> bash setup_structure.sh
set -e

MODULES="ingestion chunking embeddings vectordb retrieval prompts llm api utils tests"

mkdir -p "src" "src/logs"
touch "src/__init__.py"

for m in $MODULES; do
  mkdir -p "src/$m"
  touch "src/$m/__init__.py"
done

echo "Created src:"
find src | sort