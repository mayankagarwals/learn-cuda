1. uv env
2. source .venv/bin/activate
3. uv pip install "torch" "ninja" "pandas" "tabulate" "cuda-bench[cu13]" --extra-index-url https://download.pytorch.org/whl/cu131
4. python3 local_run.py 4096,4096,4096