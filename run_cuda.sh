cat > run_cuda.sh <<'EOF'
#!/usr/bin/env bash

export LD_LIBRARY_PATH="$(pwd)/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:$(pwd)/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"

uv run python main.py "$@"
EOF