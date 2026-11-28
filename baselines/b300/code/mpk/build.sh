set -x
cd /root/bl/mpk
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
[ -x /root/.cargo/bin/cargo ] || (curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal)
[ -d venv ] || uv venv venv --python /root/harness/.venv/bin/python
TV=$(/root/harness/.venv/bin/python -c "import torch;print(torch.__version__)")
echo "torch==2.13.0" > /root/bl/mpk/torch-pin.txt
uv pip install --python venv/bin/python -c /root/torch-constraint.txt "torch==2.13.0" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
uv pip install --python venv/bin/python -c /root/torch-constraint.txt cmake "cython>=0.28" z3-solver==4.16.0.0 graphviz setuptools wheel numpy tqdm "transformers==4.57.1" accelerate==1.8.0 protobuf cuda-python
venv/bin/python -c "import torch;print('venv torch', torch.__version__, torch.version.cuda)"
cd mirage
export MAX_JOBS=8
nice -n 19 env PATH=/root/bl/mpk/venv/bin:$PATH ../venv/bin/python -m pip --version || uv pip install --python ../venv/bin/python pip
nice -n 19 env PATH=/root/bl/mpk/venv/bin:$PATH ../venv/bin/python -m pip install -e . -v --no-build-isolation --no-deps
../venv/bin/python -c "import mirage, torch; print('mirage ok', mirage.__file__, torch.__version__)"
echo BUILD_DONE
