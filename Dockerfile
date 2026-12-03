ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim AS source

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY optiqs/ ./optiqs/

FROM source AS runtime

RUN python -m pip install --only-binary=:all: --no-compile .

CMD ["python", "-c", "import sys; import numpy, scipy, optiqs as opt; p = opt.pnrd(opt.coherent(20, alpha=1.0)); assert abs(float(p.sum()) - 1.0) < 1e-10; print(f'PASS: Python {sys.version.split()[0]}, NumPy {numpy.__version__}, SciPy {scipy.__version__}')"]

FROM source AS dev-check

# PEP 735 dependency groups require pip 25.1 or later.
RUN python -m pip install --upgrade 'pip>=25.1' \
    && python -m pip install --only-binary=:all: --no-compile . --group dev

CMD ["sh", "-c", "status=0; ruff check optiqs || status=1; ruff format --check optiqs || status=1; basedpyright optiqs || status=1; exit \"$status\""]

# Preserve the runtime-only default when no build target is specified.
FROM runtime AS default
