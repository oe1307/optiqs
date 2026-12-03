#!/bin/sh

failed_versions=""
failed_dev=0
# Use one Python version for static checks, with SciPy stubs and Torch available.
dev_version="${DEV_PYTHON_VERSION:-3.13}"

# Check every supported Python version, including the minimum version.
for v in 3.9 3.10 3.11 3.12 3.13 3.14 3.15; do
    echo "=== Python $v ==="

    if docker build --target runtime --build-arg PYTHON_VERSION="$v" -t "optiqs-test:$v" . && docker run --rm "optiqs-test:$v"; then
        echo "OK: Python $v"
    else
        echo "NG: Python $v"
        failed_versions="${failed_versions:+$failed_versions }$v"
    fi
done

echo "=== Development checks (Python $dev_version) ==="

if docker build --target dev-check --build-arg PYTHON_VERSION="$dev_version" -t "optiqs-dev-check:$dev_version" . && docker run --rm "optiqs-dev-check:$dev_version"; then
    echo "OK: Development checks"
else
    echo "NG: Development checks"
    failed_dev=1
fi

if [ -n "$failed_versions" ]; then
    echo "Failed Python versions: $failed_versions" >&2
fi
if [ "$failed_dev" -ne 0 ]; then
    echo "Failed development checks (Python $dev_version)" >&2
fi
if [ -n "$failed_versions" ] || [ "$failed_dev" -ne 0 ]; then
    exit 1
fi

echo "All Python versions and development checks passed."
exit 0
