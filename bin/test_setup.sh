#!/bin/sh

usage() {
    echo "Usage: $0 [all | runtime VERSION | dev-check]" >&2
    exit 2
}

mode="${1-all}"
case "$mode" in
    all)
        [ "$#" -le 1 ] || usage
        set -- 3.9 3.10 3.11 3.12 3.13 3.14 3.15
        ;;
    runtime)
        [ "$#" -eq 2 ] || usage
        case "$2" in
            3.9|3.1[0-5]) shift ;;
            *) usage ;;
        esac
        ;;
    dev-check)
        [ "$#" -eq 1 ] || usage
        shift
        ;;
    *) usage ;;
esac

failed_versions=""
failed_dev=0
# Use one Python version for static checks, with SciPy stubs and Torch available.
dev_version="${DEV_PYTHON_VERSION:-3.13}"

# Check the selected runtime versions.
for v in "$@"; do
    echo "=== Python $v ==="

    if docker build --target runtime --build-arg PYTHON_VERSION="$v" -t "optiqs-test:$v" . && docker run --rm "optiqs-test:$v"; then
        echo "OK: Python $v"
    else
        echo "NG: Python $v"
        failed_versions="${failed_versions:+$failed_versions }$v"
    fi
done

if [ "$mode" != runtime ]; then
    echo "=== Development checks (Python $dev_version) ==="

    if docker build --target dev-check --build-arg PYTHON_VERSION="$dev_version" -t "optiqs-dev-check:$dev_version" . && docker run --rm "optiqs-dev-check:$dev_version"; then
        echo "OK: Development checks"
    else
        echo "NG: Development checks"
        failed_dev=1
    fi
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

case "$mode" in
    all) echo "All Python versions and development checks passed." ;;
    runtime) echo "Python compatibility check passed." ;;
    dev-check) echo "Development checks passed." ;;
esac
exit 0
