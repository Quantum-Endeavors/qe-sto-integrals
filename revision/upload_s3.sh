#!/bin/bash
# Upload the supplementary data to the public bucket. Run from a clone of the ijqc-revision branch
# with AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY in the environment (on Vast.ai: account environment
# variables; never in the repository). The bucket policy makes objects public; no ACLs are set.
#
#     bash revision/upload_s3.sh [s3://qendeavors-public-datasets/fourier-sto-eri/ijqc-revision]
set -euo pipefail
DEST=${1:-s3://qendeavors-public-datasets/fourier-sto-eri/ijqc-revision}
export AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-west-2}
R=$(cd "$(dirname "$0")" && pwd)
S=$(mktemp -d)
trap 'rm -rf "$S"' EXIT

mkdir -p "$S/inputs" "$S/integrals" "$S/figure1"
cp "$R/dataset_README.md" "$S/README.md"
cp "$R/inputs/eo_dzp_eq.json" "$R/inputs/eo_dzp_stretched.json" "$R/inputs/table1_zeta1.json" "$S/inputs/"
cp "$R"/results/run2/{eo_dzp_eq,eo_dzp_stretched,table1_zeta1}.h5 "$S/integrals/"
cp "$R"/results/run2/table1_zeta1_complex.json "$R"/results/run2/sweep.json \
   "$R"/results/run2/eo_dzp_{eq,stretched}.{sample,validate}.json "$R/results/eo_dzp_eri_sample.csv" \
   "$R/results/cpu/gto_expansion_rhf_eo_dzp_eq.jsonl" "$S/"
cp "$R"/results/run3/*.run.json "$S/figure1/" 2>/dev/null || echo "no run3 timings yet"
(cd "$S" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)

command -v aws > /dev/null || python3 -m pip install -q --user awscli || pip install -q awscli
export PATH=$HOME/.local/bin:$PATH
aws s3 cp --recursive --only-show-errors "$S" "$DEST"
aws s3 ls --recursive "$DEST/"
echo "uploaded to $DEST"
