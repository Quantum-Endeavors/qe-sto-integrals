#!/bin/bash
# Vast.ai on-start script: clone the ijqc-revision branch with the account's GH_TOKEN and start the job.
# The token comes from the Vast account's environment variables; it is never written to the repository.
mkdir -p /workspace/ijqc && cd /workspace/ijqc || exit 1
if [ ! -d qe-sto-integrals ]; then
    git clone -q -b ijqc-revision "https://x-access-token:${GH_TOKEN}@github.com/Quantum-Endeavors/qe-sto-integrals.git" \
        > clone.log 2>&1 || exit 1
fi
cd qe-sto-integrals
git config user.name "ijqc-revision-runner"
git config user.email "ijqc-revision-runner@users.noreply.github.com"
if [ "${JOB:-}" = upload ]; then  # no GPU needed: push the supplementary data to S3, log to the branch
    { bash revision/upload_s3.sh; echo "exit $?"; } > revision/results/upload.log 2>&1
    git add revision/results/upload.log && git commit -qm "revision: S3 upload log" && git push -q origin HEAD:ijqc-revision
    exit 0
fi
RUN=${RUN:-run2} JOB=${JOB:-validation} nohup timeout 5h bash revision/gpu_job.sh > /workspace/ijqc/job.log 2>&1 &
