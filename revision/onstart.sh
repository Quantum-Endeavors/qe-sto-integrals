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
RUN=${RUN:-run2} JOB=${JOB:-validation} nohup timeout 5h bash revision/gpu_job.sh > /workspace/ijqc/job.log 2>&1 &
