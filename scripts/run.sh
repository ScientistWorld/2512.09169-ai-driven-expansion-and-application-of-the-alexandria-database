#!/bin/bash
# TEMPORARY (redteam audit, iteration 10): runs the bundled redteam job.
# Restored from git when the audit finishes.
cd /home/user
bash redteam/common/job.sh 2>&1 | tee redteam/_logs_job.txt
