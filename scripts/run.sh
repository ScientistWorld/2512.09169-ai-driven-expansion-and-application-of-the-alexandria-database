#!/bin/bash
# Hardening iteration, job 2: reference + variants + shortcuts through the hidden test.
set -e
cd /home/user
export PATH="/opt/uv/bin:/usr/local/bin:$PATH"
bash hardening/main_job.sh
