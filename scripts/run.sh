#!/bin/bash
# Hardening iteration, job 1: smoke test + sizing of the restored ALIGNN reference.
set -e
cd /home/user
export PATH="/opt/uv/bin:/usr/local/bin:$PATH"
bash hardening/smoke_job.sh
