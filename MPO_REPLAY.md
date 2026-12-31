# December 31 MPS recheck

This branch is for historical replay only. Do not merge into the verifier. The 30 records in `mps-replay.json` have frozen checkpoint and instance SHA-256 values. Record 229 is running separately. Four impurity states use a separate implementation.

Run `python recheck_mpo.py GROUP` for each group from 0 through 7. The script checks each file before use. A nonzero exit means the group needs review. The logs contain gzip-compressed public JSON cards on CARD lines, split into 4000-character base64 chunks. Logs and plan files are also stored as artifacts. An interruption or a skipped required check leaves the pair unresolved.
