# One snapshot: the status and byte estimate always belong to the same job.
string job_id
string repo_type  # dataset or model
HFOperationStatus state
uint64 transferred_bytes
uint64 total_bytes  # 0 while checking files or if the estimate is unavailable
float64 bytes_per_second
int64 eta_seconds  # -1 while estimating
