# Estimates for the active Hugging Face upload or download.
string operation  # upload or download
string repo_id
string repo_type  # dataset or model
uint64 transferred_bytes
uint64 total_bytes
float32 percentage
float64 bytes_per_second
int64 eta_seconds  # -1 while estimating
