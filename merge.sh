rm merge/*
python ./tools/profiler/merge_gpu_traces.py ./traces/torch/prefill_0 -o ./merge/merge_prefill.json --no-event-source-args && tar -czvf merge_prefill.tar.gz ./merge/merge_prefill.json
python ./tools/profiler/merge_gpu_traces.py ./traces/torch/decode_0 -o ./merge/merge_decode.json --no-event-source-args && tar -czvf merge_decode.tar.gz ./merge/merge_decode.json
