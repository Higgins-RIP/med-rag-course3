#!/bin/bash
# 盯分片进度，够了就退出（退出会唤醒主会话）。每 5 分钟记一行。
cd "C:/Users/Administrator/Desktop/claude-test/med_rag"
prev=$(ls data/index/vec_shards/*.npy 2>/dev/null | wc -l)
prev_t=$(date +%s)
while true; do
  n=$(ls data/index/vec_shards/*.npy 2>/dev/null | wc -l)
  now=$(date +%s); dt=$((now-prev_t))
  echo "$(date +%H:%M) 分片 $n/56  (+$((n-prev)) / ${dt}s)"
  if [ "$n" -ge 56 ]; then echo "ALL DONE"; exit 0; fi
  prev=$n; prev_t=$now
  sleep 300
done
