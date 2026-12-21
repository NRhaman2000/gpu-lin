# Reproducers

Standalone programs that reproduce, without GPU-Lin, behaviour found by
GPU-Lin's library campaign (docs/TEST_REPORT.md, runs 4 and 5). Each uses only
the library's public host API, issues one operation at a time with one
thread, and exits with status 2 if it reproduces the behaviour, 0 if not.

| Program | Library (pinned) | Finding | Contract it is checked against |
| --- | --- | --- | --- |
| `slabhash_f2.cu` | SlabHash `eec7135`, SlabAlloc `d6550289` | F2: re-inserting a present key after a delete stores it twice | `insertPairUnique`: "if the key already exist in the hash table, it only keeps the first instance" ([insert.cuh](https://github.com/owensgroup/SlabHash/blob/eec7135a3e5d40ba7fb9a7e88f7bd6d49abc4dee/src/concurrent_map/warp/insert.cuh)) |
| `cuco_f1.cu` | cuCollections `d3f8e61`, CCCL `v3.6.1` | F1: inserting a present key succeeds after other keys were erased | `insert` returns the number of successful insertions; after `erase(k)`, `contains(k) == false` ([static_map.cuh](https://github.com/NVIDIA/cuCollections/blob/d3f8e6129b2c56267ac6c419baf4bcd9395d7663/include/cuco/static_map.cuh)) |

## Build and run

`colab/run_repro.ipynb` builds and runs both on Colab. By hand, with the
library sources checked out at the pinned commits:

```
nvcc -std=c++17 -arch=sm_75 -I SlabHash/src -I SlabHash/SlabAlloc/src \
     slabhash_f2.cu -o slabhash_f2
nvcc -std=c++17 -arch=sm_75 --expt-extended-lambda \
     -I cccl/libcudacxx/include -I cccl/cub -I cccl/thrust \
     -I cuCollections/include cuco_f1.cu -o cuco_f1
./slabhash_f2; ./cuco_f1
```

## Status

These results have not been reported upstream. Before reporting: confirm on a
second GPU or CUDA version, and search each library's issue tracker for an
existing report.
