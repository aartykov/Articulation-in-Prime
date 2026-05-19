#!/bin/bash

for i in {2..5}
do
    python train_twist_multi_4_debug_debug.py --run_id $i --exp_name sliding_box --num_frames 100 --data_id sliding_box &
done

wait