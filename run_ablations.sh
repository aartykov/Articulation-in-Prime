#!/bin/bash

for i in {1..3}
do
    python train_twist_multi_4_debug_debug.py --run_id $i --exp_name blade --num_frames 100 --data_id blade_103706 &
done

wait