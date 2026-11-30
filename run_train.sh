#!/bin/bash

for i in {1..5}
do
    python train.py --run_id $i --exp_name sliding_box --num_frames 100 --data_id sliding_box &
done

wait