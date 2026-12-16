#!/bin/bash

set -e

cd /data/cwh_project/rast-2.0.0/AdaIN/AdaIN-replaced

echo "========== 开始实验 1：w/o feature-domain restoration =========="

env CUDA_VISIBLE_DEVICES=1 python train.py \
 --content_dir /data/cwh_project/rast-2.0.0/IEAST/IEAST-combined/coco_train \
 --style_dir /data/cwh_project/rast-2.0.0/IEAST/IEAST-combined/wiki_train \
 --vgg /data/cwh_project/rast-2.0.0/model/vgg_normalised.pth \
 --decoder_init "" \
 --batch_size 8 \
 --grad_accum_steps 1 \
 --lr_schedule 0:1e-4,80000:5e-5,120000:2e-5 \
 --gan_weight 0 \
 --start_iter 0 \
 --max_iter 140000 \
			      --save_model_interval 10000 \
			        --warmup_iter 20000 \
				  --aux_ramp_iter 20000 \
				    --style_diff_weight 0.5 \
				      --content_restoration_weight 0 \
				        --style_restoration_weight 0 \
					  --save_dir ./ablation_replaced_wo_fd_restoration \
					    --sample_path ./samples_ablation_replaced_wo_fd_restoration \
					      --log_dir ./logs_ablation_replaced_wo_fd_restoration \
					        > train_ablation_replaced_wo_fd_restoration.log 2>&1

echo "========== 实验 1 完成，开始实验 2：w/o bounded style-difference =========="

env CUDA_VISIBLE_DEVICES=1 python train.py \
	  --content_dir /data/cwh_project/rast-2.0.0/IEAST/IEAST-combined/coco_train \
	    --style_dir /data/cwh_project/rast-2.0.0/IEAST/IEAST-combined/wiki_train \
	      --vgg /data/cwh_project/rast-2.0.0/model/vgg_normalised.pth \
	        --decoder_init "" \
		  --batch_size 8 \
		    --grad_accum_steps 1 \
		      --lr_schedule 0:1e-4,80000:5e-5,120000:2e-5 \
		        --gan_weight 0 \
			  --start_iter 0 \
			    --max_iter 140000 \
			      --save_model_interval 10000 \
			        --warmup_iter 20000 \
				  --aux_ramp_iter 20000 \
				    --style_diff_weight 0 \
				      --content_restoration_weight 1.0 \
				        --style_restoration_weight 1.0 \
					  --save_dir ./ablation_replaced_wo_bounded_diff \
					    --sample_path ./samples_ablation_replaced_wo_bounded_diff \
					      --log_dir ./logs_ablation_replaced_wo_bounded_diff \
					        > train_ablation_replaced_wo_bounded_diff.log 2>&1

echo "========== 实验 2 完成，开始实验 3：w/o progressive training =========="

env CUDA_VISIBLE_DEVICES=1 python train.py \
	  --content_dir /data/cwh_project/rast-2.0.0/IEAST/IEAST-combined/coco_train \
	    --style_dir /data/cwh_project/rast-2.0.0/IEAST/IEAST-combined/wiki_train \
	      --vgg /data/cwh_project/rast-2.0.0/model/vgg_normalised.pth \
	        --decoder_init "" \
		  --batch_size 8 \
		    --grad_accum_steps 1 \
		      --lr_schedule 0:1e-4,80000:5e-5,120000:2e-5 \
		        --gan_weight 0 \
			  --start_iter 0 \
			    --max_iter 140000 \
			      --save_model_interval 10000 \
			        --warmup_iter 0 \
				  --aux_ramp_iter 1 \
				    --style_diff_weight 0.5 \
				      --content_restoration_weight 1.0 \
				        --style_restoration_weight 1.0 \
					  --save_dir ./ablation_replaced_wo_progressive \
					    --sample_path ./samples_ablation_replaced_wo_progressive \
					      --log_dir ./logs_ablation_replaced_wo_progressive \
					        > train_ablation_replaced_wo_progressive.log 2>&1

echo "========== 三个消融实验全部完成 =========="
